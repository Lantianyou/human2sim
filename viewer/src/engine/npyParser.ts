/**
 * Pure TypeScript NumPy (.npy) parser for reading MANO hand mesh buffers directly in the browser
 * without external binary dependencies.
 */

export interface NpyArray {
  dtype: string;
  shape: number[];
  fortranOrder: boolean;
  data: Float32Array | Float64Array | Int32Array | Uint32Array | Uint8Array | Int16Array;
}

const NPY_MAGIC = [0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59]; // \x93NUMPY

export function parseNpy(buffer: ArrayBuffer | Uint8Array): NpyArray {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  for (let i = 0; i < NPY_MAGIC.length; i++) {
    if (bytes[i] !== NPY_MAGIC[i]) {
      throw new Error('Invalid NPY magic header');
    }
  }
  const major = bytes[6];
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let headerLen: number;
  let headerStart: number;
  if (major === 1) {
    headerLen = view.getUint16(8, true);
    headerStart = 10;
  } else {
    headerLen = view.getUint32(8, true);
    headerStart = 12;
  }

  const headerText = new TextDecoder('ascii').decode(
    bytes.subarray(headerStart, headerStart + headerLen),
  );
  const descrMatch = headerText.match(/'descr'\s*:\s*'([^']+)'/);
  const fortranMatch = headerText.match(/'fortran_order'\s*:\s*(True|False)/);
  const shapeMatch = headerText.match(/'shape'\s*:\s*\(([^)]*)\)/);

  if (!descrMatch || !shapeMatch) {
    throw new Error(`Malformed NPY header: ${headerText}`);
  }

  const dtype = descrMatch[1];
  const fortranOrder = fortranMatch?.[1] === 'True';
  const shape = shapeMatch[1]
    .split(',')
    .map((s) => s.trim())
    .filter((s) => s.length > 0)
    .map((s) => parseInt(s, 10));

  const count = shape.reduce((acc, d) => acc * d, 1);
  const dataOffset = headerStart + headerLen;
  const rawSlice = bytes.subarray(dataOffset);
  const dv = new DataView(rawSlice.buffer, rawSlice.byteOffset, rawSlice.byteLength);
  const elementBytes = Number(dtype.slice(2));
  if (!Number.isSafeInteger(count) || count < 0 || count * elementBytes > rawSlice.byteLength) {
    throw new Error('Invalid or truncated NPY payload');
  }
  const littleEndian = !dtype.startsWith('>');

  if (dtype.endsWith('f4')) {
    const out = new Float32Array(count);
    for (let i = 0; i < count; i++) out[i] = dv.getFloat32(i * 4, littleEndian);
    return { dtype, shape, fortranOrder, data: out };
  }
  if (dtype.endsWith('f8')) {
    const out = new Float64Array(count);
    for (let i = 0; i < count; i++) out[i] = dv.getFloat64(i * 8, littleEndian);
    return { dtype, shape, fortranOrder, data: out };
  }
  if (dtype.endsWith('i4')) {
    const out = new Int32Array(count);
    for (let i = 0; i < count; i++) out[i] = dv.getInt32(i * 4, littleEndian);
    return { dtype, shape, fortranOrder, data: out };
  }
  if (dtype.endsWith('u4')) {
    const out = new Uint32Array(count);
    for (let i = 0; i < count; i++) out[i] = dv.getUint32(i * 4, littleEndian);
    return { dtype, shape, fortranOrder, data: out };
  }
  if (dtype.endsWith('i2')) {
    const out = new Int16Array(count);
    for (let i = 0; i < count; i++) out[i] = dv.getInt16(i * 2, littleEndian);
    return { dtype, shape, fortranOrder, data: out };
  }
  if (dtype.endsWith('b1') || dtype.endsWith('u1') || dtype.endsWith('i1')) {
    const out = new Uint8Array(count);
    for (let i = 0; i < count; i++) out[i] = rawSlice[i];
    return { dtype, shape, fortranOrder, data: out };
  }
  if (dtype.endsWith('i8')) {
    // Downcast int64 to Float64/Int32 safely for frame indices
    const out = new Int32Array(count);
    for (let i = 0; i < count; i++) {
      out[i] = Number(dv.getBigInt64(i * 8, littleEndian));
    }
    return { dtype, shape, fortranOrder, data: out };
  }

  throw new Error(`Unsupported NPY dtype: ${dtype}`);
}
