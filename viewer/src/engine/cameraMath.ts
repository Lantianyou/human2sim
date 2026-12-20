import * as THREE from 'three';
import {
  TRACKING_STATUS,
  type CameraIntrinsics,
  type TrajectoryBuffers,
} from '../types/dataset';

/**
 * Rotation matrix converting Z-up world coordinates (x=right, y=forward, z=up)
 * to Three.js Y-up world coordinates (x=right, y=up, z=backward):
 *   x' = x
 *   y' = z
 *   z' = -y
 * This is a rigid -90 deg rotation around +X (det = +1).
 */
export const Z_UP_TO_Y_UP = new THREE.Matrix4().set(
  1, 0, 0, 0,
  0, 0, 1, 0,
  0, -1, 0, 0,
  0, 0, 0, 1,
);

/**
 * Diagonal flip matrix converting OpenCV camera local coordinates
 * (+X right, +Y down, +Z forward) to Three.js / OpenGL camera local coordinates
 * (+X right, +Y up, -Z forward).
 * Note: diag(1, -1, -1, 1) has det = +1 (a 180 deg rotation around X).
 */
export const OPENCV_TO_OPENGL_CAM = new THREE.Matrix4().set(
  1, 0, 0, 0,
  0, -1, 0, 0,
  0, 0, -1, 0,
  0, 0, 0, 1,
);

/**
 * Build an exact asymmetric pinhole projection matrix matching real camera intrinsics
 * (fx, fy, cx, cy, width, height) in OpenGL/Three.js NDC [-1, 1] x [-1, 1] x [-1, 1].
 *
 * Optionally adjusts the horizontal or vertical frustum extent to fit a target viewport
 * aspect ratio using 'contain' (letterbox) or 'cover' (crop) semantics while keeping
 * the exact principal point offset (cx, cy).
 */
export function buildPinholeProjectionMatrix(
  intrinsics: CameraIntrinsics,
  near = intrinsics.near ?? 0.02,
  far = intrinsics.far ?? 100.0,
  viewportAspect?: number,
  fitMode: 'stretch' | 'contain' | 'cover' = 'contain',
  out = new THREE.Matrix4(),
): THREE.Matrix4 {
  const { fx, fy, cx, cy, width, height } = intrinsics;
  if (fx <= 0 || fy <= 0 || width <= 0 || height <= 0) {
    throw new Error(`Invalid camera intrinsics: fx=${fx}, fy=${fy}, width=${width}, height=${height}`);
  }

  let scaleX = 1.0;
  let scaleY = 1.0;

  if (viewportAspect && viewportAspect > 0 && fitMode !== 'stretch') {
    const imageAspect = width / height;
    if (fitMode === 'contain') {
      if (viewportAspect > imageAspect) {
        scaleX = viewportAspect / imageAspect;
      } else {
        scaleY = imageAspect / viewportAspect;
      }
    } else if (fitMode === 'cover') {
      if (viewportAspect > imageAspect) {
        scaleY = imageAspect / viewportAspect;
      } else {
        scaleX = viewportAspect / imageAspect;
      }
    }
  }

  // Sensor plane bounds at z = -near in Three.js camera space (+X right, +Y up, -Z forward).
  // Pixel (0, 0) is top-left: x_cam = (0 - cx)/fx, y_cam = -(0 - cy)/fy = +cy/fy.
  // Pixel (W, H) is bottom-right: x_cam = (W - cx)/fx, y_cam = -(H - cy)/fy.
  const centerX = ((width * 0.5 - cx) / fx) * near;
  const halfW = ((width * 0.5) / fx) * near * scaleX;
  const left = centerX - halfW;
  const right = centerX + halfW;

  const centerY = ((cy - height * 0.5) / fy) * near;
  const halfH = ((height * 0.5) / fy) * near * scaleY;
  const bottom = centerY - halfH;
  const top = centerY + halfH;

  return out.makePerspective(left, right, top, bottom, near, far);
}

/**
 * Convert an OpenCV camera-to-world 4x4 row-major matrix (16 numbers) into a Three.js
 * world-space camera Matrix4 (column-major internal storage), optionally converting
 * from Z-up world coordinates to Three.js Y-up world coordinates.
 */
export function opencvCamToWorldToThreeMatrix(
  rowMajor4x4: ArrayLike<number>,
  worldUp: 'y' | 'z' = 'y',
  out = new THREE.Matrix4(),
): THREE.Matrix4 {
  const m = new THREE.Matrix4().set(
    rowMajor4x4[0], rowMajor4x4[1], rowMajor4x4[2], rowMajor4x4[3],
    rowMajor4x4[4], rowMajor4x4[5], rowMajor4x4[6], rowMajor4x4[7],
    rowMajor4x4[8], rowMajor4x4[9], rowMajor4x4[10], rowMajor4x4[11],
    rowMajor4x4[12], rowMajor4x4[13], rowMajor4x4[14], rowMajor4x4[15],
  );
  // T_three_c2w = (worldAlign) * T_opencv_c2w * OPENCV_TO_OPENGL_CAM
  out.copy(m).multiply(OPENCV_TO_OPENGL_CAM);
  if (worldUp === 'z') {
    out.premultiply(Z_UP_TO_Y_UP);
  }
  return out;
}

/**
 * Convert a rigid object/world 4x4 row-major matrix into a Three.js Matrix4,
 * optionally applying Z-up to Y-up world alignment.
 */
export function rigidRowMajorToThreeMatrix(
  rowMajor4x4: ArrayLike<number>,
  worldUp: 'y' | 'z' = 'y',
  out = new THREE.Matrix4(),
): THREE.Matrix4 {
  out.set(
    rowMajor4x4[0], rowMajor4x4[1], rowMajor4x4[2], rowMajor4x4[3],
    rowMajor4x4[4], rowMajor4x4[5], rowMajor4x4[6], rowMajor4x4[7],
    rowMajor4x4[8], rowMajor4x4[9], rowMajor4x4[10], rowMajor4x4[11],
    rowMajor4x4[12], rowMajor4x4[13], rowMajor4x4[14], rowMajor4x4[15],
  );
  if (worldUp === 'z') {
    // Similarity transform if mesh vertices are ALSO converted to Y-up,
    // or premultiply if mesh vertices stay in object-local frame.
    // Objects in Human2Sim store vertices in canonical object frame and T_obj2world in world frame,
    // so premultiplying by Z_UP_TO_Y_UP maps world output cleanly to Y-up!
    out.premultiply(Z_UP_TO_Y_UP);
  }
  return out;
}

/**
 * Project a 3D world point through a Three.js camera matrix (cam2world) and exact pinhole
 * projection matrix into image pixel coordinates [u, v, depthZ].
 */
export function projectWorldPointToPixel(
  worldPoint: THREE.Vector3,
  camToWorld: THREE.Matrix4,
  intrinsics: CameraIntrinsics,
): { u: number; v: number; depth: number; inFront: boolean } {
  const worldToCam = new THREE.Matrix4().copy(camToWorld).invert();
  const pCam = worldPoint.clone().applyMatrix4(worldToCam);
  // In Three.js camera space, in-front points have z < 0.
  const depth = -pCam.z;
  if (depth <= 1e-6) {
    return { u: NaN, v: NaN, depth, inFront: false };
  }
  const u = (pCam.x / depth) * intrinsics.fx + intrinsics.cx;
  const v = (-pCam.y / depth) * intrinsics.fy + intrinsics.cy;
  return { u, v, depth, inFront: true };
}

/**
 * Compute vertical FOV in degrees corresponding to pinhole (fy, height) for fallback displays.
 */
export function intrinsicsToVerticalFovDeg(intrinsics: CameraIntrinsics): number {
  return THREE.MathUtils.radToDeg(2 * Math.atan(intrinsics.height / (2 * intrinsics.fy)));
}

export interface OrbitFraming {
  position: THREE.Vector3;
  target: THREE.Vector3;
  fov: number;
}

function medianValue(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? 0.5 * (sorted[mid - 1] + sorted[mid]) : sorted[mid];
}

/**
 * Compute a horizon-level Orbit camera pose aligned with EgoCam's viewing cone
 * and centered on the active manipulation workspace (valid hands + tracked
 * non-MISSING object poses), avoiding empty-void off-axis framing.
 */
export function computeOrbitFraming(
  buffers: TrajectoryBuffers | null,
  intrinsics: CameraIntrinsics,
): OrbitFraming {
  const rawVfov =
    intrinsics.fy > 0 && intrinsics.height > 0 ? intrinsicsToVerticalFovDeg(intrinsics) : 50;
  const fov = Math.min(64, Math.max(46, rawVfov));

  const fallbackTarget = new THREE.Vector3(0.0, 0.08, 0.0);
  const fallbackPos = new THREE.Vector3(0.45, 0.42, 0.62);

  if (!buffers || buffers.numFrames === 0) {
    return { position: fallbackPos, target: fallbackTarget, fov };
  }

  const m = new THREE.Matrix4();
  const camPos = new THREE.Vector3();
  const camQuat = new THREE.Quaternion();
  const camScale = new THREE.Vector3();
  let hasCam = false;

  for (let i = 0; i < buffers.numFrames; i++) {
    if (buffers.cameraValid[i] !== 0) {
      m.fromArray(buffers.cameraMatrices, i * 16);
      m.decompose(camPos, camQuat, camScale);
      if (Number.isFinite(camPos.x) && Number.isFinite(camPos.y) && Number.isFinite(camPos.z)) {
        hasCam = true;
        break;
      }
    }
  }

  const forward = hasCam
    ? new THREE.Vector3(0, 0, -1).applyQuaternion(camQuat).normalize()
    : new THREE.Vector3(0, -0.4, -0.9).normalize();

  const xs: number[] = [];
  const ys: number[] = [];
  const zs: number[] = [];
  const tmpPos = new THREE.Vector3();
  const rel = new THREE.Vector3();
  const stride = Math.max(1, Math.floor(buffers.numFrames / 40));

  const pushIfPlausible = (p: THREE.Vector3) => {
    if (!Number.isFinite(p.x) || !Number.isFinite(p.y) || !Number.isFinite(p.z)) return;
    if (hasCam) {
      rel.subVectors(p, camPos);
      const depth = rel.dot(forward);
      if (depth < 0.08 || depth > 3.5 || rel.length() > 4.0) return;
    }
    xs.push(p.x);
    ys.push(p.y);
    zs.push(p.z);
  };

  for (let i = 0; i < buffers.numFrames; i += stride) {
    if (buffers.leftHandValid[i] !== 0) {
      m.fromArray(buffers.leftHandWristMatrices, i * 16);
      tmpPos.setFromMatrixPosition(m);
      pushIfPlausible(tmpPos);
    }
    if (buffers.rightHandValid[i] !== 0) {
      m.fromArray(buffers.rightHandWristMatrices, i * 16);
      tmpPos.setFromMatrixPosition(m);
      pushIfPlausible(tmpPos);
    }
    if (buffers.objectStatus[i] !== TRACKING_STATUS.MISSING) {
      m.fromArray(buffers.objectMatrices, i * 16);
      tmpPos.setFromMatrixPosition(m);
      pushIfPlausible(tmpPos);
    }
  }

  const target =
    xs.length > 0
      ? new THREE.Vector3(medianValue(xs), medianValue(ys), medianValue(zs))
      : hasCam
        ? camPos.clone().addScaledVector(forward, 0.65)
        : fallbackTarget;

  if (!hasCam) {
    return {
      position: target.clone().add(new THREE.Vector3(0.45, 0.36, 0.58)),
      target,
      fov,
    };
  }

  // Pull back slightly behind and above EgoCam along its optical axis so the
  // tabletop fills the viewport while staying inside the observed 3DGS cone.
  const position = camPos
    .clone()
    .addScaledVector(forward, -0.12)
    .add(new THREE.Vector3(0, 0.08, 0));

  const offset = position.clone().sub(target);
  const dist = offset.length();
  if (dist < 0.35) {
    const dir = dist > 1e-4 ? offset.normalize() : forward.clone().negate();
    position.copy(target).addScaledVector(dir, 0.45);
  }

  return { position, target, fov };
}
