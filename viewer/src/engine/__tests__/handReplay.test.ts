import { describe, expect, it, vi } from 'vite-plus/test';
import { loadDatasetV2FromFileMap } from '../DatasetLoader';
import type { VirtualFileMap } from '../../types/dataset';
import { PlaybackController } from '../PlaybackController';

function npy(shape: number[], data: Float32Array | Int32Array): Uint8Array {
  const dtype = data instanceof Float32Array ? '<f4' : '<i4';
  const header = `{'descr': '${dtype}', 'fortran_order': False, 'shape': (${shape.join(', ')}), }`;
  const text = header.padEnd(117) + '\n';
  const bytes = new Uint8Array(128 + data.byteLength);
  bytes.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0, 118, 0]);
  bytes.set(new TextEncoder().encode(text), 10);
  bytes.set(new Uint8Array(data.buffer), 128);
  return bytes;
}

function handFiles(lastIndex = 2): VirtualFileMap {
  const dataset = {
    num_frames: 4, world_up: 'z_up',
    tracks: { hand_left: 'hands.json', hand_right: 'hands.json' },
    metadata: { hand_meshes: { right: { vertices: 'positions.npy', faces: 'faces.npy' } } },
  };
  const rows = [2, 11, 2, 2].map((axis, frame) => {
    const pose = new Array(45).fill(0);
    pose[axis] = frame === 3 ? -0.9 : 0.9;
    return { tx: 0, valid: frame !== 2, finger_pose: pose };
  });
  const positions = new Float32Array(4 * 9);
  positions.set([1, 2, 3], 0);
  positions.set([3, 4, 5], 9);
  positions.set([7, 8, 9], 27);
  return {
    async getText(path) {
      if (path === 'dataset.json') return JSON.stringify(dataset);
      return path === 'hands.json' ? JSON.stringify(rows) : null;
    },
    async getBytes(path) {
      if (path === 'positions.npy') return npy([4, 3, 3], positions);
      if (path === 'faces.npy') return npy([1, 3], new Int32Array([0, 1, lastIndex]));
      return null;
    },
    async createBlobUrl() { return null; },
    listPaths() { return ['dataset.json', 'hands.json', 'positions.npy', 'faces.npy']; },
  };
}

describe('Hand replay', () => {
  it('converts skinned vertices to Y-up once and never interpolates across a missing hand', async () => {
    const { trajectories } = await loadDatasetV2FromFileMap(handFiles());
    const player = new PlaybackController();
    player.loadTrajectories(trajectories);
    expect(trajectories.handMeshes?.right?.indices).toEqual(new Uint32Array([0, 1, 2]));
    const vertices = new Float32Array(9);
    expect(player.sampleHandVertices('left', vertices, 0)).toBe(false);
    expect(player.sampleHandVertices('right', vertices, 0.5)).toBe(true);
    expect(Array.from(vertices.slice(0, 3))).toEqual([2, 4, -3]);
    expect(player.sampleHandVertices('right', vertices, 1.9)).toBe(true);
    expect(Array.from(vertices.slice(0, 3))).toEqual([3, 5, -4]);
    expect(player.sampleHandVertices('right', vertices, 2)).toBe(false);
    expect(player.sampleHandVertices('right', vertices, 2.9)).toBe(false);
    expect(player.sampleHandVertices('right', vertices, 3)).toBe(true);
    expect(Array.from(vertices.slice(0, 3))).toEqual([7, 9, -8]);
  });

  it('preserves which finger moved and the sign of equal-magnitude poses without a mesh', async () => {
    const { trajectories } = await loadDatasetV2FromFileMap(handFiles());
    const joints = trajectories.leftHandJoints;
    const tip = (frame: number, joint: number) => {
      const i = frame * 63 + joint * 3;
      return joints.slice(i, i + 3);
    };
    expect(tip(0, 8)).not.toEqual(tip(1, 8)); // index vs middle
    expect(tip(0, 12)).not.toEqual(tip(1, 12));
    expect(tip(0, 16)).toEqual(tip(1, 16)); // ring stays still
    expect(tip(0, 8)[2]).toBeGreaterThan(tip(1, 8)[2]);
    expect(tip(3, 8)[2]).toBeLessThan(tip(1, 8)[2]);
  });

  it('falls back to the tracked joints when an optional mesh has out-of-range faces', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      const { trajectories } = await loadDatasetV2FromFileMap(handFiles(3));
      expect(trajectories.handMeshes?.right).toBeUndefined();
      expect(trajectories.rightHandValid[0]).toBe(1);
      expect(warn).toHaveBeenCalledOnce();
    } finally {
      warn.mockRestore();
    }
  });
});
