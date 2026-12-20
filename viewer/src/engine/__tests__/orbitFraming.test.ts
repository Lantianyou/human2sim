import * as THREE from 'three';
import { describe, expect, it } from 'vite-plus/test';
import { computeOrbitFraming } from '../cameraMath';
import { TRACKING_STATUS, type CameraIntrinsics, type TrajectoryBuffers } from '../../types/dataset';

function makeBuffers(opts: {
  camPos: [number, number, number];
  camLookAt: [number, number, number];
  handPos?: [number, number, number];
  objPos?: [number, number, number];
  objStatus?: number;
}): TrajectoryBuffers {
  const numFrames = 4;
  const cameraMatrices = new Float32Array(numFrames * 16);
  const cameraValid = new Uint8Array(numFrames).fill(1);
  const camObj = new THREE.PerspectiveCamera();
  camObj.position.set(...opts.camPos);
  camObj.up.set(0, 1, 0);
  camObj.lookAt(...opts.camLookAt);
  camObj.updateMatrix();
  for (let i = 0; i < numFrames; i++) {
    camObj.matrix.toArray(cameraMatrices, i * 16);
  }

  const objectMatrices = new Float32Array(numFrames * 16);
  const objectStatus = new Uint8Array(numFrames).fill(opts.objStatus ?? TRACKING_STATUS.OBSERVED);
  const objMat = new THREE.Matrix4().makeTranslation(...(opts.objPos ?? [0, 0, -1]));
  for (let i = 0; i < numFrames; i++) {
    objMat.toArray(objectMatrices, i * 16);
  }

  const leftHandWristMatrices = new Float32Array(numFrames * 16);
  const leftHandValid = new Uint8Array(numFrames).fill(opts.handPos ? 1 : 0);
  if (opts.handPos) {
    const hm = new THREE.Matrix4().makeTranslation(...opts.handPos);
    for (let i = 0; i < numFrames; i++) hm.toArray(leftHandWristMatrices, i * 16);
  }

  return {
    numFrames,
    fps: 30,
    cameraMatrices,
    cameraValid,
    objectMatrices,
    objectStatus,
    reprojectionErrorPx: new Float32Array(numFrames),
    projectedObject2D: new Float32Array(numFrames * 3),
    leftHandWristMatrices,
    rightHandWristMatrices: new Float32Array(numFrames * 16),
    leftHandJoints: new Float32Array(numFrames * 63),
    rightHandJoints: new Float32Array(numFrames * 63),
    leftHandValid,
    rightHandValid: new Uint8Array(numFrames),
    contacts: {
      frameIndex: [],
      positions: new Float32Array(0),
      normals: new Float32Array(0),
      signedDistanceMm: new Float32Array(0),
      handSide: new Uint8Array(0),
      graspMask: new Uint8Array(numFrames),
      penetrationMmPerFrame: new Float32Array(numFrames),
      contactGapMmPerFrame: new Float32Array(numFrames),
    },
    rollouts: [],
  };
}

describe('computeOrbitFraming', () => {
  const intrinsics: CameraIntrinsics = {
    fx: 642,
    fy: 642,
    cx: 640,
    cy: 480,
    width: 1280,
    height: 960,
  };

  it('ignores MISSING object poses and frames the active hand workspace along EgoCam axis', () => {
    const buffers = makeBuffers({
      camPos: [0, 1.2, 0.5],
      camLookAt: [0, 0.6, -0.3],
      handPos: [0.05, 0.65, -0.25],
      objPos: [-5.0, -3.0, 2.0], // stray missing pose far off-axis
      objStatus: TRACKING_STATUS.MISSING,
    });

    const framing = computeOrbitFraming(buffers, intrinsics);
    expect(framing.target.distanceTo(new THREE.Vector3(0.05, 0.65, -0.25))).toBeLessThan(1e-4);
    expect(framing.fov).toBeGreaterThanOrEqual(46);
    expect(framing.fov).toBeLessThanOrEqual(64);
    // Eye stays slightly behind and above EgoCam (never jumping off into +0.35/+0.35/+0.35 void)
    expect(framing.position.y).toBeGreaterThan(1.2);
    expect(framing.position.z).toBeGreaterThan(0.5);
  });

  it('falls back along EgoCam optical axis when neither hands nor object are valid', () => {
    const buffers = makeBuffers({
      camPos: [1, 1, 1],
      camLookAt: [1, 0.5, 0],
      objStatus: TRACKING_STATUS.MISSING,
    });

    const framing = computeOrbitFraming(buffers, intrinsics);
    const expectedForward = new THREE.Vector3(0, -0.5, -1).normalize();
    const actualDir = framing.target.clone().sub(new THREE.Vector3(1, 1, 1)).normalize();
    expect(actualDir.dot(expectedForward)).toBeGreaterThan(0.999);
  });
});
