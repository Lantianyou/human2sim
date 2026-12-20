import React, { useEffect, useRef } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import * as THREE from 'three';
import type { ComponentRef } from 'react';
import { buildPinholeProjectionMatrix, computeOrbitFraming } from '../engine/cameraMath';
import { studioPlayback } from '../engine/PlaybackController';
import { useUIStore } from '../state/uiStore';
import type { CameraIntrinsics } from '../types/dataset';

interface CameraSystemProps {
  intrinsics: CameraIntrinsics;
}

/**
 * Unified camera rig & master playback driver:
 * - Drives `studioPlayback.advance(delta)` once per frame with ZERO React re-renders.
 * - `orbit`: smooth damped OrbitControls around the tabletop workspace.
 * - `egocam`: exact physical camera extrinsics + asymmetric pinhole projection matrix
 *   matching `(fx, fy, cx, cy, width, height)` for sub-pixel alignment with source video.
 * - `follow`: smooth third-person chase camera tracking the manipulated object.
 */
export function CameraSystem({ intrinsics }: CameraSystemProps) {
  const { camera, size, renderer } = useThree() as unknown as {
    camera: THREE.PerspectiveCamera;
    size: { width: number; height: number };
    renderer?: THREE.WebGLRenderer;
  };
  const controlsRef = useRef<ComponentRef<typeof OrbitControls> | null>(null);
  const cameraPreset = useUIStore((s) => s.cameraPreset);
  const dataset = useUIStore((s) => s.dataset);
  const snapshotRequestId = useUIStore((s) => s.snapshotRequestId);
  const lastSnapRef = useRef(snapshotRequestId);

  // Scratch objects (zero per-frame allocation)
  const camMat = useRef(new THREE.Matrix4());
  const objMat = useRef(new THREE.Matrix4());
  const pos = useRef(new THREE.Vector3());
  const quat = useRef(new THREE.Quaternion());
  const scl = useRef(new THREE.Vector3());
  const target = useRef(new THREE.Vector3());
  const desired = useRef(new THREE.Vector3());

  // Restore standard perspective projection & auto-frame around active scene when switching to Orbit
  useEffect(() => {
    if (cameraPreset !== 'egocam') {
      const framing = computeOrbitFraming(studioPlayback.getBuffers(), intrinsics);
      camera.fov = framing.fov;
      camera.aspect = Math.max(0.1, size.width / Math.max(1, size.height));
      camera.near = 0.02;
      camera.far = 100;
      camera.up.set(0, 1, 0);
      camera.updateProjectionMatrix();
      if (cameraPreset === 'orbit') {
        target.current.copy(framing.target);
        camera.position.copy(framing.position);
        camera.lookAt(target.current);
        camera.updateMatrixWorld(true);
        if (controlsRef.current) {
          controlsRef.current.target.copy(target.current);
          controlsRef.current.update();
        }
      }
    }
  }, [cameraPreset, dataset, camera, size.width, size.height, intrinsics]);

  // Handle PNG snapshot export requests from TopToolbar
  useEffect(() => {
    if (snapshotRequestId === lastSnapRef.current) return;
    lastSnapRef.current = snapshotRequestId;
    const canvas = renderer?.domElement;
    if (!canvas) return;
    try {
      const dataUrl = canvas.toDataURL('image/png');
      const a = document.createElement('a');
      a.href = dataUrl;
      a.download = `human2sim_frame_${String(studioPlayback.currentFrame).padStart(5, '0')}.png`;
      a.click();
    } catch {
      // Ignore tainted or non-preserveDrawingBuffer canvas snapshots
    }
  }, [snapshotRequestId, renderer]);

  useFrame((_state, delta) => {
    // Master imperative timeline advance (zero React state updates)
    studioPlayback.advance(delta);

    if (cameraPreset === 'egocam') {
      const ok = studioPlayback.sampleCameraMatrix(camMat.current);
      if (ok) {
        camMat.current.decompose(pos.current, quat.current, scl.current);
        camera.position.copy(pos.current);
        camera.quaternion.copy(quat.current);
        camera.updateMatrixWorld(true);
      }
      const viewportAspect = size.width / Math.max(1, size.height);
      buildPinholeProjectionMatrix(
        intrinsics,
        intrinsics.near ?? 0.02,
        intrinsics.far ?? 100,
        viewportAspect,
        'contain',
        camera.projectionMatrix,
      );
      camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
    } else if (cameraPreset === 'follow') {
      const ok = studioPlayback.sampleObjectMatrix(objMat.current);
      if (ok) {
        target.current.setFromMatrixPosition(objMat.current);
        desired.current.set(
          target.current.x + 0.42,
          Math.max(0.28, target.current.y + 0.34),
          target.current.z + 0.56,
        );
        camera.position.lerp(desired.current, Math.min(1, delta * 5.0));
        camera.lookAt(target.current);
      }
    }
  });

  return cameraPreset === 'orbit' ? (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enableDamping
      dampingFactor={0.08}
      minDistance={0.18}
      maxDistance={6.0}
      target={[0, 0.08, 0]}
    />
  ) : null;
}
