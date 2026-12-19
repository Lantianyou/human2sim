#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read the licensed MANO_RIGHT model shared by reconstruction and export."""

import math
import pickle
from pathlib import Path

import numpy as np


class _Ch:
    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def __init__(self, x=None, *args, **kwargs):
        self._state = {"x": np.asarray(x)} if x is not None else {}

    def __setstate__(self, state):
        self._state = state if isinstance(state, dict) else {"x": state}

    def _resolve(self) -> np.ndarray:
        state = self._state
        if "x" in state:
            x = state["x"]
            return x._resolve() if isinstance(x, _Ch) else np.asarray(x)
        if "a" in state and "idxs" in state:
            a = state["a"]
            a = a._resolve() if isinstance(a, _Ch) else np.asarray(a)
            result = a.reshape(-1)[np.asarray(state["idxs"])]
            preferred_shape = state.get("preferred_shape")
            return result.reshape(preferred_shape) if preferred_shape is not None else result
        return np.array([])

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self._resolve(), dtype=dtype)

    @property
    def r(self):
        return self._resolve()


class _ManoUnpickler(pickle.Unpickler):
    """Resolve legacy chumpy arrays without registering global stub modules."""

    def find_class(self, module, name):
        if module == "chumpy" or module.startswith("chumpy."):
            return _Ch
        return super().find_class(module, name)


def _resolve_mano_right_path(root: Path) -> Path:
    candidates = (
        root / "MANO_RIGHT.pkl",
        root / "models" / "MANO_RIGHT.pkl",
        root / "mano" / "MANO_RIGHT.pkl",
    )
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not find MANO_RIGHT.pkl under {root}")


def load_mano_right_model(root: Path) -> dict[str, np.ndarray]:
    path = _resolve_mano_right_path(root)
    with path.open("rb") as f:
        raw = _ManoUnpickler(f, encoding="latin1").load()
    model = {
        "v_template": np.asarray(raw["v_template"], dtype=np.float64),
        "shapedirs": np.asarray(raw["shapedirs"], dtype=np.float64),
        "posedirs": np.asarray(raw["posedirs"], dtype=np.float64),
        "weights": np.asarray(raw["weights"], dtype=np.float64),
        "faces": np.asarray(raw["f"], dtype=np.int32),
        "parents": np.asarray(raw["kintree_table"][0], dtype=np.int32),
    }
    model["J_regressor"] = np.asarray(
        raw["J_regressor"].todense()
        if hasattr(raw["J_regressor"], "todense")
        else raw["J_regressor"],
        dtype=np.float64,
    )
    return model


def _rodrigues(r: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(r))
    if theta < 1e-8:
        return np.eye(3, dtype=np.float64)
    axis = np.asarray(r, dtype=np.float64) / theta
    K = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def _mano_forward_camera(
    model: dict[str, np.ndarray],
    global_orient: np.ndarray,
    hand_pose: np.ndarray,
    betas: np.ndarray,
    transl: np.ndarray,
    is_right: bool,
    hand_scale: float,
) -> np.ndarray:
    full_pose = np.concatenate(
        [np.asarray(global_orient, dtype=np.float64), np.asarray(hand_pose, dtype=np.float64)],
        axis=0,
    )
    v_shaped = model["v_template"] + np.einsum("ijk,k->ij", model["shapedirs"], np.asarray(betas, dtype=np.float64))
    J = model["J_regressor"] @ v_shaped
    R = np.stack([_rodrigues(full_pose[3 * i : 3 * i + 3]) for i in range(16)], axis=0)
    pose_feature = (R[1:] - np.eye(3, dtype=np.float64)).reshape(-1)
    v_posed = v_shaped + np.einsum("ijk,k->ij", model["posedirs"], pose_feature)

    parents = model["parents"]
    G = np.zeros((16, 4, 4), dtype=np.float64)
    for joint_idx in range(16):
        local = np.eye(4, dtype=np.float64)
        local[:3, :3] = R[joint_idx]
        local[:3, 3] = J[joint_idx] if joint_idx == 0 else J[joint_idx] - J[parents[joint_idx]]
        G[joint_idx] = G[parents[joint_idx]] @ local if joint_idx > 0 else local

    G_final = np.zeros((16, 4, 4), dtype=np.float64)
    for joint_idx in range(16):
        offset = np.eye(4, dtype=np.float64)
        offset[:3, 3] = -J[joint_idx]
        G_final[joint_idx] = G[joint_idx] @ offset

    T = np.einsum("vk,kij->vij", model["weights"], G_final)
    v_homo = np.concatenate([v_posed, np.ones((len(v_posed), 1), dtype=np.float64)], axis=1)
    verts = np.einsum("vij,vj->vi", T, v_homo)[:, :3]
    if not is_right:
        verts[:, 0] *= -1.0
    if abs(float(hand_scale) - 1.0) > 1e-8:
        center = verts.mean(axis=0, keepdims=True)
        verts = (verts - center) * float(hand_scale) + center
    return verts + np.asarray(transl, dtype=np.float64)[None, :]


def mano_faces(model: dict[str, np.ndarray], side: str) -> np.ndarray:
    """Reverse the mirrored left mesh's winding to keep normals outward."""
    faces = np.asarray(model["faces"], dtype=np.int32)
    return np.ascontiguousarray(faces[:, [0, 2, 1]] if side == "left" else faces)


def mano_vertices_world(
    model: dict[str, np.ndarray], arrays: dict[str, np.ndarray], side: str, frame: int,
) -> np.ndarray:
    """Skin one valid result.npz hand frame and place it in the bundle's world frame."""
    prefix = f"hand_{side}_"
    scale = arrays.get(prefix + "scale")
    vertices = _mano_forward_camera(
        model=model,
        global_orient=arrays[prefix + "wrist_orient_in_camera"][frame].reshape(3),
        hand_pose=arrays[prefix + "finger_pose"][frame].reshape(45),
        betas=arrays[prefix + "betas"].reshape(10),
        transl=arrays[prefix + "wrist_trans_in_camera"][frame].reshape(3),
        is_right=side == "right",
        hand_scale=float(scale[frame]) if scale is not None else 1.0,
    )
    c2w = arrays["camera_to_world_transform"][frame]
    return vertices @ c2w[:3, :3].T + c2w[:3, 3]
