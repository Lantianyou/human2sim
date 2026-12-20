# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Adapter converting legacy ``result/`` bundles to Scene Dataset v2 (``.h2s``)."""

from __future__ import annotations

import json
from pathlib import Path
import pickle
import warnings

import numpy as np
import trimesh

from v2d_dataset.env_lighting import extract_env_lighting_from_file
from v2d_dataset.schema import (
    TRACKING_MODE_TO_STATUS,
    CameraModel,
    TrackingStatus,
)
from v2d_dataset.writer import SceneDatasetWriter


def _export_glb_if_needed(src_mesh: Path, dst_glb: Path) -> Path:
    loaded = trimesh.load(str(src_mesh), process=False)
    dst_glb.parent.mkdir(parents=True, exist_ok=True)
    loaded.export(str(dst_glb))
    return dst_glb


def _write_hand_meshes(
    writer: SceneDatasetWriter, arrays: dict[str, np.ndarray], assets_root: Path,
) -> None:
    """Optional offline MANO skinning. Keep the original tracks for other consumers."""
    try:
        from v2d.common.mano import load_mano_right_model, mano_faces, mano_vertices_world

        model = load_mano_right_model(assets_root)
    except (ImportError, OSError, EOFError, pickle.UnpicklingError, KeyError, ValueError) as exc:
        warnings.warn(f"MANO mesh export skipped, using joint preview ({exc})", stacklevel=2)
        return

    required = ("finger_pose", "betas", "wrist_orient_in_camera", "wrist_trans_in_camera")
    for side in writer.manifest.hands:
        prefix = f"hand_{side}_"
        if any(prefix + field not in arrays for field in required):
            continue
        valid = arrays[prefix + "is_valid"].astype(bool)
        vertices = f"tracks/{prefix}vertices.npy"
        faces = f"tracks/{prefix}faces.npy"
        # Stream to the staging directory so long clips do not require a second
        # full copy in memory. Invalid rows stay zero and use the track's valid mask.
        positions = np.lib.format.open_memmap(
            writer.root / vertices, mode="w+", dtype="<f4",
            shape=(len(valid), len(model["v_template"]), 3),
        )
        for frame in np.flatnonzero(valid):
            positions[frame] = mano_vertices_world(model, arrays, side, frame)
        positions.flush()
        del positions
        np.save(writer.root / faces, mano_faces(model, side), allow_pickle=False)
        writer.manifest.metadata.setdefault("hand_meshes", {})[side] = {
            "vertices": vertices, "faces": faces,
        }


def legacy_bundle_to_h2s(
    result_dir: str | Path,
    output_dir: str | Path,
    *,
    dataset_id: str | None = None,
    object_id: str = "obj_01",
    fps: float | None = None,
    source_video_path: str | Path | None = None,
    mano_assets_root: str | Path | None = None,
    prefer_parquet: bool = True,
) -> Path:
    """Convert a legacy ``result/`` bundle (``result.npz`` + ``manifest.json``) to ``.h2s`` v2."""
    src_root = Path(result_dir).expanduser().resolve()
    npz_path = src_root / "result.npz"
    manifest_path = src_root / "manifest.json"
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing result.npz in {src_root}")
    legacy_manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    )

    with np.load(npz_path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}

    c2w = arrays["camera_to_world_transform"].astype(np.float64)
    n_frames = int(c2w.shape[0])
    cam_valid = arrays.get("camera_is_valid", np.ones((n_frames,), dtype=bool)).astype(bool)

    intr_arr = arrays["camera_intrinsics"].astype(np.float64).reshape(4)
    fx, fy, cx, cy = [float(x) for x in intr_arr]
    width = int(round(cx * 2.0)) if cx > 0 else 640
    height = int(round(cy * 2.0)) if cy > 0 else 480
    # Try to read exact width/height from original intrinsics_path if accessible
    intr_src = legacy_manifest.get("sources", {}).get("intrinsics_path")
    if intr_src and Path(intr_src).is_file():
        try:
            intr_meta = json.loads(Path(intr_src).read_text(encoding="utf-8"))
            width = int(intr_meta.get("width", width))
            height = int(intr_meta.get("height", height))
        except Exception:
            pass

    eff_fps = float(
        fps
        if fps is not None
        else legacy_manifest.get("fps", float(arrays["fps"]) if "fps" in arrays else 30.0)
    )
    grav = legacy_manifest.get("gravity_alignment") or {}
    world_up = str(grav.get("target", "z_up"))

    with SceneDatasetWriter(
        output_dir,
        dataset_id=dataset_id or src_root.name,
        num_frames=n_frames,
        fps=eff_fps,
        world_up=world_up,
        camera=CameraModel(fx=fx, fy=fy, cx=cx, cy=cy, width=width, height=height),
        prefer_parquet=prefer_parquet,
        atomic=True,
    ) as writer:
        writer.manifest.gravity_alignment = grav or None
        writer.manifest.metadata["replay_export_version"] = 1
        writer.manifest.metadata["legacy_manifest_sources"] = legacy_manifest.get("sources", {})

        # Timestamps
        if "frame_timestamps_sec" in arrays:
            ts = arrays["frame_timestamps_sec"].astype(np.float64)
        else:
            ts = np.arange(n_frames, dtype=np.float64) / eff_fps
        writer.write_timestamps(ts)

        # Camera track
        writer.write_camera_track(c2w, valid=cam_valid)

        # Object track + status_enum from point2pose tracking mode if available
        o2w = arrays["object_to_world_transform"].astype(np.float64)
        obj_valid = arrays.get("object_is_valid", np.ones((n_frames,), dtype=bool)).astype(bool)
        tracking_modes = (
            legacy_manifest.get("sources", {}).get("object_tracking", {}).get("mode", [])
        )
        if len(tracking_modes) == n_frames:
            status_enum = np.array(
                [int(TRACKING_MODE_TO_STATUS.get(str(m), TrackingStatus.OBSERVED)) for m in tracking_modes],
                dtype=np.int8,
            )
        else:
            status_enum = np.where(
                obj_valid, int(TrackingStatus.OBSERVED), int(TrackingStatus.MISSING)
            ).astype(np.int8)
        writer.write_object_track(object_id, o2w, valid=obj_valid, status_enum=status_enum)

        # Object mesh & optional GLB / Gaussians
        mesh_info = legacy_manifest.get("mesh", {})
        obj_mesh_file = src_root / mesh_info.get("mesh", "mesh.obj")
        glb_rel = mesh_info.get("glb")
        glb_file = (src_root / glb_rel) if glb_rel else (src_root / "mesh.glb")
        gs_candidates = (
            mesh_info.get("gaussians_spz"),
            mesh_info.get("gaussians_ply"),
            legacy_manifest.get("object_gaussians"),
        )
        obj_gs_file = next(
            (src_root / rel for rel in gs_candidates if rel and (src_root / rel).is_file()), None
        )

        temp_glb: Path | None = None
        if not glb_file.is_file() and obj_mesh_file.is_file():
            temp_glb = writer.root / "_tmp_obj.glb"
            _export_glb_if_needed(obj_mesh_file, temp_glb)
            glb_file = temp_glb

        writer.add_object(
            object_id,
            name=object_id,
            visual_glb_path=glb_file if glb_file.is_file() else None,
            visual_obj_path=obj_mesh_file if obj_mesh_file.is_file() else None,
            gaussians_ply_path=(
                obj_gs_file if obj_gs_file and obj_gs_file.suffix.lower() == ".ply" else None
            ),
            gaussians_spz_path=(
                obj_gs_file if obj_gs_file and obj_gs_file.suffix.lower() == ".spz" else None
            ),
            scale_baked=mesh_info.get("vertex_scale_applied", [1.0, 1.0, 1.0]),
        )
        if temp_glb is not None and temp_glb.exists():
            temp_glb.unlink()

        # Static scene assets
        static_info = legacy_manifest.get("static_scene") or {}
        gs_rel = static_info.get("gaussians_ply")
        gs_path = (src_root / gs_rel) if gs_rel else None
        vis_rel = static_info.get("mesh_ply") or static_info.get("mesh_obj")
        vis_path = (src_root / vis_rel) if vis_rel else None
        coll_rel = static_info.get("collision_mesh")
        coll_path = (src_root / coll_rel) if coll_rel else None

        env_lighting = None
        if gs_path is not None and gs_path.is_file():
            env_lighting = extract_env_lighting_from_file(gs_path)

        if any(p is not None and p.is_file() for p in (gs_path, vis_path, coll_path)):
            writer.set_static_scene(
                gaussians_ply_path=gs_path if gs_path and gs_path.is_file() else None,
                visual_mesh_path=vis_path if vis_path and vis_path.is_file() else None,
                collision_mesh_path=coll_path if coll_path and coll_path.is_file() else None,
                env_lighting=env_lighting,
                method=str(static_info.get("method", "gaussian_wrapping")),
                gravity_aligned=bool(static_info.get("gravity_aligned", False)),
            )

        # Hand tracks
        for side in ("left", "right"):
            prefix = f"hand_{side}_"
            if f"{prefix}is_valid" not in arrays:
                continue
            h_valid = arrays[f"{prefix}is_valid"].astype(bool)
            if not h_valid.any():
                continue
            writer.write_hand_track(
                side,
                arrays[f"{prefix}wrist_to_world_transform"],
                valid=h_valid,
                betas=arrays.get(f"{prefix}betas"),
                wrist_orient_cam=arrays.get(f"{prefix}wrist_orient_in_camera"),
                wrist_trans_cam=arrays.get(f"{prefix}wrist_trans_in_camera"),
                finger_pose=arrays.get(f"{prefix}finger_pose"),
                scale=arrays.get(f"{prefix}scale"),
            )

        if mano_assets_root is not None and writer.manifest.hands:
            _write_hand_meshes(writer, arrays, Path(mano_assets_root))

        # Contacts from contacts.npz if present
        contacts_npz = src_root / "contacts.npz"
        if contacts_npz.is_file():
            with np.load(contacts_npz, allow_pickle=False) as cdata:
                rows_frame: list[int] = []
                rows_side: list[str] = []
                rows_active: list[bool] = []
                rows_score: list[float] = []
                rows_pen_mm: list[float] = []
                rows_gap_mm: list[float] = []
                rows_targets: list[list[list[float]]] = []
                rows_normals: list[list[list[float]]] = []
                rows_weights: list[list[float]] = []
                for side in ("left", "right"):
                    if f"{side}_contact" not in cdata:
                        continue
                    active = cdata[f"{side}_contact"].astype(bool)
                    score = cdata.get(f"{side}_score", np.zeros(n_frames, dtype=np.float32))
                    pen_m = cdata.get(f"{side}_penetration_m", np.zeros(n_frames, dtype=np.float32))
                    gap_m = cdata.get(f"{side}_gap_m", np.zeros(n_frames, dtype=np.float32))
                    w_arr = cdata.get(f"{side}_weight")
                    t_arr = cdata.get(f"{side}_target_object")
                    n_arr = cdata.get(f"{side}_normal_object")
                    for fidx in range(n_frames):
                        rows_frame.append(fidx)
                        rows_side.append(side)
                        rows_active.append(bool(active[fidx]))
                        rows_score.append(float(score[fidx]))
                        rows_pen_mm.append(float(pen_m[fidx]) * 1000.0)
                        rows_gap_mm.append(float(gap_m[fidx]) * 1000.0)
                        if w_arr is not None and active[fidx]:
                            ids = np.flatnonzero(w_arr[fidx] > 0)
                            rows_targets.append(t_arr[fidx, ids].tolist() if t_arr is not None else [])
                            rows_normals.append(n_arr[fidx, ids].tolist() if n_arr is not None else [])
                            rows_weights.append(w_arr[fidx, ids].tolist())
                        else:
                            rows_targets.append([])
                            rows_normals.append([])
                            rows_weights.append([])
                if rows_frame:
                    writer.write_contacts(
                        {
                            "frame_index": np.asarray(rows_frame, dtype=np.int32),
                            "side": rows_side,
                            "active": np.asarray(rows_active, dtype=bool),
                            "score": np.asarray(rows_score, dtype=np.float32),
                            "penetration_mm": np.asarray(rows_pen_mm, dtype=np.float32),
                            "gap_mm": np.asarray(rows_gap_mm, dtype=np.float32),
                            "target_points_json": [json.dumps(x) for x in rows_targets],
                            "normal_vectors_json": [json.dumps(x) for x in rows_normals],
                            "weights_json": [json.dumps(x) for x in rows_weights],
                        }
                    )

        if source_video_path is not None and Path(source_video_path).is_file():
            writer.add_raw_asset("source_video", source_video_path, dest_name="source_video.mp4")

        return writer.commit()
