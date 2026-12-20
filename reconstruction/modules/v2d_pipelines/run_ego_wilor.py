# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Monocular egocentric reconstruction pipeline.

Runs the ViDiHand2 + SAM 3.1 + Depth Pro 2-L + GenIA + Point2Pose + ViPE4D +
EgoMatrix + Gaussian Wrapping + GeoCalib reconstruction stack.

Steps:
  0.  AnyCalib undistortion             [optional, --undistort]
  0b. GeoCalib intrinsics + gravity     [optional, --run_geocalib/--gravity_align]
  1.  Extract frames
  2.  Depth Pro 2-L depth + intrinsics  -> depth/ + intrinsics_stable.json
  3.  ViDiHand2 whole-video hand poses  -> vidihand/ + vidihand_native/
  4.  Build SAM 3.1 prompts             -> sam2_prompts.json + hand_tracks.json
  5.  SAM 3.1 mask propagation          -> masks/{1,2,...}/*.png
  6.  Render prompts + masks overlays   -> prompts_overlay.png, masks_overlay.mp4
  7a. EgoMatrix scale registration      [--egomatrix] -> egomatrix/depth/ + anchor.json
  7b. ViPE4D SLAM trajectory            [optional, --run_slam] -> slam_poses/
  8.  Object branch (GenIA + Point2Pose)[--object_prompt]
  9.  Gaussian Wrapping static scene    [optional, --run_static_scene] -> static_scene/
  10. Package result bundle + EgoMatrix contact refinement -> result/
  11. GeoCalib gravity alignment        [optional, --gravity_align]

Run from reconstruction/.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

from v2d.anycalib.docker.run_video_to_calibration import (
    run_video_to_calibration as run_anycalib_video_to_calibration,
)
from v2d.common.datatypes import BoundingBox, Point, Sam2Prompt, Sam2Prompts
from v2d.common.result_bundle import (
    gravity_align_result_bundle,
    result_bundle_has_gravity_alignment,
    write_result_bundle,
)
from v2d.common.utils import extract_images
from v2d.depth.lib.stabilize_intrinsics import stabilize_intrinsics
from v2d.depth_pro2.docker.run_video_to_depth import (
    run_video_to_depth as run_depth_pro2_depth,
)
from v2d.egomatrix.docker.run_egomatrix import run_point2pose
from v2d.gaussian_wrapping.docker.run_reconstruct_scene import (
    run_reconstruct_scene as run_gaussian_wrapping_scene,
)
from v2d.genia.docker.run_reconstruct_object import run_reconstruct_object
from v2d.genia.docker.view_selection import (
    save_views_manifest,
    select_static_views,
    select_tracked_object_views,
    should_run_second_pass,
)
from v2d.geocalib.docker.run_video_to_calibration import (
    run_video_to_calibration as run_geocalib_video_to_calibration,
)
from v2d.sam3.docker.run_video_to_masks import (
    run_video_to_masks as run_sam3_video_to_masks,
)
from v2d.vidihand.docker.run_vidihand import run_vidihand
from v2d.vipe4d.docker.run_video_to_slam import run_video_to_slam


_TRACK_COLORS = [
    (255,  60,  60), ( 60, 160, 255), ( 60, 200,  60),
    (255, 180,  40), (200,  80, 220), ( 60, 220, 220),
    (255, 240,  60), (240, 100, 180), (180, 220, 100), (140, 110, 80),
]


def _sam3d_linear_transform(transform_path: str) -> np.ndarray:
    """Canonical to tracking input. Translation belongs to the object pose."""
    with open(transform_path) as f:
        t = json.load(f)
    qw, qx, qy, qz = t["rotation"]
    sx, sy, sz      = t["scale"]
    R = np.array([
        [1 - 2*qy*qy - 2*qz*qz,  2*qx*qy - 2*qw*qz,      2*qx*qz + 2*qw*qy],
        [2*qx*qy + 2*qw*qz,      1 - 2*qx*qx - 2*qz*qz,  2*qy*qz - 2*qw*qx],
        [2*qx*qz - 2*qw*qy,      2*qy*qz + 2*qw*qx,      1 - 2*qx*qx - 2*qy*qy],
    ], dtype=np.float64)
    return R @ np.diag([sx, sy, sz])


def _apply_sam3d_transform(mesh_path: str, transform_path: str, out_path: str) -> None:
    RS = _sam3d_linear_transform(transform_path)
    scene = trimesh.load(mesh_path)
    if isinstance(scene, trimesh.Scene):
        meshes = list(scene.geometry.values())
        for m in meshes:
            m.vertices = (RS @ m.vertices.T).T
        result = trimesh.util.concatenate(meshes)
    else:
        scene.vertices = (RS @ scene.vertices.T).T
        result = scene
    result.export(out_path)


def _track_color(object_id: int) -> tuple[int, int, int]:
    return _TRACK_COLORS[(object_id - 1) % len(_TRACK_COLORS)]


def _font(size: int = 18):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _render_prompts_overlay(
    image_path: str, tracks: list[dict], detections: list[dict], output_path: str,
) -> None:
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    font = _font(20)
    for track, det in zip(tracks, detections):
        oid   = track["object_id"]
        color = _track_color(oid)
        bb    = det["bbox"]
        x0, y0, x1, y1 = bb["x0"], bb["y0"], bb["x1"], bb["y1"]
        draw.rectangle([x0, y0, x1, y1], outline=color, width=4)
        label = f"id={oid}  {'R' if track['is_right'] else 'L'}  {track['score']:.2f}"
        tw = draw.textlength(label, font=font)
        draw.rectangle([x0, y0 - 26, x0 + tw + 8, y0], fill=color)
        draw.text((x0 + 4, y0 - 24), label, fill=(0, 0, 0), font=font)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    img.save(output_path)
    print(f"  Wrote prompts overlay   → {output_path}")


def _render_masks_overlay(
    frames_dir: str,
    masks_dir: str,
    tracks: list[dict],
    output_path: str,
    fps: float = 30.0,
    alpha: float = 0.45,
) -> None:
    frame_files = sorted(
        glob.glob(os.path.join(frames_dir, "*.png")) +
        glob.glob(os.path.join(frames_dir, "*.jpg"))
    )
    if not frame_files:
        raise FileNotFoundError(f"No frames in {frames_dir}")

    track_ids = [t["object_id"] for t in tracks]
    label_font = _font(18)

    with tempfile.TemporaryDirectory() as tmpdir:
        for f_idx, frame_path in enumerate(frame_files):
            frame = np.asarray(Image.open(frame_path).convert("RGB"), dtype=np.float32)
            for oid in track_ids:
                mask_path = os.path.join(masks_dir, str(oid), f"{f_idx:06d}.png")
                if not os.path.exists(mask_path):
                    continue
                mask = np.asarray(Image.open(mask_path), dtype=np.float32)
                if mask.ndim == 3:
                    mask = mask[..., 0]
                if mask.max() <= 1.0:
                    mask = mask * 255.0
                m = (mask > 127).astype(np.float32)[..., None]
                color = np.array(_track_color(oid), dtype=np.float32)[None, None, :]
                frame = frame * (1 - alpha * m) + color * (alpha * m)
            out_img = Image.fromarray(frame.clip(0, 255).astype(np.uint8))
            draw = ImageDraw.Draw(out_img)
            for i, t in enumerate(tracks):
                y = 8 + i * 24
                color = _track_color(t["object_id"])
                draw.rectangle([8, y, 28, y + 20], fill=color)
                tag = "OBJ" if t.get("role") == "object" else ("R" if t["is_right"] else "L")
                draw.text((34, y), f"id={t['object_id']}  {tag}",
                          fill=(255, 255, 255), font=label_font,
                          stroke_width=2, stroke_fill=(0, 0, 0))
            out_img.save(os.path.join(tmpdir, f"{f_idx:06d}.png"))

        os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error",
            "-r", str(fps),
            "-i", os.path.join(tmpdir, "%06d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
            output_path,
        ], check=True)
    print(f"  Wrote masks overlay     → {output_path}")


def _has_files(directory: str) -> bool:
    return os.path.isdir(directory) and bool(os.listdir(directory))


def _step(label: str, done: bool) -> bool:
    if os.environ.get("V2D_FORCE_STEPS", "").strip().lower() in {"1", "true", "yes"}:
        print(f"  [run ] {label} (forced)")
        return False
    if done:
        print(f"  [skip] {label}")
        return True
    print(f"  [run ] {label}")
    return False


def _sam2_prompt_artifacts_match(
    sam2_prompts_path: str,
    hand_tracks_path: str,
    expected_object_prompt: str | None = None,
    expected_reference_frame: int | None = None,
    object_track_path: str | None = None,
) -> bool:
    if not (os.path.exists(sam2_prompts_path) and os.path.exists(hand_tracks_path)):
        return False
    try:
        with open(hand_tracks_path) as f:
            track_meta = json.load(f)
        with open(sam2_prompts_path) as f:
            prompts_meta = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False

    if track_meta.get("sam2_hand_prompt_source") != "vidihand_points":
        return False

    if expected_reference_frame is not None:
        if "reference_frame" not in track_meta:
            return False
        try:
            if int(track_meta["reference_frame"]) != int(expected_reference_frame):
                return False
        except (TypeError, ValueError):
            return False

    hand_ids = {
        int(t["object_id"])
        for t in track_meta.get("tracks", [])
        if t.get("role", "hand") == "hand"
    }
    prompts_by_id = {
        int(p["object_id"]): p
        for p in prompts_meta.get("prompts", [])
        if "object_id" in p
    }
    if not hand_ids:
        return False

    non_hand_ids = set(prompts_by_id) - hand_ids
    if expected_object_prompt is not None:
        if not non_hand_ids:
            return False
        recorded_prompt = track_meta.get("object_prompt")
        if recorded_prompt is not None and recorded_prompt != expected_object_prompt:
            return False
        obj_meta = None
        if object_track_path is not None:
            if not os.path.exists(object_track_path):
                return False
            try:
                with open(object_track_path) as f:
                    obj_meta = json.load(f)
            except (OSError, json.JSONDecodeError):
                return False
            if obj_meta.get("prompt") != expected_object_prompt:
                return False
            if expected_reference_frame is not None:
                try:
                    if int(obj_meta.get("reference_frame", -1)) != int(expected_reference_frame):
                        return False
                except (TypeError, ValueError):
                    return False
        obj_prompt_entries = [prompts_by_id[oid] for oid in sorted(non_hand_ids)]
        if expected_reference_frame is not None:
            for entry in obj_prompt_entries:
                if int(entry.get("frame_index", -1)) != int(expected_reference_frame):
                    return False
        text_entries = [e.get("text") for e in obj_prompt_entries if e.get("text") is not None]
        if text_entries and any(t != expected_object_prompt for t in text_entries):
            return False
        if recorded_prompt is None and obj_meta is None and not text_entries:
            return False
    else:
        if non_hand_ids or track_meta.get("object_prompt") is not None:
            return False

    for oid in hand_ids:
        prompt = prompts_by_id.get(oid, {})
        if not prompt.get("points") and not prompt.get("box"):
            return False
    return True


def _probe_video_fps(video_path: str, default: float = 30.0) -> float:
    try:
        import cv2
        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            cap.release()
            if fps > 0.0 and math.isfinite(fps):
                return fps
    except Exception:
        pass
    return float(default)


def _resolve_vidihand_mano_assets_root(
    vidihand_weights: str,
    mano_dir: str | None = None,
) -> str:
    """Return a MANO assets root directory (containing MANO_RIGHT.pkl or models/MANO_RIGHT.pkl)."""
    if mano_dir:
        return os.path.abspath(mano_dir)
    vw = os.path.abspath(vidihand_weights)
    candidates = [
        vw,
        os.path.join(os.path.dirname(vw), "hand"),
    ]
    for root in candidates:
        if os.path.isfile(os.path.join(root, "models", "MANO_RIGHT.pkl")):
            return root
    src = os.path.join(vw, "mano", "MANO_RIGHT.pkl")
    if os.path.isfile(src):
        dst = os.path.join(vw, "models", "MANO_RIGHT.pkl")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst):
            try:
                os.symlink(os.path.relpath(src, os.path.dirname(dst)), dst)
            except OSError:
                shutil.copy2(src, dst)
        return vw
    return vw


def _vidihand_outputs_current(
    vidihand_dir: str,
    left_id: int,
    right_id: int,
    mode: str,
    decode: str,
    resize: int,
) -> bool:
    meta_path = os.path.join(vidihand_dir, "_metadata.json")
    try:
        with open(meta_path) as f:
            meta = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False
    if meta.get("source") != "vidihand2":
        return False
    if int(meta.get("left_id", -1)) != int(left_id):
        return False
    if int(meta.get("right_id", -1)) != int(right_id):
        return False
    if meta.get("mode") != mode or meta.get("decode") != decode:
        return False
    if int(meta.get("resize") or 0) != int(resize):
        return False
    return any(
        _has_files(os.path.join(vidihand_dir, str(tid)))
        for tid in (int(left_id), int(right_id))
    )


def _build_vidihand_hand_prompts(
    vidihand_dir: str,
    vidihand_native_dir: str,
    reference_frame: int,
    left_id: int,
    right_id: int,
    img_w: int,
    img_h: int,
) -> tuple[list[Sam2Prompt], list[dict], list[dict]]:
    """Build SAM 3.1 hand prompts, hand_tracks metadata, and synthetic detections from ViDiHand2."""
    pred_path = os.path.join(vidihand_native_dir, "prediction.npz")
    joints3d = valid_arr = K_arr = None
    if os.path.isfile(pred_path):
        pred = np.load(pred_path)
        joints3d = np.asarray(pred["joints3d"], dtype=np.float64)  # [T, 2, 21, 3]
        valid_arr = np.asarray(pred["valid"], dtype=bool)          # [T, 2]
        K_arr = np.asarray(pred["K"], dtype=np.float64)            # [T, 3, 3]

    # Well-spaced interior MANO hand joints (wrist + palm MCPs + proximal knuckles).
    _POS_JOINT_INDICES = (0, 1, 5, 9, 13, 17, 6, 10)
    _NEG_JOINT_INDICES = (0, 9)

    margin_x = 0.02 * img_w
    margin_y = 0.02 * img_h

    def _project_points(
        pts3d: np.ndarray,
        K: np.ndarray,
        *,
        use_margin: bool = False,
    ) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        lo_x = margin_x if use_margin else 0.0
        hi_x = (img_w - margin_x) if use_margin else float(img_w)
        lo_y = margin_y if use_margin else 0.0
        hi_y = (img_h - margin_y) if use_margin else float(img_h)
        for p in pts3d:
            if not np.isfinite(p).all() or p[2] <= 1e-6:
                continue
            u = float(K[0, 0] * p[0] / p[2] + K[0, 2])
            v = float(K[1, 1] * p[1] / p[2] + K[1, 2])
            if lo_x <= u < hi_x and lo_y <= v < hi_y:
                out.append((u, v))
        return out

    hand_prompts: list[Sam2Prompt] = []
    hand_meta: list[dict] = []
    detections: list[dict] = []

    for side, (is_right, tid) in enumerate(((False, int(left_id)), (True, int(right_id)))):
        track_dir = os.path.join(vidihand_dir, str(tid))
        json_files = sorted(glob.glob(os.path.join(track_dir, "*.json")))
        if not json_files:
            continue
        frame_map = {int(os.path.splitext(os.path.basename(p))[0]): p for p in json_files}

        # Choose a seed frame where the hand is clearly visible inside the image
        # (avoiding edge-grazing frames where only a few pixels enter the border).
        if joints3d is not None and valid_arr is not None and K_arr is not None:
            vis_counts: dict[int, int] = {}
            for fidx in frame_map:
                if fidx < joints3d.shape[0] and valid_arr[fidx, side]:
                    pts_in = _project_points(
                        joints3d[fidx, side, list(_POS_JOINT_INDICES)],
                        K_arr[fidx],
                        use_margin=True,
                    )
                    vis_counts[fidx] = len(pts_in)
                else:
                    vis_counts[fidx] = 0
            min_good = min(6, len(_POS_JOINT_INDICES))
            good_frames = [f for f, c in vis_counts.items() if c >= min_good]
            if good_frames:
                seed_frame = min(good_frames, key=lambda f: abs(f - reference_frame))
            else:
                max_vis = max(vis_counts.values())
                best_frames = [f for f, c in vis_counts.items() if c == max_vis]
                seed_frame = min(best_frames, key=lambda f: abs(f - reference_frame))
        elif reference_frame in frame_map:
            seed_frame = int(reference_frame)
        else:
            seed_frame = min(frame_map.keys(), key=lambda f: abs(f - reference_frame))

        with open(frame_map[seed_frame]) as f:
            rec = json.load(f)

        pos_pts: list[tuple[float, float]] = []
        neg_pts: list[tuple[float, float]] = []
        if joints3d is not None and valid_arr is not None and K_arr is not None:
            if seed_frame < joints3d.shape[0] and valid_arr[seed_frame, side]:
                pos_pts = _project_points(
                    joints3d[seed_frame, side, list(_POS_JOINT_INDICES)],
                    K_arr[seed_frame],
                )
                other = 1 - side
                if valid_arr[seed_frame, other]:
                    neg_pts = _project_points(
                        joints3d[seed_frame, other, list(_NEG_JOINT_INDICES)],
                        K_arr[seed_frame],
                    )

        if pos_pts:
            pts = [Point(x=u, y=v) for u, v in pos_pts] + [Point(x=u, y=v) for u, v in neg_pts]
            labels = [1] * len(pos_pts) + [0] * len(neg_pts)
            hand_prompts.append(
                Sam2Prompt(
                    frame_index=seed_frame,
                    object_id=tid,
                    points=pts,
                    point_labels=labels,
                )
            )
        else:
            hand_prompts.append(
                Sam2Prompt(
                    frame_index=seed_frame,
                    object_id=tid,
                    box=BoundingBox.from_dict(rec["bbox"]),
                )
            )

        hand_meta.append({
            "object_id": tid,
            "role": "hand",
            "is_right": bool(is_right),
            "score": 1.0,
            "seed_frame": int(seed_frame),
        })
        detections.append({
            "bbox": rec["bbox"],
            "is_right": bool(is_right),
            "score": 1.0,
            "frame_idx": int(seed_frame),
        })

    if not hand_prompts:
        raise RuntimeError(f"ViDiHand2 produced no valid hand tracks in {vidihand_dir}")
    return hand_prompts, hand_meta, detections


def _remove_generated_path(path: str) -> None:
    if os.path.isdir(path):
        shutil.rmtree(path)
    elif os.path.exists(path):
        os.remove(path)


def _path_older_than(path: str, reference_path: str) -> bool:
    if not os.path.exists(path) or not os.path.exists(reference_path):
        return False
    return os.path.getmtime(path) < os.path.getmtime(reference_path)


def _result_hand_dirs(
    hand_root: str | None,
    hand_tracks_path: str,
) -> tuple[str | None, str | None]:
    if not hand_root or not os.path.isdir(hand_root):
        return None, None
    try:
        with open(hand_tracks_path) as f:
            tracks = json.load(f).get("tracks", [])
    except (OSError, json.JSONDecodeError):
        return None, None

    left_ids = [
        int(t["object_id"])
        for t in tracks
        if t.get("role", "hand") == "hand" and not bool(t.get("is_right"))
    ]
    right_ids = [
        int(t["object_id"])
        for t in tracks
        if t.get("role", "hand") == "hand" and bool(t.get("is_right"))
    ]

    def _first_existing(track_ids: list[int]) -> str | None:
        for track_id in track_ids:
            candidate = os.path.join(hand_root, str(track_id))
            if _has_files(candidate):
                return candidate
        return None

    return _first_existing(left_ids), _first_existing(right_ids)


def run_ego_wilor(
    video_path: str,
    output_dir: str,
    sam3_weights: str = "data/weights/sam3",
    reference_frame: int = 0,
    undistort: bool = False,
    anycalib_weights: str = "data/weights/anycalib",
    run_geocalib: bool = False,
    geocalib_weights_path: str = "data/weights/geocalib",
    geocalib_weights: str = "pinhole",
    geocalib_camera_model: str = "pinhole",
    geocalib_num_samples: int = 8,
    use_geocalib_intrinsics: bool = False,
    gravity_align: bool = False,
    gravity_align_target: str = "z_up",
    depth_pro2_weights: str = "data/weights/depth_pro2",
    depth_pro2_window: int = 16,
    depth_pro2_overlap: int = 4,
    depth_pro2_mode: str = "buffered",
    depth_pro2_precision: str = "auto",
    object_prompt: str | None = None,
    object_mesh_path: str | None = None,
    skip_object_scale_estimation: bool = False,
    genia_weights: str = "data/weights/genia",
    genia_max_views: int = 6,
    genia_two_pass: bool = True,
    genia_min_view_angle_deg: float = 15.0,
    genia_static_min_angle_deg: float = 8.0,
    genia_depth_backend: str = "auto",
    genia_low_vram: bool | None = None,
    genia_icp: bool = False,
    point2pose_weights: str = "data/weights/point2pose",
    run_slam: bool = False,
    vipe4d_weights: str = "data/weights/vipe4d",
    vidihand_weights: str = "data/weights/vidihand",
    vidihand_mano_dir: str | None = None,
    vidihand_mode: str = "autoregressive",
    vidihand_decode: str = "clip",
    vidihand_resize: int = 480,
    run_static_scene: bool = False,
    gw_rasterizer: str = "ours",
    gw_iterations: int = 30000,
    gw_resolution: int = -1,
    gw_max_gaussians: int = 6000000,
    gw_isosurface_value: float = 0.0,
    gw_postprocess: bool = True,
    gw_refine_texture: bool = True,
    gw_texture_iterations: int = 1000,
    gw_use_pam: bool = False,
    gw_pam_max_points: int = 1000000,
    gw_pam_bounding_box_scaling: float = 1.0,
    gw_pam_bounding_box_file: str | None = None,
    gw_frame_stride: int = 1,
    gw_max_frames: int = 200,
    gw_depth_stride: int = 5,
    gw_voxel_size: float = 0.01,
    gw_max_init_points: int = 200000,
    gw_mask_dilation_px: int = 15,
    gw_use_static_masks: bool = True,
    gw_exposure_compensation: bool = True,
    gw_target_collision_faces: int = 50000,
    gw_data_device: str = "cpu",
    gw_difix_enhance: bool = False,
    dev: bool = False,
    egomatrix: bool = True,
    haco_npz: str | None = None,
    haco_root: str | None = None,
    egomatrix_coarse_steps: int = 45,
    egomatrix_local_steps: int = 1000,
) -> None:
    video_path = os.path.abspath(video_path)
    output_dir = os.path.abspath(output_dir)
    if object_mesh_path is not None:
        object_mesh_path = os.path.abspath(object_mesh_path)
        if object_prompt is None:
            raise ValueError("--object_mesh_path requires --object_prompt for object masks.")
        if not os.path.isfile(object_mesh_path):
            raise FileNotFoundError(f"Object mesh OBJ not found: {object_mesh_path}")
    if geocalib_camera_model != "pinhole" and geocalib_weights != "distorted":
        print("  WARNING: GeoCalib distortion camera models are intended to use "
              "--geocalib_weights distorted.")
    run_geocalib_eff = run_geocalib or use_geocalib_intrinsics or gravity_align
    os.makedirs(output_dir, exist_ok=True)
    using_provided_object_mesh = object_mesh_path is not None
    if (haco_npz and haco_root) or ((haco_npz or haco_root) and not egomatrix):
        raise ValueError("Choose one HACO source and enable EgoMatrix")
    if egomatrix and not object_prompt:
        raise ValueError("EgoMatrix requires an object prompt")

    frames_dir         = f"{output_dir}/frames"
    depth_dir          = f"{output_dir}/depth"
    intrinsics_dir     = f"{output_dir}/intrinsics"
    intrinsics_stable  = f"{output_dir}/intrinsics_stable.json"
    anycalib_dir       = f"{output_dir}/anycalib"
    anycalib_intr      = f"{anycalib_dir}/intrinsics.json"
    anycalib_dist      = f"{anycalib_dir}/distortion.json"
    undistorted_video  = f"{anycalib_dir}/undistorted.mp4"
    undistorted_intr   = f"{anycalib_dir}/undistorted_intrinsics.json"
    geocalib_dir       = f"{output_dir}/geocalib"
    geocalib_intr      = f"{geocalib_dir}/intrinsics.json"
    geocalib_dist      = f"{geocalib_dir}/distortion.json"
    geocalib_gravity   = f"{geocalib_dir}/gravity.json"
    geocalib_calib     = f"{geocalib_dir}/calibration.json"
    hand_detections    = f"{output_dir}/hand_detections.json"
    sam2_prompts       = f"{output_dir}/sam2_prompts.json"
    hand_tracks        = f"{output_dir}/hand_tracks.json"
    object_track       = f"{output_dir}/object_track.json"
    masks_dir          = f"{output_dir}/masks"
    prompts_overlay    = f"{output_dir}/prompts_overlay.png"
    masks_overlay      = f"{output_dir}/masks_overlay.mp4"
    vidihand_dir       = f"{output_dir}/vidihand"
    vidihand_native_dir = f"{output_dir}/vidihand_native"
    ref_rgb            = f"{frames_dir}/{reference_frame:06d}.png"
    vidihand_mano_assets_root = _resolve_vidihand_mano_assets_root(
        vidihand_weights, vidihand_mano_dir
    )

    print(f"\n{'='*60}")
    print(f"  video           : {os.path.basename(video_path)}")
    print(f"  output          : {output_dir}")
    print(f"  reference_frame : {reference_frame}")
    print(f"  undistort       : {undistort}")
    print(f"  run_geocalib    : {run_geocalib_eff}")
    print(f"  gravity_align   : {gravity_align} ({gravity_align_target})")
    print(f"  object_prompt   : {object_prompt}")
    if object_mesh_path is not None:
        print(f"  object_mesh     : {object_mesh_path}")
    print(f"  run_slam        : {run_slam}")
    print(f"  run_static_scene: {run_static_scene} ({gw_rasterizer}, {gw_iterations} iters)")
    print(f"  egomatrix       : {egomatrix}")
    print(f"{'='*60}\n")

    # 0. AnyCalib undistortion (optional) ------------------------------------
    if undistort:
        os.makedirs(anycalib_dir, exist_ok=True)
        if not _step("AnyCalib undistortion", os.path.exists(undistorted_video)):
            run_anycalib_video_to_calibration(
                video_path                  = video_path,
                intrinsics_path             = anycalib_intr,
                distortion_path             = anycalib_dist,
                weights_path                = anycalib_weights,
                undistorted_video_path      = undistorted_video,
                undistorted_intrinsics_path = undistorted_intr,
                dev                         = dev,
            )
        video_path = undistorted_video
        print(f"  → using undistorted video: {video_path}")

    # 0b. GeoCalib intrinsics + gravity (optional) ---------------------------
    if run_geocalib_eff:
        os.makedirs(geocalib_dir, exist_ok=True)
        geocalib_done = (
            os.path.exists(geocalib_intr)
            and os.path.exists(geocalib_dist)
            and os.path.exists(geocalib_gravity)
            and os.path.exists(geocalib_calib)
        )
        if not _step("GeoCalib intrinsics + gravity", geocalib_done):
            run_geocalib_video_to_calibration(
                video_path       = video_path,
                intrinsics_path  = geocalib_intr,
                distortion_path  = geocalib_dist,
                gravity_path     = geocalib_gravity,
                calibration_path = geocalib_calib,
                weights_path     = geocalib_weights_path,
                weights          = geocalib_weights,
                camera_model     = geocalib_camera_model,
                num_samples      = geocalib_num_samples,
                dev              = dev,
            )

    # 1. Extract frames ------------------------------------------------------
    if not _step("Extract frames", _has_files(frames_dir)):
        extract_images(video_path, frames_dir)

    # 2. Depth Pro 2-L depth + intrinsics ------------------------------------
    depth_input_intrinsics = (
        geocalib_intr
        if use_geocalib_intrinsics
        else (undistorted_intr if undistort else None)
    )
    if not _step("Depth Pro 2-L depth + intrinsics", _has_files(depth_dir)):
        run_depth_pro2_depth(
            video_path            = video_path,
            depth_folder          = depth_dir,
            intrinsics_folder     = intrinsics_dir,
            weights_path          = depth_pro2_weights,
            model_preset          = "depthpro2-l",
            window                = depth_pro2_window,
            overlap               = depth_pro2_overlap,
            mode                  = depth_pro2_mode,
            precision             = depth_pro2_precision,
            input_intrinsics_path = depth_input_intrinsics,
            dev                   = dev,
        )
    if not _step("Stabilise intrinsics", os.path.exists(intrinsics_stable)):
        stabilize_intrinsics(intrinsics_dir, intrinsics_stable)

    # 3. ViDiHand2 whole-video hand tracking ---------------------------------
    vidihand_ran = False
    vidihand_left_id = 2 if object_prompt is not None else 1
    vidihand_right_id = vidihand_left_id + 1
    detections: list[dict] = []
    vidihand_done = _vidihand_outputs_current(
        vidihand_dir,
        vidihand_left_id,
        vidihand_right_id,
        vidihand_mode,
        vidihand_decode,
        vidihand_resize,
    )
    if not _step("ViDiHand2 whole-video hand tracking", vidihand_done):
        video_fps = _probe_video_fps(video_path)
        run_vidihand(
            frames_dir=frames_dir,
            intrinsics_path=intrinsics_stable,
            hand_tracks_dir=vidihand_dir,
            weights=vidihand_weights,
            native_dir=vidihand_native_dir,
            mano_dir=vidihand_mano_dir,
            intrinsics_dir=intrinsics_dir,
            fps=video_fps,
            left_id=vidihand_left_id,
            right_id=vidihand_right_id,
            mode=vidihand_mode,
            decode=vidihand_decode,
            resize=vidihand_resize,
            dev=dev,
        )
        vidihand_ran = True

    # 4. Build SAM 3.1 prompts -----------------------------------------------
    object_track_id: int | None = 1 if object_prompt is not None else None
    rebuilt_prompts = False
    if vidihand_ran or not _sam2_prompt_artifacts_match(
        sam2_prompts,
        hand_tracks,
        object_prompt,
        reference_frame,
        object_track,
    ):
        prompts: list[Sam2Prompt] = []
        if object_track_id is not None:
            prompts.append(Sam2Prompt(
                frame_index=reference_frame,
                object_id=object_track_id,
                text=object_prompt,
            ))

        ref_w, ref_h = Image.open(ref_rgb).size
        hand_prompts, hand_meta, detections = _build_vidihand_hand_prompts(
            vidihand_dir=vidihand_dir,
            vidihand_native_dir=vidihand_native_dir,
            reference_frame=reference_frame,
            left_id=vidihand_left_id,
            right_id=vidihand_right_id,
            img_w=ref_w,
            img_h=ref_h,
        )
        prompts.extend(hand_prompts)
        with open(hand_detections, "w") as f:
            json.dump(detections, f, indent=2)

        Sam2Prompts(prompts=prompts).save(sam2_prompts)
        with open(hand_tracks, "w") as f:
            json.dump({
                "reference_frame": reference_frame,
                "segmentation_backend": "sam3",
                "sam2_hand_prompt_source": "vidihand_points",
                "object_prompt": object_prompt,
                "tracks": hand_meta,
            }, f, indent=2)
        rebuilt_prompts = True
        print(f"  Wrote {len(prompts)} prompt(s) → {sam2_prompts}")
        print(f"  Wrote hand track metadata → {hand_tracks}")
        if object_track_id is not None:
            with open(object_track, "w") as f:
                json.dump({
                    "reference_frame": reference_frame,
                    "object_id": object_track_id,
                    "prompt": object_prompt,
                    "source": "sam3_text",
                    "label": object_prompt,
                    "confidence": 1.0,
                }, f, indent=2)
            print(f"  Wrote object track metadata → {object_track}")
    elif os.path.exists(hand_detections):
        with open(hand_detections) as f:
            detections = json.load(f)

    # 5. SAM 3.1 propagation -------------------------------------------------
    sam_done = (not rebuilt_prompts) and any(
        _has_files(os.path.join(masks_dir, d))
        for d in (os.listdir(masks_dir) if os.path.isdir(masks_dir) else [])
    )
    if not _step("SAM 3.1 mask propagation", sam_done):
        if rebuilt_prompts and os.path.isdir(masks_dir):
            shutil.rmtree(masks_dir)
        run_sam3_video_to_masks(
            video_path  = video_path,
            prompts_path= sam2_prompts,
            masks_dir   = masks_dir,
            weights_dir = sam3_weights,
            dev         = dev,
        )

    # 6. Verification renders ------------------------------------------------
    with open(hand_tracks) as f:
        track_meta = json.load(f)["tracks"]

    if not _step("Render prompts overlay", os.path.exists(prompts_overlay)):
        _render_prompts_overlay(ref_rgb, track_meta, detections, prompts_overlay)

    if not _step("Render masks overlay video", os.path.exists(masks_overlay)):
        overlay_tracks = list(track_meta)
        if object_track_id is not None:
            overlay_tracks = [
                {"object_id": object_track_id, "role": "object", "is_right": False}
            ] + overlay_tracks
        _render_masks_overlay(
            frames_dir=frames_dir,
            masks_dir=masks_dir,
            tracks=overlay_tracks,
            output_path=masks_overlay,
        )

    # 7a. EgoMatrix scale registration ---------------------------------------
    # Use raw MANO before fitting any object, camera or background scale.
    work = f"{output_dir}/egomatrix" if egomatrix else output_dir
    scale = 1.0
    if egomatrix:
        from v2d.egomatrix.docker.run_egomatrix import run_egomatrix

        run_egomatrix("anchor", output_dir, work, vidihand_mano_assets_root, dev=dev)
        depth_dir = f"{work}/depth"
        with open(f"{work}/anchor.json") as f:
            scale = json.load(f)["depth_scale"]

    # Content-addressed cache key for metric reconstruction stages.
    metric_dir = output_dir
    if object_prompt is not None:
        def stamp(path):
            return [os.path.abspath(path), os.stat(path).st_mtime_ns] if path and os.path.isfile(path) else path

        checkpoint = os.path.join(point2pose_weights, "causal_bootstapir_checkpoint.pt")
        inputs = [
            "point2pose-v1", scale, stamp(object_mesh_path), skip_object_scale_estimation,
            stamp(checkpoint), stamp(intrinsics_stable), stamp(hand_tracks), stamp(object_track),
            object_prompt, reference_frame, run_slam, genia_two_pass, genia_max_views,
            stamp(f"{vidihand_dir}/_metadata.json") if egomatrix else None,
            genia_min_view_angle_deg, genia_static_min_angle_deg, genia_depth_backend, genia_icp,
        ]
        for pattern in ("frames/*.png", "depth/*.png", "masks/*/*.png", "vidihand/*/*.json"):
            inputs.extend(stamp(path) for path in sorted(glob.glob(f"{output_dir}/{pattern}")))
        key = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()[:16]
        metric_dir = f"{work}/point2pose-{key}"
        os.makedirs(metric_dir, exist_ok=True)

    mesh_dir           = f"{metric_dir}/mesh"
    mesh_pass1_dir     = f"{mesh_dir}/pass1"
    mesh_pass2_dir     = f"{mesh_dir}/pass2"
    mesh_path          = f"{mesh_pass2_dir}/textured_mesh.obj"
    mesh_transform     = f"{mesh_pass2_dir}/mesh_transform.json"
    mesh_intrinsics    = f"{mesh_pass2_dir}/mesh_intrinsics.json"
    mesh_gaussians     = f"{mesh_pass2_dir}/object_gaussians.ply"
    mesh_pass1_path    = f"{mesh_pass1_dir}/textured_mesh.obj"
    mesh_pass1_transform = f"{mesh_pass1_dir}/mesh_transform.json"
    mesh_pass1_intrinsics = f"{mesh_pass1_dir}/mesh_intrinsics.json"
    mesh_pass1_gaussians = f"{mesh_pass1_dir}/object_gaussians.ply"
    genia_pass1_manifest = f"{mesh_dir}/genia_pass1_views.json"
    genia_pass2_manifest = f"{mesh_dir}/genia_pass2_views.json"
    genia_pass2_status = f"{mesh_dir}/genia_pass2_status.json"
    mesh_pass1_pretransformed = f"{metric_dir}/mesh_pass1_pretransformed.obj"
    mesh_pretransformed = f"{metric_dir}/mesh_pretransformed.obj"
    object_mesh_for_pipeline: str | None = None
    active_object_gaussians_path: str | None = None
    active_object_glb_path: str | None = None
    visual_to_mesh: np.ndarray | None = None
    poses_dir: str | None = None
    tracking_report: dict | None = None
    slam_poses_dir     = f"{metric_dir}/slam_poses"
    slam_trajectory    = f"{metric_dir}/slam_trajectory.txt"

    # 7b. ViPE4D SLAM trajectory ---------------------------------------------
    if run_slam:
        if not _step("ViPE4D SLAM trajectory", _has_files(slam_poses_dir)):
            run_video_to_slam(
                video_path            = video_path,
                poses_folder          = slam_poses_dir,
                weights_path          = vipe4d_weights,
                input_intrinsics_path = intrinsics_stable,
                align_to_depth_folder = depth_dir,
                trajectory_path       = slam_trajectory,
                dev                   = dev,
            )

    # 8. Object branch: GenIA multi-view mesh + Point2Pose -------------------
    tracked: str | None = None
    if object_prompt is not None:
        obj_masks_subdir = f"{masks_dir}/{object_track_id}"
        hand_masks_subdirs = [
            f"{masks_dir}/{t['object_id']}"
            for t in track_meta
            if t.get("role") == "hand" and os.path.isdir(f"{masks_dir}/{t['object_id']}")
        ]
        eff_genia_weights = genia_weights
        if not os.path.exists(eff_genia_weights) and os.path.exists("data/weights/sam3d"):
            eff_genia_weights = "data/weights/sam3d"

        def track_mesh(source, stage, trust_scale=False):
            folder = f"{metric_dir}/{stage}"
            report = f"{folder}/tracking.json"
            ready = (
                os.path.isfile(report)
                and os.path.getmtime(report) >= os.path.getmtime(source)
                and os.path.isfile(f"{folder}/mesh.obj")
                and _has_files(f"{folder}/poses")
                and _has_files(f"{folder}/measured")
            )
            if ready:
                with open(report) as f:
                    cached = json.load(f)
                expected = cached.get("mode", [])
                ready = (
                    cached.get("backend") == "point2pose"
                    and len(expected) == len(glob.glob(f"{frames_dir}/*.png"))
                    and all(
                        os.path.isfile(f"{folder}/poses/{i:06d}.json") == (mode != "missing")
                        and os.path.isfile(f"{folder}/measured/{i:06d}.json")
                        == (mode in ("visual", "reacquired"))
                        for i, mode in enumerate(expected)
                    )
                )
            if not _step(f"Point2Pose ({stage})", ready):
                run_point2pose(
                    root=output_dir, mesh_path=source, depth_dir=depth_dir,
                    output_dir=folder, weights_dir=point2pose_weights,
                    slam_dir=slam_poses_dir if run_slam else None,
                    mano_assets_root=vidihand_mano_assets_root if egomatrix else None,
                    trust_scale=trust_scale, dev=dev,
                )
            return folder

        if object_mesh_path is not None:
            print("  [skip] GenIA mesh generation (using provided OBJ)")
            tracked = track_mesh(object_mesh_path, "provided", skip_object_scale_estimation)
        else:
            os.makedirs(mesh_pass1_dir, exist_ok=True)
            if not _step("GenIA Pass 1 view selection", os.path.exists(genia_pass1_manifest)):
                pass1_manifest_data = select_static_views(
                    frames_dir       = frames_dir,
                    object_masks_dir = obj_masks_subdir,
                    depth_dir        = depth_dir,
                    intrinsics_path  = intrinsics_stable,
                    reference_frame  = reference_frame,
                    slam_poses_dir   = slam_poses_dir if (run_slam and _has_files(slam_poses_dir)) else None,
                    hand_masks_dirs  = hand_masks_subdirs,
                    max_views        = genia_max_views,
                    min_angle_deg    = genia_static_min_angle_deg,
                )
                save_views_manifest(pass1_manifest_data, genia_pass1_manifest)
                print(
                    f"  GenIA Pass 1 views: {len(pass1_manifest_data['views'])} "
                    f"({pass1_manifest_data['mode']}, "
                    f"frames={pass1_manifest_data['metadata'].get('selected_frames', [reference_frame])})"
                )
            else:
                with open(genia_pass1_manifest) as f:
                    pass1_manifest_data = json.load(f)

            if not _step("GenIA Pass 1 reconstruction", os.path.exists(mesh_pass1_path)):
                run_reconstruct_object(
                    views_manifest_path = genia_pass1_manifest,
                    mesh_path           = mesh_pass1_path,
                    transform_path      = mesh_pass1_transform,
                    intrinsics_path     = mesh_pass1_intrinsics,
                    gaussian_ply_path   = mesh_pass1_gaussians,
                    weights_dir         = eff_genia_weights,
                    depth_backend       = genia_depth_backend,
                    low_vram            = genia_low_vram,
                    icp                 = genia_icp,
                    dev                 = dev,
                )

            if not _step("Apply GenIA Pass 1 transform", os.path.exists(mesh_pass1_pretransformed)):
                _apply_sam3d_transform(mesh_pass1_path, mesh_pass1_transform, mesh_pass1_pretransformed)

            tracked = track_mesh(mesh_pass1_pretransformed, "pass1")
            pass1_measured = f"{tracked}/measured"

            run_pass2 = False
            if (genia_two_pass and genia_max_views > 1
                    and os.path.isfile(f"{pass1_measured}/{reference_frame:06d}.json")):
                if not _step("GenIA Pass 2 view selection", os.path.exists(genia_pass2_status)):
                    pass2_manifest_data = select_tracked_object_views(
                        frames_dir       = frames_dir,
                        object_masks_dir = obj_masks_subdir,
                        depth_dir        = depth_dir,
                        object_poses_dir = pass1_measured,
                        intrinsics_path  = intrinsics_stable,
                        reference_frame  = reference_frame,
                        hand_masks_dirs  = hand_masks_subdirs,
                        max_views        = genia_max_views,
                        min_angle_deg    = genia_min_view_angle_deg,
                    )
                    save_views_manifest(pass2_manifest_data, genia_pass2_manifest)
                    run_pass2 = should_run_second_pass(
                        pass1_manifest_data,
                        pass2_manifest_data,
                        min_gain_deg=genia_min_view_angle_deg,
                    )
                    with open(genia_pass2_status, "w") as f:
                        json.dump(
                            {
                                "ran_pass2": run_pass2,
                                "pass1_views": len(pass1_manifest_data.get("views", [])),
                                "pass2_views": len(pass2_manifest_data.get("views", [])),
                                "pass1_max_angle_deg": pass1_manifest_data.get("metadata", {}).get("max_angle_from_ref_deg", 0.0),
                                "pass2_max_angle_deg": pass2_manifest_data.get("metadata", {}).get("max_angle_from_ref_deg", 0.0),
                                "selected_frames": pass2_manifest_data.get("metadata", {}).get("selected_frames", []),
                            },
                            f,
                            indent=2,
                        )
                    print(
                        f"  GenIA Pass 2 decision: {'RUN' if run_pass2 else 'SKIP'} "
                        f"(views={len(pass2_manifest_data['views'])}, "
                        f"span={pass2_manifest_data['metadata'].get('max_angle_from_ref_deg', 0.0):.1f} deg)"
                    )
                else:
                    with open(genia_pass2_status) as f:
                        run_pass2 = bool(json.load(f).get("ran_pass2", False))

            if run_pass2:
                os.makedirs(mesh_pass2_dir, exist_ok=True)
                if not _step("GenIA Pass 2 multi-view reconstruction", os.path.exists(mesh_path)):
                    run_reconstruct_object(
                        views_manifest_path = genia_pass2_manifest,
                        mesh_path           = mesh_path,
                        transform_path      = mesh_transform,
                        intrinsics_path     = mesh_intrinsics,
                        gaussian_ply_path   = mesh_gaussians,
                        weights_dir         = eff_genia_weights,
                        depth_backend       = genia_depth_backend,
                        low_vram            = genia_low_vram,
                        icp                 = genia_icp,
                        dev                 = dev,
                    )

                if not _step("Apply GenIA Pass 2 transform", os.path.exists(mesh_pretransformed)):
                    _apply_sam3d_transform(mesh_path, mesh_transform, mesh_pretransformed)

                tracked = track_mesh(mesh_pretransformed, "pass2")
                active_mesh, transform_file, splats = mesh_path, mesh_transform, mesh_gaussians
            else:
                active_mesh, transform_file, splats = mesh_pass1_path, mesh_pass1_transform, mesh_pass1_gaussians

            glb = os.path.splitext(active_mesh)[0] + ".glb"
            if not os.path.isfile(glb):
                glb = os.path.join(os.path.dirname(active_mesh), "object.glb")
            active_object_glb_path = glb if os.path.isfile(glb) else None
            active_object_gaussians_path = splats if os.path.isfile(splats) else None
            if active_object_glb_path or active_object_gaussians_path:
                visual_to_mesh = _sam3d_linear_transform(transform_file)

        object_mesh_for_pipeline = f"{tracked}/mesh.obj"
        poses_dir = f"{tracked}/poses"
        with open(f"{tracked}/tracking.json") as f:
            tracking_report = json.load(f)
        if visual_to_mesh is not None:
            visual_to_mesh *= float(tracking_report["mesh_scale"])

    # 9. Static scene reconstruction via Gaussian Wrapping -------------------
    static_scene_dir = f"{metric_dir}/static_scene"
    static_scene_mesh = f"{static_scene_dir}/scene_mesh.ply"
    static_scene_obj = f"{static_scene_dir}/scene_mesh.obj"
    static_scene_gaussians = f"{static_scene_dir}/scene_gaussians.ply"
    static_scene_collision = f"{static_scene_dir}/scene_collision_mesh.obj"
    static_scene_camera_dir = slam_poses_dir if (run_slam and _has_files(slam_poses_dir)) else None

    if run_static_scene:
        if static_scene_camera_dir is None:
            raise ValueError(
                "--run_static_scene requires per-frame camera poses; enable --run_slam (ViPE4D)."
            )
        static_scene_done = (
            os.path.exists(static_scene_mesh)
            and os.path.exists(static_scene_obj)
            and os.path.exists(static_scene_gaussians)
            and os.path.exists(static_scene_collision)
        )
        if not _step(
            f"Gaussian Wrapping static scene ({gw_rasterizer}, {gw_iterations} iters)",
            static_scene_done,
        ):
            run_gaussian_wrapping_scene(
                output_dir=static_scene_dir,
                frames_dir=frames_dir,
                intrinsics_path=intrinsics_stable,
                camera_poses_dir=static_scene_camera_dir,
                camera_pose_convention="camera_to_world",
                depth_dir=depth_dir,
                masks_dir=masks_dir if os.path.isdir(masks_dir) else None,
                dynamic_track_ids="all",
                scene_mesh_path=static_scene_mesh,
                scene_obj_path=static_scene_obj,
                scene_gaussians_path=static_scene_gaussians,
                collision_mesh_path=static_scene_collision,
                rasterizer=gw_rasterizer,
                iterations=gw_iterations,
                resolution=gw_resolution,
                max_gaussians=gw_max_gaussians,
                isosurface_value=gw_isosurface_value,
                postprocess=gw_postprocess,
                refine_texture=gw_refine_texture,
                texture_iterations=gw_texture_iterations,
                use_pam=gw_use_pam,
                pam_max_points=gw_pam_max_points,
                pam_bounding_box_scaling=gw_pam_bounding_box_scaling,
                pam_bounding_box_file=gw_pam_bounding_box_file,
                frame_stride=gw_frame_stride,
                max_frames=gw_max_frames,
                depth_stride=gw_depth_stride,
                voxel_size=gw_voxel_size,
                max_init_points=gw_max_init_points,
                mask_dilation_px=gw_mask_dilation_px,
                use_static_masks=gw_use_static_masks,
                exposure_compensation=gw_exposure_compensation,
                target_collision_faces=gw_target_collision_faces,
                data_device=gw_data_device,
                difix_enhance=gw_difix_enhance,
                dev=dev,
            )

    # 10. Package result/ bundle + EgoMatrix contact refinement --------------
    result_dir = f"{work}/initial" if egomatrix else f"{output_dir}/result"
    result_npz = f"{result_dir}/result.npz"
    result_mesh = f"{result_dir}/mesh.obj"
    if object_mesh_for_pipeline is not None:
        final_object_poses_dir = poses_dir if (poses_dir and _has_files(poses_dir)) else None
        final_hand_root = vidihand_dir if _has_files(vidihand_dir) else None
        final_left_hand_dir, final_right_hand_dir = _result_hand_dirs(
            final_hand_root,
            hand_tracks,
        )
        final_camera_dir = slam_poses_dir if (run_slam and _has_files(slam_poses_dir)) else None

        result_bundle_ready = (
            not egomatrix
            and not os.path.exists(f"{result_dir}/contacts.npz")
            and not _path_older_than(result_npz, f"{tracked}/tracking.json")
            and os.path.exists(result_npz)
            and os.path.exists(result_mesh)
            and (
                not run_static_scene
                or os.path.exists(f"{result_dir}/scene_mesh.ply")
            )
        )
        if result_bundle_ready and visual_to_mesh is not None:
            manifest_path = f"{result_dir}/manifest.json"
            mesh_info = {}
            if os.path.isfile(manifest_path):
                with open(manifest_path) as f:
                    mesh_info = json.load(f).get("mesh", {})
            result_bundle_ready = (
                "visual_to_mesh_applied" in mesh_info
                and all(
                    not src or (
                        os.path.isfile(f"{result_dir}/{dst}")
                        and not _path_older_than(result_npz, src)
                    )
                    for src, dst in (
                        (active_object_glb_path, "mesh.glb"),
                        (active_object_gaussians_path, "object_gaussians.ply"),
                    )
                )
            )
        if final_object_poses_dir is None:
            print("  [skip] Package result/ (no object poses found)")
        elif not _step("Package result/", result_bundle_ready):
            video_fps = _probe_video_fps(video_path, default=30.0)
            tracking_mode = (
                tracking_report.get("mode")
                if isinstance(tracking_report, dict)
                else None
            )
            write_result_bundle(
                result_dir=result_dir,
                frames_dir=frames_dir,
                intrinsics_path=intrinsics_stable,
                mesh_path=object_mesh_for_pipeline,
                object_poses_dir=final_object_poses_dir,
                object_scale=1.0,
                camera_to_world_dir=final_camera_dir,
                camera_pose_convention="camera_to_world",
                left_hand_dir=final_left_hand_dir,
                right_hand_dir=final_right_hand_dir,
                scene_mesh_path=static_scene_mesh if run_static_scene and os.path.exists(static_scene_mesh) else None,
                scene_obj_path=static_scene_obj if run_static_scene and os.path.exists(static_scene_obj) else None,
                scene_gaussians_path=static_scene_gaussians if run_static_scene and os.path.exists(static_scene_gaussians) else None,
                scene_collision_mesh_path=static_scene_collision if run_static_scene and os.path.exists(static_scene_collision) else None,
                object_visual_to_mesh=visual_to_mesh,
                object_gaussians_path=active_object_gaussians_path,
                object_glb_path=active_object_glb_path,
                fps=video_fps,
                tracking_mode=tracking_mode,
                source_manifest={
                    "pipeline": "ego_wilor",
                    "fps": video_fps,
                    "object_tracking": tracking_report,
                    "trust_object_scale": using_provided_object_mesh and skip_object_scale_estimation,
                    "object_prompt": object_prompt,
                    "object_track_id": object_track_id,
                    "object_gaussians_path": active_object_gaussians_path,
                    "object_glb_path": active_object_glb_path,
                    "hand_pose_source": "vidihand",
                    "sam2_hand_prompt_source": "vidihand_points",
                    "final_hand_root": final_hand_root,
                    "run_geocalib": run_geocalib_eff,
                    "geocalib_calibration_path": geocalib_calib if run_geocalib_eff else None,
                    "gravity_align": gravity_align,
                    "gravity_align_target": gravity_align_target,
                    "run_static_scene": run_static_scene,
                    "static_scene_method": "gaussian_wrapping" if run_static_scene else None,
                },
            )

        if egomatrix:
            if final_object_poses_dir is None:
                raise RuntimeError("EgoMatrix requires Point2Pose tracks")
            if haco_root:
                from v2d.egomatrix.docker.run_egomatrix import run_haco

                haco_npz = run_haco(output_dir, haco_root)
            result_dir = f"{output_dir}/result"
            run_egomatrix(
                "refine", output_dir, result_dir, vidihand_mano_assets_root,
                haco_npz=haco_npz, coarse_steps=egomatrix_coarse_steps,
                local_steps=egomatrix_local_steps, dev=dev,
            )
        elif not result_bundle_ready and final_object_poses_dir is not None:
            _remove_generated_path(f"{result_dir}/contacts.npz")

        if gravity_align and final_object_poses_dir is not None:
            if not _step(
                "Gravity-align result bundle",
                result_bundle_has_gravity_alignment(result_dir, target=gravity_align_target),
            ):
                gravity_align_result_bundle(
                    result_dir=result_dir,
                    geocalib_calibration_path=geocalib_calib,
                    target=gravity_align_target,
                )
    elif gravity_align:
        print("  [skip] Gravity-align result bundle (no object result bundle was produced)")

    print(f"\n{'='*60}")
    print("  Done.")
    if undistort:
        print(f"  anycalib        : {anycalib_dir}/")
    if run_geocalib_eff:
        print(f"  geocalib        : {geocalib_dir}/")
        print(f"  geocalib_gravity: {geocalib_gravity}")
    print(f"  vidihand        : {vidihand_dir}/")
    print(f"  hand_detections : {hand_detections}")
    print(f"  hand_tracks     : {hand_tracks}")
    print(f"  masks           : {masks_dir}/")
    print(f"  prompts_overlay : {prompts_overlay}")
    print(f"  masks_overlay   : {masks_overlay}")
    if egomatrix:
        print(f"  contacts        : {result_dir}/contacts.npz")
        print(f"  metric depth    : {depth_dir}/")
    if object_mesh_for_pipeline is not None:
        print(f"  object_mesh     : {object_mesh_for_pipeline}")
        print(f"  result_bundle   : {result_dir}/")
        if gravity_align:
            print(f"  result_gravity_target: {gravity_align_target}")
    if run_slam:
        print(f"  slam_poses      : {slam_poses_dir}/")
        print(f"  slam_trajectory : {slam_trajectory}")
    if run_static_scene:
        print(f"  static_scene                 : {static_scene_dir}/")
        print(f"  static_scene_mesh            : {static_scene_mesh}")
        print(f"  static_scene_collision_mesh  : {static_scene_collision}")
    print(f"{'='*60}\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--sam3_weights", default="data/weights/sam3")
    p.add_argument("--reference_frame", type=int, default=0)
    p.add_argument("--undistort", action="store_true")
    p.add_argument("--anycalib_weights", default="data/weights/anycalib")
    p.add_argument("--run_geocalib", action="store_true")
    p.add_argument("--geocalib_weights_path", default="data/weights/geocalib")
    p.add_argument("--geocalib_weights", default="pinhole", choices=("pinhole", "distorted"))
    p.add_argument(
        "--geocalib_camera_model",
        default="pinhole",
        choices=("pinhole", "simple_radial", "radial", "simple_divisional"),
    )
    p.add_argument("--geocalib_num_samples", type=int, default=8)
    p.add_argument("--use_geocalib_intrinsics", action="store_true")
    p.add_argument("--gravity_align", action="store_true")
    p.add_argument(
        "--gravity_align_target",
        default="z_up",
        choices=("z_up", "z_down", "y_up", "y_down", "x_up", "x_down"),
    )
    p.add_argument("--depth_pro2_weights", default="data/weights/depth_pro2")
    p.add_argument("--depth_pro2_window", type=int, default=16)
    p.add_argument("--depth_pro2_overlap", type=int, default=4)
    p.add_argument("--depth_pro2_mode", choices=("buffered", "unbuffered"), default="buffered")
    p.add_argument(
        "--depth_pro2_precision",
        choices=("auto", "bf16", "fp16", "fp32"),
        default="auto",
    )
    p.add_argument("--object_prompt", default=None)
    p.add_argument("--object_mesh_path", default=None)
    p.add_argument("--skip_object_scale_estimation", action="store_true")
    p.add_argument("--genia_weights", default="data/weights/genia")
    p.add_argument("--genia_max_views", type=int, default=6)
    p.add_argument("--no_genia_two_pass", action="store_true")
    p.add_argument("--genia_min_view_angle_deg", type=float, default=15.0)
    p.add_argument("--genia_static_min_angle_deg", type=float, default=8.0)
    p.add_argument(
        "--genia_depth_backend",
        choices=("auto", "gt", "moge", "map_anything", "loopmap"),
        default="auto",
    )
    p.add_argument("--genia_low_vram", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--genia_icp", action="store_true")
    p.add_argument("--point2pose_weights", default="data/weights/point2pose")
    p.add_argument("--run_slam", action="store_true")
    p.add_argument("--vipe4d_weights", default="data/weights/vipe4d")
    p.add_argument("--vidihand_weights", default="data/weights/vidihand")
    p.add_argument("--vidihand_mano_dir", default=None)
    p.add_argument("--vidihand_mode", default="autoregressive", choices=("autoregressive", "independent"))
    p.add_argument("--vidihand_decode", default="clip", choices=("clip", "per_window"))
    p.add_argument("--vidihand_resize", type=int, default=480)
    p.add_argument("--egomatrix", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--haco_npz")
    p.add_argument("--haco_root")
    p.add_argument("--egomatrix_coarse_steps", type=int, default=45)
    p.add_argument("--egomatrix_local_steps", type=int, default=1000)
    p.add_argument("--run_static_scene", "--run_scene_reconstruction", dest="run_static_scene", action="store_true")
    p.add_argument("--gw_rasterizer", default="ours", choices=("ours", "radegs"))
    p.add_argument("--gw_iterations", type=int, default=30000)
    p.add_argument("--gw_resolution", type=int, default=-1)
    p.add_argument("--gw_max_gaussians", type=int, default=6000000)
    p.add_argument("--gw_isosurface_value", type=float, default=0.0)
    p.add_argument("--gw_no_postprocess", action="store_true")
    p.add_argument("--gw_no_refine_texture", action="store_true")
    p.add_argument("--gw_texture_iterations", type=int, default=1000)
    p.add_argument("--gw_use_pam", action="store_true")
    p.add_argument("--gw_pam_max_points", type=int, default=1000000)
    p.add_argument("--gw_pam_bounding_box_scaling", type=float, default=1.0)
    p.add_argument("--gw_pam_bounding_box_file", default=None)
    p.add_argument("--gw_frame_stride", type=int, default=1)
    p.add_argument("--gw_max_frames", type=int, default=200)
    p.add_argument("--gw_depth_stride", type=int, default=5)
    p.add_argument("--gw_voxel_size", type=float, default=0.01)
    p.add_argument("--gw_max_init_points", type=int, default=200000)
    p.add_argument("--gw_mask_dilation_px", type=int, default=15)
    p.add_argument("--gw_no_static_masks", action="store_true")
    p.add_argument("--gw_no_exposure_compensation", action="store_true")
    p.add_argument("--gw_target_collision_faces", type=int, default=50000)
    p.add_argument("--gw_data_device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--gw_difix_enhance", action="store_true", default=False)
    p.add_argument("--dev", action="store_true")
    return p.parse_args()


def run_from_args(args: argparse.Namespace) -> None:
    run_ego_wilor(
        video_path=args.video_path,
        output_dir=args.output_dir,
        sam3_weights=args.sam3_weights,
        reference_frame=args.reference_frame,
        undistort=args.undistort,
        anycalib_weights=args.anycalib_weights,
        run_geocalib=args.run_geocalib,
        geocalib_weights_path=args.geocalib_weights_path,
        geocalib_weights=args.geocalib_weights,
        geocalib_camera_model=args.geocalib_camera_model,
        geocalib_num_samples=args.geocalib_num_samples,
        use_geocalib_intrinsics=args.use_geocalib_intrinsics,
        gravity_align=args.gravity_align,
        gravity_align_target=args.gravity_align_target,
        depth_pro2_weights=args.depth_pro2_weights,
        depth_pro2_window=args.depth_pro2_window,
        depth_pro2_overlap=args.depth_pro2_overlap,
        depth_pro2_mode=args.depth_pro2_mode,
        depth_pro2_precision=args.depth_pro2_precision,
        object_prompt=args.object_prompt,
        object_mesh_path=args.object_mesh_path,
        skip_object_scale_estimation=args.skip_object_scale_estimation,
        genia_weights=args.genia_weights,
        genia_max_views=args.genia_max_views,
        genia_two_pass=not args.no_genia_two_pass,
        genia_min_view_angle_deg=args.genia_min_view_angle_deg,
        genia_static_min_angle_deg=args.genia_static_min_angle_deg,
        genia_depth_backend=args.genia_depth_backend,
        genia_low_vram=args.genia_low_vram,
        genia_icp=args.genia_icp,
        point2pose_weights=args.point2pose_weights,
        run_slam=args.run_slam,
        vipe4d_weights=args.vipe4d_weights,
        vidihand_weights=args.vidihand_weights,
        vidihand_mano_dir=args.vidihand_mano_dir,
        vidihand_mode=args.vidihand_mode,
        vidihand_decode=args.vidihand_decode,
        vidihand_resize=args.vidihand_resize,
        egomatrix=args.egomatrix,
        haco_npz=args.haco_npz,
        haco_root=args.haco_root,
        egomatrix_coarse_steps=args.egomatrix_coarse_steps,
        egomatrix_local_steps=args.egomatrix_local_steps,
        run_static_scene=args.run_static_scene,
        gw_rasterizer=args.gw_rasterizer,
        gw_iterations=args.gw_iterations,
        gw_resolution=args.gw_resolution,
        gw_max_gaussians=args.gw_max_gaussians,
        gw_isosurface_value=args.gw_isosurface_value,
        gw_postprocess=not args.gw_no_postprocess,
        gw_refine_texture=not args.gw_no_refine_texture,
        gw_texture_iterations=args.gw_texture_iterations,
        gw_use_pam=args.gw_use_pam,
        gw_pam_max_points=args.gw_pam_max_points,
        gw_pam_bounding_box_scaling=args.gw_pam_bounding_box_scaling,
        gw_pam_bounding_box_file=args.gw_pam_bounding_box_file,
        gw_frame_stride=args.gw_frame_stride,
        gw_max_frames=args.gw_max_frames,
        gw_depth_stride=args.gw_depth_stride,
        gw_voxel_size=args.gw_voxel_size,
        gw_max_init_points=args.gw_max_init_points,
        gw_mask_dilation_px=args.gw_mask_dilation_px,
        gw_use_static_masks=not args.gw_no_static_masks,
        gw_exposure_compensation=not args.gw_no_exposure_compensation,
        gw_target_collision_faces=args.gw_target_collision_faces,
        gw_data_device=args.gw_data_device,
        gw_difix_enhance=args.gw_difix_enhance,
        dev=args.dev,
    )


if __name__ == "__main__":
    run_from_args(parse_args())
