# SPDX-License-Identifier: Apache-2.0
"""Contact refinement between ego_recon world-space FK and EMR/physics references."""

from __future__ import annotations

import json

import igl
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .egomatrix_geometry import (
    Surface,
    coarse_frame,
    detect,
    runs,
    stable_targets,
    temporal_path,
)


def hand_normals(vertices, faces):
    # Varying poses, fixed topology and vertex IDs. Trimesh processing could reorder IDs.
    return np.stack([igl.per_vertex_normals(v.astype(float), faces) for v in vertices])


def link_ids(vertices, joints, links):
    centers = np.stack([joints[:, ids].mean(1) for ids in links], axis=1)
    return np.linalg.norm(vertices[:, :, None] - centers[:, None], axis=-1).argmin(-1)


def plan_hand(surface, poses, cameras, result, links, valid, evidence):
    rot, pos = poses[:, :3, :3], poses[:, :3, 3]
    origins = np.einsum("ti,tij->tj", cameras - pos, rot)
    verts = result["vertices"].detach().cpu().numpy()
    faces = result["faces"].cpu().numpy().astype(np.int64)
    joints = result["joints"].detach().cpu().numpy()
    if not np.isfinite(verts).all() or not np.isfinite(joints).all():
        raise ValueError("Non-finite MANO geometry")
    patches = link_ids(verts, joints, links)
    points = (verts - pos[:, None]) @ rot
    normals = hand_normals(verts, faces) @ rot
    wrist = np.einsum("ti,tij->tj", joints[:, 0] - pos, rot)
    active, probs, dist = detect(surface, points, normals, valid, evidence)
    shift = np.zeros_like(wrist)
    delta = np.zeros_like(wrist)
    for a, b in runs(active):
        candidates = [
            coarse_frame(surface, origins[i], wrist[i], points[i], normals[i], patches[i], probs[i])
            for i in range(a, b)
        ]
        for t, best in enumerate(temporal_path(candidates), a):
            shift[t] = rot[t] @ best.shift
            delta[t] = rot[t] @ best.rotvec
    return {
        "valid": valid,
        "active": active,
        "probs": probs,
        "shift": shift,
        "delta": delta,
        "faces": faces,
        "patches": patches,
        "before": dist,
    }


def object_offset(surface, poses, plans, floor, valid):
    """Share each relative correction between the wrist(s) and ONE rigid body.

    Minimize 4*||object||² + sum ||hand||² under hand - object = shift.
    Keep the tracked rotation. Ground only near-support frames without a grasp.
    """
    count = sum(p["active"].astype(int) for p in plans.values())
    offset = -sum(p["shift"] for p in plans.values()) / (4 + count[:, None])
    for a, b in runs(count > 0):
        offset[a:b] = gaussian_filter1d(offset[a:b], 1, axis=0, mode="nearest")
    bottom = np.array([(surface.v @ r).min() for r in poses[:, 2, :3]]) + poses[:, 2, 3]
    height = bottom - floor
    rest = valid & (count == 0) & (abs(height) < 0.02)
    offset[rest, 2] = -height[rest]
    offset[valid, 2] = np.maximum(offset[valid, 2], -height[valid])
    offset[~valid] = 0
    return offset


def _reverse_pairs(points, faces, samples):
    """Indices and planes for object samples lying inside the closed MANO mesh."""
    indices, goals, directions = [], [], []
    for t, x in enumerate(points):
        distance, ids, q, n = igl.signed_distance(
            samples, x, faces, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL
        )
        inside = distance < -1e-5
        if inside.any():
            # Freeze the closest-point offset from the face centroid for this
            # ICP step, so gradients move the three vertices inward together.
            tri = faces[ids[inside]]
            center = x[tri].mean(1)
            indices.append(np.column_stack((np.full(len(tri), t), tri)))
            goals.append(center + samples[inside] - q[inside])
            directions.append(n[inside])
    if indices:
        return np.concatenate(indices), np.concatenate(goals), np.concatenate(directions)
    return None


def local_fit(mano, side, raw, surface, poses, plan, targets, floor, steps):
    """Optimize wrist translation, orientation and all 15 MANO rotations with fixed object."""
    base = [raw[f"{side}_{name}"] for name in ("trans", "global_orient", "finger_pose")]
    device = base[0].device

    def tensor(x):
        return torch.as_tensor(x, device=device, dtype=base[0].dtype)

    # Deterministic stratification by face area for the reverse penetration term.
    a, b, c = surface.v[surface.f].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=-1).cumsum()
    ids = np.searchsorted(area, area[-1] * ((np.arange(512) + 0.5) / 512))
    u, v = np.random.default_rng(0).random((2, len(ids), 1))
    samples = (1 - np.sqrt(u)) * a[ids] + np.sqrt(u) * ((1 - v) * b[ids] + v * c[ids])
    for start, stop in runs(plan["valid"]):
        sl = slice(start, stop)
        ref = [x[sl].detach() for x in base]
        dt, dr, df = params = [torch.zeros_like(x, requires_grad=True) for x in ref]
        optimizer = torch.optim.Adam(
            [
                {"params": [dt], "lr": 0.001},
                {"params": [dr], "lr": 0.005},
                {"params": [df], "lr": 0.0055},
            ]
        )
        rot = tensor(poses[sl, :3, :3])
        pos = tensor(poses[sl, None, :3, 3])
        ok = np.isfinite(targets[sl, :, 0])
        weights = plan["probs"][sl] * ok
        # Equalize the influence of patches with very different vertex counts.
        for w, patches in zip(weights, plan["patches"][sl], strict=True):
            w /= np.maximum(np.bincount(patches, weights=w)[patches], 1)
        w = tensor(weights)
        goal = tensor(np.nan_to_num(targets[sl]))
        for iteration in range(steps):
            vertices = mano.forward(
                side=side,
                betas=raw[f"{side}_betas"],
                transl=ref[0] + dt,
                global_orient=ref[1] + dr,
                finger_pose=ref[2] + df,
                vertices_only=True,
            )["vertices"]
            local = (vertices - pos) @ rot
            # Update correspondences without building an autograd graph through
            # the BVHs. The signed point-to-plane residual stays differentiable.
            if iteration % 4 == 0:
                x = local.detach().cpu().numpy().astype(float)
                _, closest, normals = surface.nearest(x)
                q, n = tensor(closest), tensor(normals)
                reverse = _reverse_pairs(x, plan["faces"], samples)
            loss = (w * (local - goal).square().sum(-1)).sum() / w.sum().clamp_min(1)
            if surface.closed:
                depth = ((q - local) * n).sum(-1).relu()
                loss = loss + 4 * depth.amax(1).square().mean()
            if reverse is not None:
                idx, outside, normal = reverse
                center = local[idx[:, 0, None], idx[:, 1:]].mean(1)
                loss = (
                    loss
                    + ((center - tensor(outside)) * tensor(normal)).sum(-1).relu().square().mean()
                )
            loss = loss + 4 * (floor - vertices[..., 2]).relu().amax(1).square().mean()
            for residual, length in zip(params, (1, 0.07, 0.03), strict=True):
                metric = residual * length
                loss = loss + 0.15 * metric.square().mean()
                # Acceleration alone lets a collision correction extrapolate
                # linearly into a clean release and pull the wrist back.
                if stop - start >= 2:
                    loss = loss + 0.5 * torch.diff(metric, dim=0).square().mean()
                if stop - start >= 3:
                    loss = loss + torch.diff(metric, n=2, dim=0).square().mean()
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite {side} MANO refinement")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                for param, limit in zip(params, (0.06, 0.35, 0.45), strict=True):
                    xyz = param.view(-1, 3)
                    xyz.mul_(limit / xyz.norm(dim=1, keepdim=True).clamp_min(limit))
        for value, residual in zip(base, params, strict=True):
            if not torch.isfinite(residual).all():
                raise ValueError(f"Non-finite {side} MANO correction")
            value[sl] += residual.detach()


def pack_contacts(surface, poses, result, plan, targets, links):
    """One verified hand/object pair per MANO link. Part ID zero is inactive."""
    vertices = result["vertices"].detach().cpu().numpy()
    normals = hand_normals(vertices, plan["faces"])
    patches = link_ids(vertices, result["joints"].detach().cpu().numpy(), links)
    rot, pos = poses[:, :3, :3], poses[:, None, :3, 3]
    points = (vertices - pos) @ rot
    dist, nearest, n = surface.nearest(points)
    # Prefer stable observations. Supplement with close opposed patches inside
    # the contact interval only, including on the opposite side of a grasp.
    stable = np.linalg.norm(points - targets, axis=-1) < 0.010
    opposed = ((normals @ rot) * n).sum(-1) < -0.5
    eligible = plan["active"][:, None] & opposed & (abs(dist) < 0.010)
    score = stable * 2 + plan["probs"] - abs(dist) / 0.010
    data = {
        key: np.zeros((len(poses), len(links), 3), dtype=np.float32)
        for key in (
            "hand_link_contact_positions",
            "hand_link_contact_normals",
            "object_contact_positions",
            "object_contact_normals",
        )
    }
    ids = np.zeros((len(poses), len(links)), np.int32)
    for t in np.flatnonzero(plan["active"]):
        for link in np.unique(patches[t, eligible[t]]):
            candidates = eligible[t] & (patches[t] == link)
            i = np.argmax(np.where(candidates, score[t], -np.inf))
            ids[t, link] = 1
            data["hand_link_contact_positions"][t, link] = vertices[t, i]
            data["hand_link_contact_normals"][t, link] = normals[t, i]
            data["object_contact_positions"][t, link] = rot[t] @ nearest[t, i] + pos[t, 0]
            data["object_contact_normals"][t, link] = -rot[t] @ n[t, i]  # inward
    data["hand_link_contact_part_ids"] = ids
    return {k: torch.from_numpy(v) for k, v in data.items()}, dist


def refine(mano, raw, results, mesh, poses, cameras, valid, evidence, links, floor, steps=40):
    """Update world MANO parameters, FK outputs and object poses together in memory."""
    if not len(poses) or not np.isfinite(poses).all() or not np.isfinite(cameras).all():
        raise ValueError("Expected finite camera/object tracks")
    rot = poses[:, :3, :3]
    if not np.allclose(rot @ rot.transpose(0, 2, 1), np.eye(3), atol=1e-4) or np.any(
        np.linalg.det(rot) <= 0
    ):
        raise ValueError("Expected rigid poses; bake scale into the mesh before refinement")
    surface = Surface(mesh)
    plans = {}
    for side, result in results.items():
        track = valid[side] & valid["scene"]
        plans[side] = plan_hand(surface, poses, cameras, result, links, track, evidence.get(side))
    offset = object_offset(surface, poses, plans, floor, valid["scene"])
    poses[:, :3, 3] += offset
    pos = poses[:, :3, 3]
    origins = np.einsum("ti,tij->tj", cameras - pos, rot)
    contacts = {}
    for side, plan in plans.items():

        def fk(side=side):
            with torch.no_grad():
                return mano.forward(
                    side=side,
                    betas=raw[f"{side}_betas"],
                    transl=raw[f"{side}_trans"],
                    global_orient=raw[f"{side}_global_orient"],
                    finger_pose=raw[f"{side}_finger_pose"],
                )

        active = plan["active"]
        if active.any():
            trans = raw[f"{side}_trans"]
            correction = (plan["shift"] + offset) * active[:, None]
            trans += trans.new_tensor(correction)
            angle = raw[f"{side}_global_orient"]
            orient = angle.cpu().numpy().copy()
            orient[active] = (
                Rotation.from_rotvec(plan["delta"][active]) * Rotation.from_rotvec(orient[active])
            ).as_rotvec()
            angle.copy_(angle.new_tensor(orient))
        verts = fk()["vertices"].cpu().numpy()
        points = (verts - pos[:, None]) @ rot
        normals = hand_normals(verts, plan["faces"]) @ rot
        targets = stable_targets(surface, origins, points, normals, plan["probs"], active)
        local_fit(mano, side, raw, surface, poses, plan, targets, floor, steps)
        results[side] = fk()
        contacts[side], after = pack_contacts(surface, poses, results[side], plan, targets, links)
        observed = (plan["probs"] > 0.8) & active[:, None]
        report = {
            "side": side,
            "source": "haco" if side in evidence else "geometry",
            "intervals": runs(active).tolist(),
            "stable_pairs": int(np.isfinite(targets[..., 0]).sum()),
            "frames_with_contacts": int(contacts[side]["hand_link_contact_part_ids"].any(1).sum()),
        }
        for label, distance in (("before", plan["before"]), ("after", after)):
            if observed.any():
                report[f"mean_gap_{label}_mm"] = float(abs(distance[observed]).mean() * 1000)
            if surface.closed and plan["valid"].any():
                report[f"max_penetration_{label}_mm"] = float(
                    max(0, -distance[plan["valid"]].min()) * 1000
                )
        print("[egomatrix]", json.dumps(report, allow_nan=False))
    return contacts
