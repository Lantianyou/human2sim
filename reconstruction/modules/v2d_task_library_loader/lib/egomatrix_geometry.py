# SPDX-License-Identifier: Apache-2.0
"""EgoMatrix-inspired geometry for metric single-object tracks. Lengths are metres."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import igl
import numpy as np
import trimesh
from scipy.ndimage import median_filter
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def runs(mask):
    """Half-open intervals, including ones touching the sequence boundaries."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return edges.reshape(-1, 2)


def contact_frames(confidence, proximity, valid):
    """Appendix A.1, Eq. 12. Never smooth or bridge across a missing track."""
    valid = np.asarray(valid, bool)
    score = (0.65 * confidence + 0.35 * proximity) * proximity
    active = np.zeros_like(valid)
    for start, end in runs(valid):
        s = median_filter(score[start:end], size=5, mode="nearest")
        last = None
        for a, b in runs(s >= 0.38):
            if np.count_nonzero(s[a:b] >= 0.68) < 3:
                continue
            a, b = start + a, start + b
            if last is not None and a - last <= 8 and np.all(proximity[last:a] >= 0.5):
                a = last
            active[a:b] = True
            last = b
    return active


class Surface:
    """A single acceleration tree in object space, reused for all frames."""

    def __init__(self, mesh):
        # UV seams can duplicate vertices. Merge positions on a geometry-only copy.
        clean = trimesh.Trimesh(mesh.vertices.copy(), mesh.faces.copy(), validate=True)
        if not len(clean.faces) or not np.isfinite(clean.vertices).all():
            raise ValueError("EgoMatrix needs a finite, non-empty triangle mesh")
        self.closed = clean.is_volume
        if not self.closed:
            warnings.warn("Open object mesh: disabling signed hand-to-object penetration loss")
        self.v = np.asarray(clean.vertices, np.float64)
        self.f = np.asarray(clean.faces, np.int64)
        self.n = np.asarray(clean.face_normals)
        self.tree = igl.AABB()
        self.tree.init(self.v, self.f)

    def nearest(self, points):
        shape = points.shape
        d2, face, q = self.tree.squared_distance(
            self.v, self.f, np.asarray(points, np.float64).reshape(-1, 3)
        )
        nearest = q.reshape(shape)
        normals = self.n[face].reshape(shape)
        d = np.sqrt(np.maximum(d2, 0)).reshape(shape[:-1])
        if self.closed:
            # Local oriented distance. At an edge the nearest face supplies the normal.
            d = np.where(((points - nearest) * normals).sum(-1) < 0, -d, d)
        return d, nearest, normals

    def rays(self, origin, points, hand_normals=None):
        """Front-to-back ranks and intersections, in object coordinates."""
        flat = points.reshape(-1, 3)
        directions = unit(flat - origin)
        hits = self.tree.intersect_ray(
            self.v, self.f, np.broadcast_to(origin, flat.shape).copy(), directions
        )
        targets = np.full_like(flat, np.nan)
        ranks = np.full(len(flat), -1)
        depths = np.linalg.norm(flat - origin, axis=-1)
        for i, intersections in enumerate(hits):
            best = np.inf
            for rank, (face, depth, _, _) in enumerate(sorted(intersections, key=lambda h: h[1])):
                cost = abs(depth - depths[i])
                if hand_normals is not None:
                    opposition = -hand_normals[i] @ self.n[face]
                    if cost > 0.015 or opposition <= 0.5:
                        continue
                    cost = -opposition
                if depth > 0 and cost < best:
                    best = cost
                    ranks[i] = rank
                    targets[i] = origin + directions[i] * depth
        return targets.reshape(points.shape), ranks.reshape(points.shape[:-1])


def detect(surface, points, normals, valid, evidence=None):
    """Use optional HACO + mask scores, otherwise estimate confidence from geometry."""
    dist, _, obj_normals = surface.nearest(points)
    if evidence is None:
        # Conservative proxy specific to metric bundles. No motion gate: a static
        # grasp before lift or after placement is still a contact.
        opposed = -(normals * obj_normals).sum(-1) > 0.5
        proximity = np.clip((0.035 - np.min(abs(dist), axis=1)) / 0.020, 0, 1)
        probs = np.clip((0.030 - abs(dist)) / 0.015, 0, 1) * opposed
    else:
        probs, proximity = evidence
        for a, shape in ((probs, dist.shape), (proximity, valid.shape)):
            if a.shape != shape or not np.isfinite(a).all() or np.any((a < 0) | (a > 1)):
                raise ValueError(f"Expected contact scores in [0, 1] with shape {shape}")
    # Avoid letting a lone noisy vertex activate a grasp.
    confidence = np.sort(probs, axis=1)[:, -5:].mean(axis=1)
    active = contact_frames(confidence, proximity, valid)
    return active, probs, dist


def starts(surface, origin, points, patches, axis):
    """Select up to five diverse starts by patch-wise ray ranks (Appendix A.2)."""
    offsets = np.arange(-17, 18) * 0.005
    scan = points[None] + offsets[:, None, None] * axis
    targets, rank = surface.rays(origin, scan)
    quality = np.nan_to_num(np.linalg.norm(targets - scan, axis=-1), nan=0.10).mean(1)
    quality = (quality - quality.min()) / max(np.ptp(quality), 1e-9)
    features = []
    for patch in np.unique(patches):
        r = rank[:, patches == patch]
        hist = (np.minimum(r, 8)[..., None] == np.arange(9)).sum(1)
        features.extend(
            [hist / np.maximum(hist.sum(1, keepdims=True), 1), (r >= 0).mean(1, keepdims=True) / 4]
        )
    desc = np.hstack(features)
    distance = cdist(desc, desc, "cityblock") / desc.shape[1]
    keep = [17]
    for _ in range(4):
        diversity = distance[keep].min(0)
        score = diversity - 0.05 * quality
        if diversity.max() < 1e-6:
            score = -quality
            # At least 10 mm (two scan steps) from any previously kept start.
            spacing = np.abs(np.arange(len(offsets))[None] - np.array(keep)[:, None])
            score[spacing.min(0) < 2] = -np.inf
        score[keep] = -np.inf
        keep.append(int(np.argmax(score)))
    return [(offsets[k] * axis, targets[k]) for k in keep]


@dataclass
class Candidate:
    shift: np.ndarray
    rotvec: np.ndarray
    cost: float

    @property
    def state(self):
        # Convert radians to equivalent displacement at a 7 cm finger lever arm.
        return np.r_[self.shift, 0.07 * self.rotvec]


def _bound(x, radius):
    return x * min(1.0, radius / max(np.linalg.norm(x), 1e-12))


def coarse_frame(surface, origin, wrist, points, normals, patches, probs):
    """Bounded rigid ICP in the object's frame, keeping finger angles fixed."""
    ids = np.flatnonzero(probs > 0.8)
    zero = Candidate(np.zeros(3), np.zeros(3), 0.0)
    if not len(ids):
        return [zero]
    # Stratify dense patches to bound per-frame ray cost.
    groups = [ids[patches[ids] == i] for i in np.unique(patches[ids])]
    ids = np.concatenate([p[:: int(np.ceil(len(p) / 12))] for p in groups])
    axis = unit(points.mean(0) - origin)
    out = []
    for shift, target in starts(surface, origin, points[ids], patches[ids], axis):
        rot = np.zeros(3)
        hit = np.isfinite(target).all(-1)
        for eta in (1.0, 0.65, 0.3, 0.0, 0.0):
            arms = Rotation.from_rotvec(rot).apply(points - wrist)
            x = arms + wrist + shift
            d, near, n = surface.nearest(x)
            goal = near[ids].copy()
            goal[hit] += eta * (target[hit] - goal[hit])
            # Translation + small left rotation about the wrist. Include the
            # deepest collisions, so a ray through the far wall cannot win cheaply.
            inside = np.flatnonzero(d < -0.0005)
            idx = np.r_[ids, inside]
            error = np.vstack((goal - x[ids], 2 * (near[inside] - x[inside])))
            jac = np.empty((len(idx), 3, 6))
            jac[:, :, :3] = np.eye(3)
            jac[:, :, 3:] = np.cross(np.eye(3), arms[idx, None]).transpose(0, 2, 1)
            jac[len(ids) :] *= 2
            a = jac.reshape(-1, 6)
            # Penalize lateral displacement more strongly than ray depth drift.
            prior = np.diag([0.02] * 3 + [0.0004] * 3) * len(ids)
            prior[:3, :3] += 0.08 * len(ids) * (np.eye(3) - np.outer(axis, axis))
            step = np.linalg.solve(a.T @ a + prior, a.T @ error.ravel() - prior @ np.r_[shift, rot])
            shift = _bound(shift + step[:3], 0.10)
            rot = _bound(rot + step[3:], np.deg2rad(10))
        rotation = Rotation.from_rotvec(rot)
        x = rotation.apply(points - wrist) + wrist + shift
        d, _, n = surface.nearest(x)
        gap = np.mean(abs(d[ids]))
        penetration = max(0.0, -d.min())
        mismatch = np.maximum(0.5 + (rotation.apply(normals[ids]) * n[ids]).sum(1), 0).mean()
        cost = (gap / 0.005) ** 2 + (penetration / 0.003) ** 2 + mismatch
        cost += (np.linalg.norm(shift) / 0.045) ** 2 + (np.linalg.norm(rot) / 0.18) ** 2
        if np.isfinite(cost):
            out.append(Candidate(shift, rot, cost))
    if not out:
        raise ValueError("No finite contact solution")
    return out


def temporal_path(frames):
    """Second-order dynamic programming on relative pose corrections, Eq. 14."""
    if len(frames) == 1:
        return [min(frames[0], key=lambda c: c.cost)]
    states = [np.stack([c.state for c in frame]) for frame in frames]
    unary = [np.array([c.cost for c in frame]) for frame in frames]
    cost = unary[0][:, None]
    history = []
    previous_delta = None
    for t in range(1, len(frames)):
        delta = states[t][None] - states[t - 1][:, None]
        if previous_delta is not None:
            accel = delta[None] - previous_delta[:, :, None]
            options = cost[:, :, None] + np.sum((accel / 0.015) ** 2, axis=-1)
            history.append(options.argmin(0))
            cost = options.min(0)
        cost = cost + unary[t] + np.sum((delta / 0.020) ** 2, axis=-1)
        previous_delta = delta
    indices = list(np.unravel_index(cost.argmin(), cost.shape))
    for back in reversed(history):
        indices.insert(0, back[indices[0], indices[1]])
    return [frame[k] for frame, k in zip(frames, indices, strict=True)]


def medoid(points):
    """Dominant DBSCAN core component plus borders, eps=5 mm, min_samples=3."""
    distances = cdist(points, points)
    near = distances <= 0.005
    core = near.sum(0) >= 3
    if not core.any():
        return None
    count, labels = connected_components(near[core][:, core], directed=False)
    clusters = [np.flatnonzero(near[core][labels == i].any(0)) for i in range(count)]
    ids = max(clusters, key=len)
    return points[ids[np.argmin(distances[np.ix_(ids, ids)].sum(1))]]


def stable_targets(surface, origins, points, normals, probs, active):
    """Canonical targets for local FK. Preserve sliding by splitting moving patches."""
    targets = np.full_like(points, np.nan)
    for start, stop in runs(active):
        prob = median_filter(probs[start:stop], size=(3, 1), mode="nearest")
        for t, scores in enumerate(prob, start):
            ids = np.flatnonzero(scores > 0.8)
            if not len(ids):
                continue
            x = points[t, ids]
            target, _ = surface.rays(origins[t], x, normals[t, ids])
            # A silhouette contact can miss all camera rays. Use a nearby
            # opposing face as a supplementary contact in that case.
            d, near, n = surface.nearest(x)
            ok = (abs(d) <= 0.015) & ((normals[t, ids] * n).sum(-1) < -0.5)
            fallback = ~np.isfinite(target[:, 0]) & ok
            target[fallback] = near[fallback]
            targets[t, ids] = target
        for i in np.flatnonzero(np.isfinite(targets[start:stop, :, 0]).any(0)):
            p = targets[start:stop, i]
            for a, b in runs(np.isfinite(p[:, 0])):
                # Do not pull the same vertex back to an old grasp after sliding.
                k = a
                while k < b:
                    end = k + 1
                    while end < b and np.linalg.norm(p[end] - p[k]) < 0.015:
                        end += 1
                    center = medoid(p[k:end])
                    p[k:end] = np.nan if center is None else center
                    k = end
    return targets
