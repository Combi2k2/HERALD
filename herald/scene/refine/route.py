"""Build a core RouteGraph from one camera trajectory: Taubin smooth -> arc-length resample ->
one node per sample + sequential edges. Cross-session/loop connectivity is added later by
RouteGraph.absorb. Each node records its session, sequence index and source camera frame (the
pose sample nearest along the arc) in a SourceRef, and that frame's image as its `image`."""

from __future__ import annotations

import numpy as np

from herald.scene.common.route import RouteEdge, RouteGraph, RouteNode
from herald.scene.common.source import SourceRef


def _taubin(P: np.ndarray, *, lam: float = 0.5, mu: float = -0.53, iters: int = 10) -> np.ndarray:
    Q = P.astype(np.float64).copy()
    for _ in range(iters):
        for f in (lam, mu):
            lap = np.zeros_like(Q)
            lap[1:-1] = 0.5 * (Q[:-2] + Q[2:]) - Q[1:-1]
            Q[1:-1] += f * lap[1:-1]
    return Q


def _resample(P: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Arc-length resample. Returns (points, frame) where frame[k] is the index of the input
    sample nearest to point k along the arc -- i.e. which camera frame it was seen from."""
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(s[-1])
    if total < spacing:
        idx = np.array([0, len(P) - 1]) if len(P) > 1 else np.array([0])
        return P[idx], idx
    t = np.arange(0.0, total, spacing)
    hi = np.clip(np.searchsorted(s, t), 1, len(s) - 1)
    frame = np.where(t - s[hi - 1] <= s[hi] - t, hi - 1, hi)
    return np.stack([np.interp(t, s, P[:, k]) for k in range(3)], axis=1), frame


def build_route(positions, *, session: str, spacing: float = 1.0, smooth_iters: int = 10,
                images: list[str] | None = None) -> RouteGraph:
    """`images[i]` (optional) is the camera image for pose i; each node's `image` is then the
    image of its nearest source frame (that frame's index is kept in its ref metadata)."""
    prefix = f"{session}_"
    P = np.asarray(positions, np.float64)
    P = _taubin(P, iters=smooth_iters) if smooth_iters > 0 else P
    R, frame = _resample(P, spacing)
    nodes = []
    for k, (p, f) in enumerate(zip(R, frame)):
        img = str(images[int(f)]) if images is not None and int(f) < len(images) else None
        nodes.append(RouteNode(id=f"{prefix}{k}", pos=p, type="nav", image=img,
                               refs=[SourceRef("trajectory", str(session),
                                               metadata={"seq": k, "frame": int(f)})]))
    edges = [RouteEdge(f"{prefix}{k}", f"{prefix}{k + 1}", "trajectory") for k in range(len(R) - 1)]
    return RouteGraph(nodes, edges)
