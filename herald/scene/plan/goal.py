"""Goal objects for planned stops: for each area the planner chose, pick the object inside it that
best matches the query, and the camera frame where that object was seen best -- so the stop's
RouteNode carries a real image goal (plus the object's position as its point goal).

The image comes from the object's detection crops (`refs[].metadata["crops"]`: [[frame, bbox],
...], frame = index into that session's sorted camera images). The image file is resolved via
the route graph itself: nav nodes of the same session already carry image paths, so their folder
is the session's image folder -- no dataset path argument needed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from herald.scene.common.graph import SceneNode
from herald.scene.common.route import RouteGraph


@dataclass
class Goal:
    object_uid: int
    pos: list[float]
    image: str | None = None
    metadata: dict = field(default_factory=dict)   # session, frame, bbox of the chosen view


def pick_goal_object(query: str, area: SceneNode, graph_by_uid: dict[int, SceneNode], encoder,
                     q_emb: np.ndarray | None = None) -> SceneNode | None:
    """The area's child object whose name is most similar to the query (cosine, same text
    encoder as descend()). None if the area has no located objects."""
    objs = [graph_by_uid[c] for c in area.children
            if c in graph_by_uid and graph_by_uid[c].level == "object" and graph_by_uid[c].geom is not None]
    if not objs:
        return None
    if q_emb is None:
        q_emb = encoder.encode([query], is_query=True)[0]
    e = encoder.encode([o.name or "" for o in objs], is_query=False)
    sim = (e @ q_emb) / (np.linalg.norm(e, axis=1) * np.linalg.norm(q_emb) + 1e-9)
    return objs[int(np.argmax(sim))]


def best_view(obj: SceneNode) -> tuple[str, int, list[float]] | None:
    """(session, frame, bbox) of the object's largest detection box, or None if it has none."""
    best = None
    for r in obj.refs:
        crops = r.metadata.get("crops")
        if isinstance(crops, str):
            crops = json.loads(crops)
        for frame, box in crops or []:
            area = (box[2] - box[0]) * (box[3] - box[1])
            if best is None or area > best[0]:
                best = (area, r.assigned_by, int(frame), [float(x) for x in box])
    return best[1:] if best else None


class SessionImages:
    """frame index -> image path per session, using the image folders the route's nav nodes
    already point into. Cached per session (one directory listing each)."""

    def __init__(self, route: RouteGraph):
        self._dirs: dict[str, Path] = {}
        for n in route.nodes:
            if n.image:
                for r in n.refs:
                    if r.assigned_by == "trajectory":
                        self._dirs.setdefault(r.assigned_id, Path(n.image).parent)
        self._files: dict[str, list[Path]] = {}

    def get(self, session: str, frame: int) -> str | None:
        d = self._dirs.get(session)
        if d is None:
            return None
        if session not in self._files:
            self._files[session] = sorted(d.glob("*.png")) or sorted(d.glob("*.jpg"))
        files = self._files[session]
        return str(files[frame]) if 0 <= frame < len(files) else None


def resolve_goals(query: str, sequence: list, graph_by_uid: dict[int, SceneNode], route: RouteGraph,
                  encoder) -> dict[int, Goal]:
    """{area uid: Goal} for every area in `sequence` that has an object to aim at."""
    q_emb = encoder.encode([query], is_query=True)[0]
    images = SessionImages(route)
    goals: dict[int, Goal] = {}
    for entry in sequence:
        area = graph_by_uid.get(entry) if isinstance(entry, int) else None
        if area is None or entry in goals:
            continue
        obj = pick_goal_object(query, area, graph_by_uid, encoder, q_emb)
        if obj is None:
            continue
        goal = Goal(obj.uid, [float(x) for x in obj.geom.offset])
        view = best_view(obj)
        if view is not None:
            session, frame, box = view
            goal.image = images.get(session, frame)
            goal.metadata = {"session": session, "frame": frame, "bbox": box}
        goals[entry] = goal
    return goals
