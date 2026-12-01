# Stage 3.1 — Plan output (waypoints for the controller)

**Script:** `scripts/scene_plan.py --out plan.json` · **Modules:** `herald/scene/plan/pipeline.py`
(`plan_route`, `plan_route_iterative`, `PlanResult.waypoints`), `herald/scene/plan/goal.py`
(`resolve_goals`), `herald/scene/common/route.py` (`RouteNode`).
**Input:** a query, `scene_graph.json`, `route.json` (with node images, stage 2.4), robot position.
**Output:** `PlanResult`; `--out` writes it as JSON, including `waypoints`.

## The waypoint (one shape for every node)

`waypoints` is the full path from the node nearest the robot to the goal, in order. Every entry is
a `RouteNode.to_dict()`:

| field | type | meaning |
|-------|------|---------|
| `id` | str | stable node id (`<session>_<seq>` for nav, `poi_<area>_o<object>` for stops) |
| `type` | `"nav"` \| `"poi"` | `nav` = pass through; `poi` = a stop the query asked for. The last `poi` is the goal. |
| `pos` | `[x, y, z]` \| `null` | point goal in the canonical (map) frame |
| `image` | path \| `null` | image goal: what the camera should see at this node |
| `refs` | list of `SourceRef` | provenance only; a controller can ignore it |

A controller reads only `type`, `pos` and `image`. Either goal can be missing, so the same
interface covers point-only, image-only (e.g. a user-supplied photo) and point+image goals.
`RouteGraph` itself refuses nodes with `pos = null`; a position-free node can exist only in a plan.

### Where each field comes from

- **nav nodes** — copied from `route.json`. `image` is the session camera frame nearest that node
  along the walked trajectory; `refs = [{assigned_by: "trajectory", assigned_id: <session>,
  metadata: {seq, frame}}]`.
- **poi nodes** — one per area in the ordered sequence. `goal.py` picks the area's child object
  whose name is closest to the query (same text encoder as `descend()`), then the object's largest
  detection box among its crops. `pos` = object centre; `image` = that detection frame;
  `refs = [area ref, {assigned_by: "scene_graph", assigned_id: <object uid>, metadata: {session,
  frame, bbox}}]`. If an area has no located object, the stop falls back to the area (`poi_<area>`,
  area position, no image).

Example (Hospital P0000, "buy a drink from the vending machine, then sit on a bench in the
waiting area"): stops `poi_625_o571` (vending machine, frame 1956) and `poi_619_o357` (bench,
frame 1124); 178 waypoints, all with images; 197.4 m.

## Knobs

`--no-goal-objects` (stop at the area instead of an object; the eval harness calls
`plan_route(..., goal_objects=False)` by default so its `poi_<area>` ids stay unchanged) ·
`--spacing` in stage 2.4 (nav-node density, e.g. 2 m for a sparser controller graph).

## Notes

- `image` paths are absolute paths on the machine that built `route.json`; copy or remap them
  when training elsewhere.
- Lengths count each edge once (duplicate edges from repeated proximity passes are ignored).
