"""
JSON serialisation / deserialisation for the EasyMeca scene.

Schema (version 1):
{
  "version": 1,
  "bodies": [
    {
      "id": "<uuid>",
      "name": "<str>",
      "is_ground": false,
      "color": [r, g, b],
      "frame": {"translation": [x,y,z], "rotation": [w,x,y,z]},
      "primitives": [ { "type": "<PrimitiveType.name>", ... }, ... ]
    }
  ],
  "joints": [
    {
      "id": "<uuid>",
      "type": "<JointType.name>",
      "body_a": "<uuid>",
      "body_b": "<uuid>",
      "anchor_a": [x,y,z],
      "anchor_b": [x,y,z],
      "axis_a": [x,y,z],
      "axis_b": [x,y,z],
      "name": "<str>"
    }
  ]
}
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..core.math3d import Transform3D, vec3
from ..core.joint import Joint, JointType
from ..core.primitives import (
    PrimitiveType,
    PointPrimitive, LinePrimitive, CirclePrimitive, ArcPrimitive,
    PlanePrimitive, BoxPrimitive, CylinderPrimitive,
)

if TYPE_CHECKING:
    from .geometry_engine import GeometryEngine
    from ..core.scene import Scene


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _v(arr) -> list:
    return list(map(float, arr))


def _prim_to_dict(p) -> dict:
    base = {"type": p.ptype.name, "color": _v(p.color)}
    t = p.ptype
    if t == PrimitiveType.POINT:
        base["position"] = _v(p.position)
    elif t == PrimitiveType.LINE:
        base["start"] = _v(p.start)
        base["end"]   = _v(p.end)
    elif t == PrimitiveType.CIRCLE:
        base["center"] = _v(p.center)
        base["radius"] = float(p.radius)
        base["normal"] = _v(p.normal)
    elif t == PrimitiveType.ARC:
        base["center"]      = _v(p.center)
        base["radius"]      = float(p.radius)
        base["normal"]      = _v(p.normal)
        base["start_angle"] = float(p.start_angle)
        base["end_angle"]   = float(p.end_angle)
    elif t == PrimitiveType.PLANE:
        base["origin"]    = _v(p.origin)
        base["normal"]    = _v(p.normal)
        base["half_size"] = float(p.half_size)
    elif t == PrimitiveType.BOX:
        base["half_extents"] = _v(p.half_extents)
    elif t == PrimitiveType.CYLINDER:
        base["axis"]   = _v(p.axis)
        base["radius"] = float(p.radius)
        base["height"] = float(p.height)
    return base


def _prim_from_dict(d: dict):
    color = tuple(d["color"])
    t = PrimitiveType[d["type"]]
    if t == PrimitiveType.POINT:
        return PointPrimitive(color=color, position=np.array(d["position"]))
    if t == PrimitiveType.LINE:
        return LinePrimitive(color=color,
                             start=np.array(d["start"]), end=np.array(d["end"]))
    if t == PrimitiveType.CIRCLE:
        return CirclePrimitive(color=color, center=np.array(d["center"]),
                               radius=d["radius"], normal=np.array(d["normal"]))
    if t == PrimitiveType.ARC:
        return ArcPrimitive(color=color, center=np.array(d["center"]),
                            radius=d["radius"], normal=np.array(d["normal"]),
                            start_angle=d["start_angle"], end_angle=d["end_angle"])
    if t == PrimitiveType.PLANE:
        return PlanePrimitive(color=color, origin=np.array(d["origin"]),
                              normal=np.array(d["normal"]), half_size=d["half_size"])
    if t == PrimitiveType.BOX:
        return BoxPrimitive(color=color, half_extents=np.array(d["half_extents"]))
    if t == PrimitiveType.CYLINDER:
        return CylinderPrimitive(color=color, axis=np.array(d["axis"]),
                                 radius=d["radius"], height=d["height"])
    raise ValueError(f"Unknown primitive type: {d['type']}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def scene_to_dict(scene: Scene) -> dict:
    bodies = []
    for b in scene.bodies:
        bodies.append({
            "id":       b.id,
            "name":     b.name,
            "is_ground": b.is_ground,
            "color":    _v(b.color),
            "frame": {
                "translation": _v(b.frame.translation),
                "rotation":    _v(b.frame.rotation),
            },
            "primitives": [_prim_to_dict(p) for p in b.primitives],
        })

    joints = []
    for j in scene.joints:
        joints.append({
            "id":       j.id,
            "type":     j.type.name,
            "body_a":   j.body_a,
            "body_b":   j.body_b,
            "anchor_a": _v(j.anchor_a),
            "anchor_b": _v(j.anchor_b),
            "axis_a":   _v(j.axis_a),
            "axis_b":   _v(j.axis_b),
            "name":     j.name,
        })

    return {"version": 1, "bodies": bodies, "joints": joints}


def scene_from_dict(engine: GeometryEngine, data: dict) -> None:
    """Clear the engine and rebuild scene from *data* (result of scene_to_dict)."""
    if data.get("version", 1) != 1:
        raise ValueError(f"Unsupported scene version: {data['version']}")

    # Remove all non-ground bodies (joints are removed by cascade)
    for body in list(engine.get_bodies()):
        if not body.is_ground:
            engine.remove_body(body.id)

    ground = engine.scene.get_ground()

    # Recreate bodies in order, preserving ids
    id_map: dict[str, str] = {}   # old_id → new_id (should be identical, but just in case)
    for bd in data["bodies"]:
        if bd["is_ground"]:
            # Restore ground frame and primitives
            ground.frame.translation = np.array(bd["frame"]["translation"])
            ground.frame.rotation    = np.array(bd["frame"]["rotation"])
            ground.primitives.clear()
            for pd in bd["primitives"]:
                ground.primitives.append(_prim_from_dict(pd))
            id_map[bd["id"]] = ground.id
        else:
            body = engine.create_body(bd["name"])
            # Overwrite the auto-assigned UUID to preserve joint references.
            # Scene.get_body() does a linear scan on b.id, so this is safe.
            body.id = bd["id"]
            body.color = tuple(bd["color"])
            body.frame = Transform3D(
                translation=np.array(bd["frame"]["translation"]),
                rotation=np.array(bd["frame"]["rotation"]),
            )
            body.primitives.clear()
            for pd in bd["primitives"]:
                body.primitives.append(_prim_from_dict(pd))
            id_map[bd["id"]] = body.id

    # Recreate joints
    for jd in data["joints"]:
        joint = Joint(
            id=jd["id"],
            type=JointType[jd["type"]],
            body_a=jd["body_a"],
            body_b=jd["body_b"],
            anchor_a=np.array(jd["anchor_a"]),
            anchor_b=np.array(jd["anchor_b"]),
            axis_a=np.array(jd["axis_a"]),
            axis_b=np.array(jd["axis_b"]),
            name=jd.get("name", ""),
        )
        engine.scene.joints.append(joint)


def save_scene(scene: Scene, path: str | Path) -> None:
    data = scene_to_dict(scene)
    Path(path).write_text(json.dumps(data, indent=2))


def load_scene(engine: GeometryEngine, path: str | Path) -> None:
    data = json.loads(Path(path).read_text())
    scene_from_dict(engine, data)
