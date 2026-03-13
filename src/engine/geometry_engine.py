"""
GeometryEngine: single source of truth for the scene graph.

Responsibilities:
- Create / remove rigid bodies and joints.
- Add primitives to bodies.
- Apply and query world-space transforms.
"""

from __future__ import annotations
from typing import List, Optional
import numpy as np

from ..core.math3d import Transform3D, vec3, quat_identity
from ..core.primitives import Primitive
from ..core.rigid_body import RigidBody
from ..core.joint import Joint, JointType
from ..core.scene import Scene


# Body palette for auto-colouring new bodies
_BODY_COLORS = [
    (0.35, 0.65, 1.00),   # blue
    (0.35, 1.00, 0.55),   # green
    (1.00, 0.65, 0.25),   # orange
    (0.90, 0.35, 0.35),   # red
    (0.75, 0.40, 1.00),   # purple
    (0.25, 0.90, 0.90),   # cyan
    (1.00, 0.90, 0.20),   # yellow
]


class GeometryEngine:
    def __init__(self):
        self._scene = Scene()
        self._color_idx = 0
        # Create ground body automatically
        ground = self._make_body("Ground", is_ground=True)
        self._scene.ground_id = ground.id

    # ------------------------------------------------------------------
    # Scene access
    # ------------------------------------------------------------------

    @property
    def scene(self) -> Scene:
        return self._scene

    # ------------------------------------------------------------------
    # Body management
    # ------------------------------------------------------------------

    def create_body(self, name: str = "Body", is_ground: bool = False) -> RigidBody:
        body = self._make_body(name, is_ground)
        return body

    def _make_body(self, name: str, is_ground: bool) -> RigidBody:
        if is_ground:
            color = (0.55, 0.55, 0.55)
        else:
            color = _BODY_COLORS[self._color_idx % len(_BODY_COLORS)]
            self._color_idx += 1
        body = RigidBody(name=name, is_ground=is_ground, color=color)
        self._scene.bodies.append(body)
        return body

    def remove_body(self, body_id: str) -> bool:
        """Remove a body. Returns True if found and removed."""
        body = self._scene.get_body(body_id)
        if body is None or body.is_ground:
            return False
        self._scene.bodies = [b for b in self._scene.bodies if b.id != body_id]
        return True

    def get_bodies(self) -> List[RigidBody]:
        return list(self._scene.bodies)

    # ------------------------------------------------------------------
    # Primitive management
    # ------------------------------------------------------------------

    def add_primitive(self, body_id: str, primitive: Primitive) -> Optional[Primitive]:
        body = self._scene.get_body(body_id)
        if body is None:
            return None
        body.primitives.append(primitive)
        return primitive

    def remove_primitive(self, body_id: str, primitive: Primitive) -> bool:
        body = self._scene.get_body(body_id)
        if body is None:
            return False
        try:
            body.primitives.remove(primitive)
            return True
        except ValueError:
            return False

    # ------------------------------------------------------------------
    # Transform management
    # ------------------------------------------------------------------

    def set_frame(self, body_id: str, transform: Transform3D) -> bool:
        body = self._scene.get_body(body_id)
        if body is None or body.is_ground:
            return False
        body.frame = transform
        return True

    def get_frame(self, body_id: str) -> Optional[Transform3D]:
        body = self._scene.get_body(body_id)
        return body.frame if body else None

    # ------------------------------------------------------------------
    # World-space queries
    # ------------------------------------------------------------------

    def get_world_point(self, body_id: str, local_point: np.ndarray) -> Optional[np.ndarray]:
        body = self._scene.get_body(body_id)
        if body is None:
            return None
        return body.frame.apply(np.asarray(local_point, dtype=np.float64))

    def get_local_point(self, body_id: str, world_point: np.ndarray) -> Optional[np.ndarray]:
        body = self._scene.get_body(body_id)
        if body is None:
            return None
        return body.frame.inverse_apply(np.asarray(world_point, dtype=np.float64))

    # ------------------------------------------------------------------
    # Joint management
    # ------------------------------------------------------------------

    def create_joint(
        self,
        joint_type: JointType,
        body_a_id: str,
        body_b_id: str,
        anchor_a: np.ndarray,
        anchor_b: np.ndarray,
        axis_a: Optional[np.ndarray] = None,
        axis_b: Optional[np.ndarray] = None,
        name: str = "",
    ) -> Optional[Joint]:
        if self._scene.get_body(body_a_id) is None:
            return None
        if self._scene.get_body(body_b_id) is None:
            return None
        joint = Joint(
            type=joint_type,
            body_a=body_a_id,
            body_b=body_b_id,
            anchor_a=np.asarray(anchor_a, dtype=np.float64),
            anchor_b=np.asarray(anchor_b, dtype=np.float64),
            axis_a=np.asarray(axis_a, dtype=np.float64) if axis_a is not None else vec3(0, 0, 1),
            axis_b=np.asarray(axis_b, dtype=np.float64) if axis_b is not None else vec3(0, 0, 1),
            name=name or joint_type.name.capitalize(),
        )
        self._scene.joints.append(joint)
        return joint

    def remove_joint(self, joint_id: str) -> bool:
        joint = self._scene.get_joint(joint_id)
        if joint is None:
            return False
        self._scene.joints = [j for j in self._scene.joints if j.id != joint_id]
        return True

    def get_joints(self) -> List[Joint]:
        return list(self._scene.joints)
