"""
Scene: top-level container for bodies and joints.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional

from .rigid_body import RigidBody
from .joint import Joint


@dataclass
class Scene:
    bodies: List[RigidBody] = field(default_factory=list)
    joints: List[Joint] = field(default_factory=list)
    ground_id: Optional[str] = None

    def get_body(self, body_id: str) -> Optional[RigidBody]:
        for b in self.bodies:
            if b.id == body_id:
                return b
        return None

    def get_ground(self) -> Optional[RigidBody]:
        if self.ground_id:
            return self.get_body(self.ground_id)
        return None

    def get_joint(self, joint_id: str) -> Optional[Joint]:
        for j in self.joints:
            if j.id == joint_id:
                return j
        return None
