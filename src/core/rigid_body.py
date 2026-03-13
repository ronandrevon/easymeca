"""
RigidBody: a named body with a world transform and a list of primitives.
"""

from __future__ import annotations
import uuid
from dataclasses import dataclass, field
from typing import List

from .math3d import Transform3D
from .primitives import Primitive


@dataclass
class RigidBody:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    name: str = "Body"
    primitives: List[Primitive] = field(default_factory=list)
    frame: Transform3D = field(default_factory=Transform3D)
    is_ground: bool = False
    color: tuple = (0.4, 0.7, 1.0)   # default blue; ground uses grey

    def __post_init__(self):
        if self.is_ground:
            self.color = (0.55, 0.55, 0.55)
