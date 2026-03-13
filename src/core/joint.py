"""
Joint data model: type catalogue, constraint counts, and Joint dataclass.
"""

from __future__ import annotations
import uuid
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

import numpy as np

from .math3d import vec3


class JointType(Enum):
    SPHERICAL   = auto()   # 3 constraints, 3 DOF
    REVOLUTE    = auto()   # 5 constraints, 1 DOF
    PRISMATIC   = auto()   # 5 constraints, 1 DOF
    CYLINDRICAL = auto()   # 4 constraints, 2 DOF
    UNIVERSAL   = auto()   # 4 constraints, 2 DOF
    PLANAR      = auto()   # 3 constraints, 3 DOF


# Constraints removed from the 6 relative DOF between two bodies
JOINT_CONSTRAINTS: dict[JointType, int] = {
    JointType.SPHERICAL:   3,
    JointType.REVOLUTE:    5,
    JointType.PRISMATIC:   5,
    JointType.CYLINDRICAL: 4,
    JointType.UNIVERSAL:   4,
    JointType.PLANAR:      3,
}

# Colour used to draw joint markers in the viewport
JOINT_COLORS: dict[JointType, tuple] = {
    JointType.SPHERICAL:   (0.2, 1.0, 0.4),
    JointType.REVOLUTE:    (1.0, 0.9, 0.1),
    JointType.PRISMATIC:   (0.2, 0.8, 1.0),
    JointType.CYLINDRICAL: (1.0, 0.5, 0.1),
    JointType.UNIVERSAL:   (0.9, 0.3, 1.0),
    JointType.PLANAR:      (0.5, 1.0, 0.8),
}


@dataclass
class Joint:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    type: JointType = JointType.REVOLUTE
    body_a: str = ""                                        # body UUID
    body_b: str = ""                                        # body UUID
    anchor_a: np.ndarray = field(default_factory=lambda: vec3())   # local frame of body A
    anchor_b: np.ndarray = field(default_factory=lambda: vec3())   # local frame of body B
    # Primary joint axis in the local frame of each body.
    # For revolute/prismatic/cylindrical: the rotation/sliding axis.
    # For universal: axis_a and axis_b are the two perpendicular axes.
    # For spherical/planar: axis_a is the plane normal.
    axis_a: np.ndarray = field(default_factory=lambda: vec3(0, 0, 1))
    axis_b: np.ndarray = field(default_factory=lambda: vec3(0, 0, 1))
    name: str = ""

    def constraint_count(self) -> int:
        return JOINT_CONSTRAINTS[self.type]

    def dof(self) -> int:
        return 6 - self.constraint_count()
