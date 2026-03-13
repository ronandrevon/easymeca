"""
Geometric primitives stored in a rigid body's local coordinate frame.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum, auto
import numpy as np
from .math3d import vec3


class PrimitiveType(Enum):
    POINT    = auto()
    LINE     = auto()
    CIRCLE   = auto()
    ARC      = auto()
    PLANE    = auto()
    BOX      = auto()
    CYLINDER = auto()


@dataclass
class Primitive:
    ptype: PrimitiveType
    color: tuple = (0.8, 0.8, 0.8)   # RGB, overridden by body color in renderer


@dataclass
class PointPrimitive(Primitive):
    position: np.ndarray = field(default_factory=lambda: vec3())
    ptype: PrimitiveType = field(default=PrimitiveType.POINT, init=False, repr=False)

    def __post_init__(self):
        self.ptype = PrimitiveType.POINT


@dataclass
class LinePrimitive(Primitive):
    start: np.ndarray = field(default_factory=lambda: vec3(-0.5))
    end: np.ndarray   = field(default_factory=lambda: vec3(0.5))
    ptype: PrimitiveType = field(default=PrimitiveType.LINE, init=False, repr=False)

    def __post_init__(self):
        self.ptype = PrimitiveType.LINE


@dataclass
class CirclePrimitive(Primitive):
    center: np.ndarray = field(default_factory=lambda: vec3())
    radius: float = 1.0
    normal: np.ndarray = field(default_factory=lambda: vec3(0, 0, 1))
    ptype: PrimitiveType = field(default=PrimitiveType.CIRCLE, init=False, repr=False)

    def __post_init__(self):
        self.ptype = PrimitiveType.CIRCLE


@dataclass
class ArcPrimitive(Primitive):
    center: np.ndarray = field(default_factory=lambda: vec3())
    radius: float = 1.0
    normal: np.ndarray = field(default_factory=lambda: vec3(0, 0, 1))
    start_angle: float = 0.0       # radians
    end_angle: float   = np.pi     # radians
    ptype: PrimitiveType = field(default=PrimitiveType.ARC, init=False, repr=False)

    def __post_init__(self):
        self.ptype = PrimitiveType.ARC


@dataclass
class PlanePrimitive(Primitive):
    origin: np.ndarray = field(default_factory=lambda: vec3())
    normal: np.ndarray = field(default_factory=lambda: vec3(0, 0, 1))
    half_size: float = 1.0          # drawn as a square
    ptype: PrimitiveType = field(default=PrimitiveType.PLANE, init=False, repr=False)

    def __post_init__(self):
        self.ptype = PrimitiveType.PLANE


@dataclass
class BoxPrimitive(Primitive):
    half_extents: np.ndarray = field(default_factory=lambda: vec3(0.5, 0.5, 0.5))
    ptype: PrimitiveType = field(default=PrimitiveType.BOX, init=False, repr=False)

    def __post_init__(self):
        self.ptype = PrimitiveType.BOX


@dataclass
class CylinderPrimitive(Primitive):
    axis: np.ndarray = field(default_factory=lambda: vec3(0, 0, 1))
    radius: float = 0.5
    height: float = 1.0
    ptype: PrimitiveType = field(default=PrimitiveType.CYLINDER, init=False, repr=False)

    def __post_init__(self):
        self.ptype = PrimitiveType.CYLINDER
