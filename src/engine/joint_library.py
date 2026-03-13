"""
Joint Library: generates scalar constraint equations for each joint type.

Each equation is a callable  f(poses) -> float  where
  poses: dict[body_id: str, Transform3D]
and the equation evaluates to 0 when the constraint is satisfied.

Conventions
-----------
- p_X_world  = R_X * anchor_X + t_X   (world position of anchor on body X)
- axis_X_world = R_X * axis_X          (world direction of joint axis on body X)
- u_X, v_X   = perp_basis(axis_X_world) (two vectors perpendicular to axis_X_world)
"""

from __future__ import annotations
from typing import Callable

import numpy as np

from ..core.joint import Joint, JointType
from ..core.math3d import Transform3D, quat_to_matrix3, perp_basis

# Type alias
PoseState = dict[str, Transform3D]
ConstraintFn = Callable[[PoseState], float]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def get_constraint_equations(joint: Joint) -> list[ConstraintFn]:
    """Return a list of scalar constraint functions for *joint*."""
    builders = {
        JointType.SPHERICAL:   _spherical,
        JointType.REVOLUTE:    _revolute,
        JointType.PRISMATIC:   _prismatic,
        JointType.CYLINDRICAL: _cylindrical,
        JointType.UNIVERSAL:   _universal,
        JointType.PLANAR:      _planar,
    }
    return builders[joint.type](joint)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _world_anchor(poses: PoseState, body_id: str, anchor_local: np.ndarray) -> np.ndarray:
    return poses[body_id].apply(anchor_local)


def _world_axis(poses: PoseState, body_id: str, axis_local: np.ndarray) -> np.ndarray:
    R = quat_to_matrix3(poses[body_id].rotation)
    return R @ axis_local


# ---------------------------------------------------------------------------
# Per-joint constraint generators
# ---------------------------------------------------------------------------

def _spherical(j: Joint) -> list[ConstraintFn]:
    """3 constraints: anchor coincidence."""
    eqs = []
    for i in range(3):
        def eq(poses, _i=i):
            pA = _world_anchor(poses, j.body_a, j.anchor_a)
            pB = _world_anchor(poses, j.body_b, j.anchor_b)
            return float(pA[_i] - pB[_i])
        eqs.append(eq)
    return eqs


def _revolute(j: Joint) -> list[ConstraintFn]:
    """5 constraints: anchor coincidence (3) + axis alignment (2)."""
    eqs = _spherical(j)   # reuse anchor coincidence

    def eq_axis1(poses):
        ax_B = _world_axis(poses, j.body_b, j.axis_b)
        ax_A = _world_axis(poses, j.body_a, j.axis_a)
        u, _ = perp_basis(ax_A)
        return float(np.dot(u, ax_B))

    def eq_axis2(poses):
        ax_B = _world_axis(poses, j.body_b, j.axis_b)
        ax_A = _world_axis(poses, j.body_a, j.axis_a)
        _, v = perp_basis(ax_A)
        return float(np.dot(v, ax_B))

    eqs += [eq_axis1, eq_axis2]
    return eqs


def _prismatic(j: Joint) -> list[ConstraintFn]:
    """5 constraints: translation locked perpendicular to axis (2)
                      + axis alignment (2) + no spin about axis (1)."""
    eqs = []

    # Translation constraints (anchor difference must be along axis_A)
    for _k in range(2):
        def eq_trans(poses, k=_k):
            pA  = _world_anchor(poses, j.body_a, j.anchor_a)
            pB  = _world_anchor(poses, j.body_b, j.anchor_b)
            axA = _world_axis(poses, j.body_a, j.axis_a)
            u, v = perp_basis(axA)
            basis = [u, v]
            return float(np.dot(pA - pB, basis[k]))
        eqs.append(eq_trans)

    # Axis alignment (forces axis_B || axis_A)
    def eq_al1(poses):
        axA = _world_axis(poses, j.body_a, j.axis_a)
        axB = _world_axis(poses, j.body_b, j.axis_b)
        u, _ = perp_basis(axA)
        return float(np.dot(u, axB))

    def eq_al2(poses):
        axA = _world_axis(poses, j.body_a, j.axis_a)
        axB = _world_axis(poses, j.body_b, j.axis_b)
        _, v = perp_basis(axA)
        return float(np.dot(v, axB))

    # No spin: u_A_world · u_B_world = 1  →  stored as  (1 - dot) but gradient
    # is cleaner as:  v_A · u_B = 0  (forces u_B in the same direction as u_A)
    def eq_spin(poses):
        axA = _world_axis(poses, j.body_a, j.axis_a)
        axB = _world_axis(poses, j.body_b, j.axis_b)
        uA, vA = perp_basis(axA)
        uB, _  = perp_basis(axB)
        return float(np.dot(vA, uB))

    eqs += [eq_al1, eq_al2, eq_spin]
    return eqs


def _cylindrical(j: Joint) -> list[ConstraintFn]:
    """4 constraints: axis alignment (2) + translation perp to axis (2)."""
    eqs = []

    for _k in range(2):
        def eq_trans(poses, k=_k):
            pA  = _world_anchor(poses, j.body_a, j.anchor_a)
            pB  = _world_anchor(poses, j.body_b, j.anchor_b)
            axA = _world_axis(poses, j.body_a, j.axis_a)
            u, v = perp_basis(axA)
            return float(np.dot(pA - pB, [u, v][k]))
        eqs.append(eq_trans)

    def eq_al1(poses):
        axA = _world_axis(poses, j.body_a, j.axis_a)
        axB = _world_axis(poses, j.body_b, j.axis_b)
        u, _ = perp_basis(axA)
        return float(np.dot(u, axB))

    def eq_al2(poses):
        axA = _world_axis(poses, j.body_a, j.axis_a)
        axB = _world_axis(poses, j.body_b, j.axis_b)
        _, v = perp_basis(axA)
        return float(np.dot(v, axB))

    eqs += [eq_al1, eq_al2]
    return eqs


def _universal(j: Joint) -> list[ConstraintFn]:
    """4 constraints: anchor coincidence (3) + axes perpendicular (1)."""
    eqs = _spherical(j)

    def eq_perp(poses):
        axA = _world_axis(poses, j.body_a, j.axis_a)
        axB = _world_axis(poses, j.body_b, j.axis_b)
        return float(np.dot(axA, axB))   # = 0 when axes are perpendicular

    eqs.append(eq_perp)
    return eqs


def _planar(j: Joint) -> list[ConstraintFn]:
    """3 constraints: normal alignment (2) + point on plane (1)."""
    eqs = []

    # Normal alignment: normal_B must be parallel to normal_A
    def eq_n1(poses):
        nA = _world_axis(poses, j.body_a, j.axis_a)
        nB = _world_axis(poses, j.body_b, j.axis_b)
        u, _ = perp_basis(nA)
        return float(np.dot(u, nB))

    def eq_n2(poses):
        nA = _world_axis(poses, j.body_a, j.axis_a)
        nB = _world_axis(poses, j.body_b, j.axis_b)
        _, v = perp_basis(nA)
        return float(np.dot(v, nB))

    # Point-on-plane: anchor distance along normal = 0
    def eq_plane(poses):
        pA = _world_anchor(poses, j.body_a, j.anchor_a)
        pB = _world_anchor(poses, j.body_b, j.anchor_b)
        nA = _world_axis(poses, j.body_a, j.axis_a)
        return float(np.dot(pA - pB, nA))

    eqs += [eq_n1, eq_n2, eq_plane]
    return eqs
