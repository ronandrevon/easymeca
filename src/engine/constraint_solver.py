"""
Constraint Solver

Responsibilities:
- Grübler DOF analysis.
- Assemble constraint vector Φ(q) and numerical Jacobian J = ∂Φ/∂q.
- Consistency check (rank vs. expected constraints).

Pose parameterisation for the Jacobian
---------------------------------------
For each non-ground body i, the solver uses 6 DOF:
  cols 6i+0..2 : world-frame translation perturbations
  cols 6i+3..5 : world-frame rotation perturbations (axis-angle, right-multiply)

Ground body is always excluded (0 free DOF).
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..core.math3d import (
    Transform3D, quat_from_axis_angle, quat_multiply, quat_normalize,
)
from ..core.joint import JOINT_CONSTRAINTS
from .joint_library import get_constraint_equations, PoseState

if TYPE_CHECKING:
    from .geometry_engine import GeometryEngine


_EPS = 1e-7
_WORLD_AXES = [
    np.array([1.0, 0.0, 0.0]),
    np.array([0.0, 1.0, 0.0]),
    np.array([0.0, 0.0, 1.0]),
]


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class DOFResult:
    mobility: int
    body_count: int          # total (including ground)
    joint_count: int
    total_constraints: int
    warnings: list[str]


@dataclass
class ConsistencyReport:
    status: str              # 'OK' | 'UNDERCONSTRAINED' | 'OVERCONSTRAINED' | 'REDUNDANT'
    mobility: int
    jacobian_rank: int
    expected_rank: int
    message: str


# ---------------------------------------------------------------------------
# ConstraintSolver
# ---------------------------------------------------------------------------

class ConstraintSolver:
    def __init__(self, engine: GeometryEngine):
        self._engine = engine

    # ------------------------------------------------------------------
    # DOF analysis
    # ------------------------------------------------------------------

    def compute_dof(self) -> DOFResult:
        bodies = self._engine.get_bodies()
        joints = self._engine.get_joints()
        n = len(bodies)
        total_c = sum(JOINT_CONSTRAINTS[j.type] for j in joints)
        mobility = 6 * (n - 1) - total_c
        warnings = []
        if mobility < 0:
            warnings.append(f"Over-constrained: Grübler gives M={mobility}")
        elif mobility == 0:
            pass  # fully constrained / structure
        else:
            warnings.append(f"Under-constrained: M={mobility} free DOF")
        if n <= 1:
            warnings.append("No non-ground bodies — add bodies and joints")
        return DOFResult(
            mobility=mobility,
            body_count=n,
            joint_count=len(joints),
            total_constraints=total_c,
            warnings=warnings,
        )

    # ------------------------------------------------------------------
    # Constraint vector
    # ------------------------------------------------------------------

    def get_poses(self) -> PoseState:
        return {b.id: b.frame for b in self._engine.get_bodies()}

    def assemble_constraint_vector(self, poses: PoseState) -> np.ndarray:
        values = []
        for joint in self._engine.get_joints():
            for eq in get_constraint_equations(joint):
                values.append(eq(poses))
        return np.array(values, dtype=np.float64)

    # ------------------------------------------------------------------
    # Jacobian (numerical)
    # ------------------------------------------------------------------

    def assemble_jacobian(self, poses: PoseState) -> np.ndarray:
        """Return Jacobian J  shape (m, 6*(n_free))."""
        free_bodies = [b for b in self._engine.get_bodies() if not b.is_ground]
        phi0 = self.assemble_constraint_vector(poses)
        m = len(phi0)
        n_free = len(free_bodies)

        if m == 0 or n_free == 0:
            return np.zeros((m, 6 * n_free))

        J = np.zeros((m, 6 * n_free))

        for bi, body in enumerate(free_bodies):
            base_col = 6 * bi

            # Translation perturbations
            for i in range(3):
                poses_p = _perturb_translation(poses, body.id, i, _EPS)
                phi_p = self.assemble_constraint_vector(poses_p)
                J[:, base_col + i] = (phi_p - phi0) / _EPS

            # Rotation perturbations (world-frame axis-angle)
            for i, axis in enumerate(_WORLD_AXES):
                poses_p = _perturb_rotation(poses, body.id, axis, _EPS)
                phi_p = self.assemble_constraint_vector(poses_p)
                J[:, base_col + 3 + i] = (phi_p - phi0) / _EPS

        return J

    # ------------------------------------------------------------------
    # Consistency check
    # ------------------------------------------------------------------

    def check_consistency(self) -> ConsistencyReport:
        poses = self.get_poses()
        dof_result = self.compute_dof()
        phi = self.assemble_constraint_vector(poses)
        m = len(phi)

        if m == 0:
            mob = dof_result.mobility
            status = 'UNDERCONSTRAINED' if mob > 0 else 'OK'
            return ConsistencyReport(status, mob, 0, 0,
                                     "No constraints — unconstrained scene.")

        J = self.assemble_jacobian(poses)
        rank = int(np.linalg.matrix_rank(J, tol=1e-6))
        expected_rank = m  # ideally full row rank

        mob = dof_result.mobility
        if mob < 0:
            status = 'OVERCONSTRAINED'
            msg = f"Grübler M={mob}. Check for conflicting joints."
        elif rank < m:
            status = 'REDUNDANT'
            msg = f"Rank deficiency: rank={rank} < {m} constraints. Redundant/parallel joints."
        elif mob > 0:
            status = 'UNDERCONSTRAINED'
            msg = f"M={mob} free DOF remaining."
        else:
            status = 'OK'
            msg = "Mechanism is properly constrained (M=0)."

        return ConsistencyReport(status, mob, rank, expected_rank, msg)


# ---------------------------------------------------------------------------
# Perturbation helpers
# ---------------------------------------------------------------------------

def _perturb_translation(poses: PoseState, body_id: str, axis_idx: int,
                          eps: float) -> PoseState:
    out = {bid: (t.copy() if bid == body_id else t) for bid, t in poses.items()}
    out[body_id].translation[axis_idx] += eps
    return out


def _perturb_rotation(poses: PoseState, body_id: str, axis: np.ndarray,
                       eps: float) -> PoseState:
    out = {bid: (t.copy() if bid == body_id else t) for bid, t in poses.items()}
    dq = quat_from_axis_angle(axis, eps)
    q  = quat_multiply(dq, out[body_id].rotation)
    out[body_id].rotation = quat_normalize(q)
    return out
