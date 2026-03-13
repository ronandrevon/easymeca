"""
Kinematic Solver — Phase 4

Drives mechanism motion via an incremental Newton-Raphson loop.

When the user drags a point on body B to world position p_target, we solve:

    Φ_full(q) = [ joint constraints  ]  = 0
                [ p_B_world - p_target]

using the pseudoinverse Δq = -pinv(J_full) · Φ_full, applied at each frame.

Pose parameterisation (per non-ground body):
  columns 0..2 : Δt   (world-frame translation increment)
  columns 3..5 : Δθ   (world-frame axis-angle rotation increment)

The ground body is always excluded (0 free DOF).
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..core.math3d import (
    Transform3D, quat_from_axis_angle, quat_multiply, quat_normalize, vec3,
)
from .constraint_solver import ConstraintSolver

if TYPE_CHECKING:
    from .geometry_engine import GeometryEngine

_EPS = 1e-7
_WORLD_AXES = [
    np.array([1.0, 0.0, 0.0]),
    np.array([0.0, 1.0, 0.0]),
    np.array([0.0, 0.0, 1.0]),
]

PoseState = dict[str, Transform3D]


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class DragSession:
    body_id: str
    local_point: np.ndarray   # point being dragged, in body's local frame
    plane_origin: np.ndarray  # world point to project mouse onto
    plane_normal: np.ndarray  # drag-plane normal (camera view direction)


@dataclass
class SolveResult:
    converged: bool
    iterations: int
    residual: float


# ---------------------------------------------------------------------------
# KinematicSolver
# ---------------------------------------------------------------------------

class KinematicSolver:
    MAX_ITER = 25
    TOL      = 1e-5
    MAX_STEP = 0.5      # max ||Δq|| per NR iteration
    COND_WARN = 1e8     # condition number threshold for singularity warning

    def __init__(self, engine: GeometryEngine, c_solver: ConstraintSolver):
        self._engine  = engine
        self._csolver = c_solver
        self.last_result: SolveResult = SolveResult(True, 0, 0.0)
        self.singular: bool = False

    # ------------------------------------------------------------------
    # Public drag API
    # ------------------------------------------------------------------

    def start_drag(self, body_id: str, local_point: np.ndarray,
                   plane_origin: np.ndarray, plane_normal: np.ndarray) -> DragSession:
        return DragSession(
            body_id=body_id,
            local_point=local_point.copy(),
            plane_origin=plane_origin.copy(),
            plane_normal=plane_normal.copy(),
        )

    def update_drag(self, session: DragSession, world_target: np.ndarray) -> SolveResult:
        result = self._solve(session.body_id, session.local_point, world_target)
        self.last_result = result
        return result

    def end_drag(self, _session: DragSession) -> None:
        self.singular = False

    # ------------------------------------------------------------------
    # Core solver  — nullspace / task-priority formulation
    #
    # Priority 1 (hard): satisfy joint constraints  Φ_joint(q) = 0
    # Priority 2 (soft): drag body_id's local_point toward world_target
    #
    # Each iteration:
    #   dq_c = -J_h^+ · Φ_h              (constraint correction, NR)
    #   dq_d = N · J_d^T · drag_dir       (drag in null space of J_h)
    #   dq   = dq_c + dq_d                (combined, clamped)
    # where N = I - J_h^+ · J_h is the null-space projector.
    # ------------------------------------------------------------------

    _DRAG_GAIN = 0.4   # proportion of drag error applied per iteration

    def _solve(self, body_id: str, local_point: np.ndarray,
               world_target: np.ndarray) -> SolveResult:
        free_bodies = [b for b in self._engine.get_bodies() if not b.is_ground]
        if not free_bodies:
            return SolveResult(True, 0, 0.0)

        poses = {b.id: b.frame.copy() for b in self._engine.get_bodies()}
        residual = float('inf')

        for it in range(self.MAX_ITER):
            # --- Joint constraint state ---
            phi_h = self._csolver.assemble_constraint_vector(poses)
            residual = float(np.linalg.norm(phi_h))
            p_world  = poses[body_id].apply(local_point)
            drag_err = world_target - p_world
            drag_d   = float(np.linalg.norm(drag_err))

            if residual < self.TOL and drag_d < 1e-3:
                break

            J_h    = self._csolver.assemble_jacobian(poses)   # (m, n_dof)
            n_dof  = J_h.shape[1] if J_h.size else 6 * len(free_bodies)

            # --- Constraint correction (priority 1) ---
            if residual > self.TOL and J_h.size:
                dq_c, _, _, _ = np.linalg.lstsq(J_h, -phi_h, rcond=None)
            else:
                dq_c = np.zeros(n_dof)

            # --- Drag in constraint null space (priority 2) ---
            if drag_d > 1e-4:
                J_d = _drag_jacobian(poses, body_id, local_point, free_bodies, n_dof)
                step = min(self._DRAG_GAIN, drag_d) * (drag_err / drag_d)

                if J_h.size:
                    J_h_pinv = np.linalg.pinv(J_h)
                    N = np.eye(n_dof) - J_h_pinv @ J_h
                    dq_d = N @ (J_d.T @ step)
                else:
                    dq_d = J_d.T @ step  # no constraints → free motion
            else:
                dq_d = np.zeros(n_dof)

            dq   = dq_c + dq_d
            norm = float(np.linalg.norm(dq))
            if norm > self.MAX_STEP:
                dq *= self.MAX_STEP / norm
            if norm < 1e-10:
                break

            poses = _apply_dq(poses, free_bodies, dq)

        # Singularity indicator
        J_final = self._csolver.assemble_jacobian(poses)
        self.singular = (J_final.size > 0 and
                         float(np.linalg.cond(J_final)) > self.COND_WARN)

        for body in free_bodies:
            self._engine.set_frame(body.id, poses[body.id])

        return SolveResult(residual < self.TOL, it + 1, residual)

    # ------------------------------------------------------------------
    # Convenience: solve without a drag (assembly / animation)
    # ------------------------------------------------------------------

    def solve_assembly(self) -> SolveResult:
        """Satisfy joint constraints starting from current configuration."""
        free_bodies = [b for b in self._engine.get_bodies() if not b.is_ground]
        if not free_bodies:
            return SolveResult(True, 0, 0.0)

        poses = {b.id: b.frame.copy() for b in self._engine.get_bodies()}
        residual = float('inf')
        it = 0
        for it in range(self.MAX_ITER):
            phi = self._csolver.assemble_constraint_vector(poses)
            residual = float(np.linalg.norm(phi))
            if residual < self.TOL:
                break

            J = self._csolver.assemble_jacobian(poses)
            if J.size == 0:
                break
            dq, _, _, _ = np.linalg.lstsq(J, -phi, rcond=None)
            norm = float(np.linalg.norm(dq))
            if norm > self.MAX_STEP:
                dq *= self.MAX_STEP / norm
            poses = _apply_dq(poses, free_bodies, dq)

        for body in free_bodies:
            self._engine.set_frame(body.id, poses[body.id])

        return SolveResult(residual < self.TOL, it + 1, residual)


# ---------------------------------------------------------------------------
# Module-level helpers (pure functions, no side effects)
# ---------------------------------------------------------------------------

def _make_driving_eqs(body_id: str, local_point: np.ndarray,
                      world_target: np.ndarray) -> list:
    """3 scalar functions used by tests to evaluate driving constraint residual."""
    eqs = []
    for i in range(3):
        def eq(poses: PoseState, _i=i) -> float:
            return float(poses[body_id].apply(local_point)[_i] - world_target[_i])
        eqs.append(eq)
    return eqs


def _assemble_phi(c_solver: ConstraintSolver, poses: PoseState, extra_eqs: list) -> np.ndarray:
    phi_j = c_solver.assemble_constraint_vector(poses)
    phi_d = np.array([eq(poses) for eq in extra_eqs], dtype=np.float64)
    return np.concatenate([phi_j, phi_d])


def _drag_jacobian(poses: PoseState, body_id: str, local_point: np.ndarray,
                   free_bodies: list, n_dof: int) -> np.ndarray:
    """Jacobian of dragged world-point w.r.t. generalised coordinates. Shape (3, n_dof)."""
    p0 = poses[body_id].apply(local_point)
    J  = np.zeros((3, n_dof))
    for bi, body in enumerate(free_bodies):
        if body.id != body_id:
            continue   # only the dragged body contributes
        col = 6 * bi
        for i in range(3):
            pp = _perturb_t(poses, body.id, i)
            J[:, col + i] = (pp[body_id].apply(local_point) - p0) / _EPS
        for i, axis in enumerate(_WORLD_AXES):
            pp = _perturb_r(poses, body.id, axis)
            J[:, col + 3 + i] = (pp[body_id].apply(local_point) - p0) / _EPS
    return J


def _apply_dq(poses: PoseState, free_bodies: list, dq: np.ndarray) -> PoseState:
    out = dict(poses)
    for bi, body in enumerate(free_bodies):
        t = out[body.id].copy()
        t.translation = t.translation + dq[6*bi : 6*bi+3]
        delta = dq[6*bi+3 : 6*bi+6]
        angle = float(np.linalg.norm(delta))
        if angle > 1e-10:
            dq_rot = quat_from_axis_angle(delta / angle, angle)
            t.rotation = quat_normalize(quat_multiply(dq_rot, t.rotation))
        out[body.id] = t
    return out


def _perturb_t(poses: PoseState, body_id: str, axis_idx: int) -> PoseState:
    out = {bid: (t.copy() if bid == body_id else t) for bid, t in poses.items()}
    out[body_id].translation[axis_idx] += _EPS
    return out


def _perturb_r(poses: PoseState, body_id: str, axis: np.ndarray) -> PoseState:
    out = {bid: (t.copy() if bid == body_id else t) for bid, t in poses.items()}
    dq = quat_from_axis_angle(axis, _EPS)
    out[body_id].rotation = quat_normalize(quat_multiply(dq, out[body_id].rotation))
    return out
