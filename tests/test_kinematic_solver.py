"""
Tests for the KinematicSolver (Phase 4).
All tests run headless — no Qt / OpenGL required.
"""

import math
import numpy as np
import pytest

from src.core.math3d import vec3, quat_from_axis_angle, Transform3D
from src.core.joint import JointType
from src.engine.geometry_engine import GeometryEngine
from src.engine.constraint_solver import ConstraintSolver
from src.engine.kinematic_solver import KinematicSolver, _make_driving_eqs, _assemble_phi


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_solver(n_free: int = 1) -> tuple[GeometryEngine, ConstraintSolver, KinematicSolver]:
    engine = GeometryEngine()
    for i in range(n_free):
        b = engine.create_body(f"B{i}")
        b.frame.translation = vec3(float(i + 1), 0, 0)
    c_solver = ConstraintSolver(engine)
    k_solver = KinematicSolver(engine, c_solver)
    return engine, c_solver, k_solver


# ---------------------------------------------------------------------------
# Driving constraint equations
# ---------------------------------------------------------------------------

class TestDrivingConstraints:
    def test_satisfied_when_at_target(self):
        engine, _, _ = make_solver(1)
        free = [b for b in engine.get_bodies() if not b.is_ground][0]
        target = free.frame.translation.copy()  # body is already at target
        eqs = _make_driving_eqs(free.id, vec3(0, 0, 0), target)
        poses = {b.id: b.frame for b in engine.get_bodies()}
        for eq in eqs:
            assert abs(eq(poses)) < 1e-10

    def test_nonzero_when_offset(self):
        engine, _, _ = make_solver(1)
        free = [b for b in engine.get_bodies() if not b.is_ground][0]
        target = vec3(99, 0, 0)   # far from body
        eqs = _make_driving_eqs(free.id, vec3(0, 0, 0), target)
        poses = {b.id: b.frame for b in engine.get_bodies()}
        assert abs(eqs[0](poses)) > 1.0


# ---------------------------------------------------------------------------
# Free body drag (no joints)
# ---------------------------------------------------------------------------

class TestFreeDrag:
    def test_drag_moves_body_to_target(self):
        engine, c_solver, k_solver = make_solver(1)
        free = [b for b in engine.get_bodies() if not b.is_ground][0]

        target = vec3(5.0, 3.0, 1.0)
        session = k_solver.start_drag(
            body_id=free.id,
            local_point=vec3(0, 0, 0),
            plane_origin=free.frame.translation.copy(),
            plane_normal=vec3(0, 0, 1),
        )
        result = k_solver.update_drag(session, target)

        np.testing.assert_allclose(
            free.frame.translation, target, atol=1e-4,
            err_msg=f"Body did not reach target (residual={result.residual:.2e})"
        )

    def test_drag_converges(self):
        engine, c_solver, k_solver = make_solver(1)
        free = [b for b in engine.get_bodies() if not b.is_ground][0]
        session = k_solver.start_drag(free.id, vec3(), vec3(), vec3(0, 0, 1))
        result = k_solver.update_drag(session, vec3(3, 2, 1))
        assert result.converged


# ---------------------------------------------------------------------------
# Revolute joint: drag must respect rotation-only constraint
# ---------------------------------------------------------------------------

def _drag_to(k_solver, session, target, steps=40):
    """Simulate incremental drag (as the UI does, frame by frame)."""
    for _ in range(steps):
        k_solver.update_drag(session, target)


class TestRevoluteDrag:
    def _setup(self):
        engine = GeometryEngine()
        body = engine.create_body("Crank")
        body.frame.translation = vec3(0, 1, 0)  # 1 unit above origin
        engine.create_joint(
            JointType.REVOLUTE,
            engine.scene.get_ground().id,
            body.id,
            anchor_a=vec3(0, 0, 0),
            anchor_b=vec3(0, -1, 0),   # joint at body's bottom
            axis_a=vec3(0, 0, 1),
            axis_b=vec3(0, 0, 1),
        )
        c_solver = ConstraintSolver(engine)
        k_solver = KinematicSolver(engine, c_solver)
        return engine, body, k_solver

    def test_revolute_anchor_stays_at_ground_origin(self):
        engine, body, k_solver = self._setup()
        session = k_solver.start_drag(
            body.id, vec3(0, 0, 0),
            body.frame.translation.copy(), vec3(0, 0, 1)
        )
        # Incremental drag to target; anchor must stay at origin
        for target in [vec3(0.8, 0.2, 0), vec3(-0.6, 0.4, 0)]:
            _drag_to(k_solver, session, target)
            p_world = engine.get_world_point(body.id, vec3(0, -1, 0))
            np.testing.assert_allclose(p_world, vec3(0, 0, 0), atol=5e-3,
                err_msg=f"Revolute anchor moved: {p_world} (target={target})")

    def test_revolute_body_stays_at_unit_distance(self):
        """Body origin should remain ~1 unit from ground origin (arm length)."""
        engine, body, k_solver = self._setup()
        session = k_solver.start_drag(
            body.id, vec3(0, 0, 0),
            body.frame.translation.copy(), vec3(0, 0, 1)
        )
        for target in [vec3(0.7, 0.3, 0), vec3(-0.5, 0.5, 0)]:
            _drag_to(k_solver, session, target)
            dist = float(np.linalg.norm(body.frame.translation))
            assert abs(dist - 1.0) < 0.05, \
                f"Arm length changed: {dist:.4f} (target={target})"


# ---------------------------------------------------------------------------
# Spherical joint: 3 DOF rotation
# ---------------------------------------------------------------------------

class TestSphericalDrag:
    def test_spherical_anchor_stays_fixed(self):
        engine = GeometryEngine()
        body = engine.create_body("Ball")
        body.frame.translation = vec3(0, 2, 0)
        engine.create_joint(
            JointType.SPHERICAL,
            engine.scene.get_ground().id, body.id,
            anchor_a=vec3(0, 0, 0),
            anchor_b=vec3(0, -2, 0),
        )
        c_solver = ConstraintSolver(engine)
        k_solver = KinematicSolver(engine, c_solver)
        session = k_solver.start_drag(body.id, vec3(0, 0, 0),
                                       body.frame.translation.copy(), vec3(0, 0, 1))
        for target in [vec3(1.5, 0.5, 0), vec3(0, 1.5, 0.5)]:
            _drag_to(k_solver, session, target)
            p_world = engine.get_world_point(body.id, vec3(0, -2, 0))
            np.testing.assert_allclose(p_world, vec3(0, 0, 0), atol=0.1,
                err_msg=f"Spherical anchor moved: {p_world}")


# ---------------------------------------------------------------------------
# Assembly solve (no drag)
# ---------------------------------------------------------------------------

class TestAssembly:
    def test_assembly_converges_on_prismatic(self):
        engine = GeometryEngine()
        body = engine.create_body("Slider")
        body.frame.translation = vec3(3, 0.5, 0)   # slightly off-axis
        engine.create_joint(
            JointType.PRISMATIC,
            engine.scene.get_ground().id, body.id,
            anchor_a=vec3(0, 0, 0),
            anchor_b=vec3(0, 0, 0),
            axis_a=vec3(1, 0, 0),
            axis_b=vec3(1, 0, 0),
        )
        c_solver = ConstraintSolver(engine)
        k_solver = KinematicSolver(engine, c_solver)
        result = k_solver.solve_assembly()
        assert result.converged or result.residual < 0.01

    def test_no_free_bodies_returns_immediately(self):
        engine = GeometryEngine()   # ground only
        c_solver = ConstraintSolver(engine)
        k_solver = KinematicSolver(engine, c_solver)
        result = k_solver.solve_assembly()
        assert result.converged
        assert result.iterations == 0
