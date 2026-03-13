"""
Tests for JointLibrary, ConstraintSolver and DOF analysis.
Run with:  python3 -m pytest tests/ -v
"""

import math
import numpy as np
import pytest

from src.core.math3d import (
    vec3, quat_identity, quat_from_axis_angle, Transform3D,
)
from src.core.joint import Joint, JointType, JOINT_CONSTRAINTS
from src.engine.geometry_engine import GeometryEngine
from src.engine.joint_library import get_constraint_equations
from src.engine.constraint_solver import ConstraintSolver


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_engine_with_n_bodies(n: int) -> GeometryEngine:
    """Engine with ground + n free bodies, each offset along X."""
    engine = GeometryEngine()
    for i in range(n):
        b = engine.create_body(f"B{i}")
        b.frame.translation = vec3((i + 1) * 2.0, 0, 0)
    return engine


# ---------------------------------------------------------------------------
# Joint Library — constraint equation counts
# ---------------------------------------------------------------------------

class TestConstraintEquationCounts:
    @pytest.mark.parametrize("jtype,expected", list(JOINT_CONSTRAINTS.items()))
    def test_equation_count_matches_catalogue(self, jtype, expected):
        engine = make_engine_with_n_bodies(1)
        bodies = engine.get_bodies()
        ground = engine.scene.get_ground()
        free   = [b for b in bodies if not b.is_ground][0]

        joint = Joint(
            type=jtype,
            body_a=ground.id,
            body_b=free.id,
            anchor_a=vec3(0, 0, 0),
            anchor_b=vec3(0, 0, 0),
            axis_a=vec3(0, 0, 1),
            axis_b=vec3(0, 0, 1),
        )
        eqs = get_constraint_equations(joint)
        assert len(eqs) == expected, f"{jtype}: got {len(eqs)}, expected {expected}"


# ---------------------------------------------------------------------------
# Spherical joint — constraint values at assembled configuration
# ---------------------------------------------------------------------------

class TestSphericalConstraints:
    def _make(self, offset=(0, 0, 0)):
        engine = make_engine_with_n_bodies(1)
        ground = engine.scene.get_ground()
        free   = [b for b in engine.get_bodies() if not b.is_ground][0]
        free.frame.translation = vec3(*offset)
        joint = Joint(
            type=JointType.SPHERICAL,
            body_a=ground.id, body_b=free.id,
            anchor_a=vec3(*offset),   # world = (offset)
            anchor_b=vec3(0, 0, 0),   # local origin of free body
        )
        eqs = get_constraint_equations(joint)
        poses = {b.id: b.frame for b in engine.get_bodies()}
        return [eq(poses) for eq in eqs]

    def test_satisfied_when_anchors_coincide(self):
        vals = self._make(offset=(3, 1, 2))
        np.testing.assert_allclose(vals, [0, 0, 0], atol=1e-10)

    def test_nonzero_when_anchors_apart(self):
        engine = make_engine_with_n_bodies(1)
        ground = engine.scene.get_ground()
        free   = [b for b in engine.get_bodies() if not b.is_ground][0]
        free.frame.translation = vec3(5, 0, 0)
        joint = Joint(
            type=JointType.SPHERICAL,
            body_a=ground.id, body_b=free.id,
            anchor_a=vec3(0, 0, 0),
            anchor_b=vec3(0, 0, 0),
        )
        eqs = get_constraint_equations(joint)
        poses = {b.id: b.frame for b in engine.get_bodies()}
        vals = [eq(poses) for eq in eqs]
        assert abs(vals[0]) > 1.0


# ---------------------------------------------------------------------------
# Revolute joint axis alignment
# ---------------------------------------------------------------------------

class TestRevoluteAxisAlignment:
    def test_axis_satisfied_when_axes_parallel(self):
        engine = make_engine_with_n_bodies(1)
        ground = engine.scene.get_ground()
        free   = [b for b in engine.get_bodies() if not b.is_ground][0]
        free.frame.translation = vec3(0, 0, 0)

        joint = Joint(
            type=JointType.REVOLUTE,
            body_a=ground.id, body_b=free.id,
            anchor_a=vec3(0, 0, 0), anchor_b=vec3(0, 0, 0),
            axis_a=vec3(0, 0, 1),   axis_b=vec3(0, 0, 1),
        )
        eqs = get_constraint_equations(joint)
        poses = {b.id: b.frame for b in engine.get_bodies()}
        vals = [eq(poses) for eq in eqs]
        np.testing.assert_allclose(vals, [0]*5, atol=1e-10)

    def test_axis_violated_when_axes_perpendicular(self):
        engine = make_engine_with_n_bodies(1)
        ground = engine.scene.get_ground()
        free   = [b for b in engine.get_bodies() if not b.is_ground][0]
        free.frame.translation = vec3(0, 0, 0)

        joint = Joint(
            type=JointType.REVOLUTE,
            body_a=ground.id, body_b=free.id,
            anchor_a=vec3(0, 0, 0), anchor_b=vec3(0, 0, 0),
            axis_a=vec3(0, 0, 1),   axis_b=vec3(1, 0, 0),   # perpendicular
        )
        eqs = get_constraint_equations(joint)
        poses = {b.id: b.frame for b in engine.get_bodies()}
        # Axis-alignment equations (indices 3 and 4) should be non-zero
        val3 = eqs[3](poses)
        val4 = eqs[4](poses)
        assert abs(val3) > 0.5 or abs(val4) > 0.5


# ---------------------------------------------------------------------------
# DOF analysis — Grübler formula
# ---------------------------------------------------------------------------

class TestDOFAnalysis:
    def test_single_free_body_no_joints(self):
        engine = make_engine_with_n_bodies(1)
        solver = ConstraintSolver(engine)
        dof = solver.compute_dof()
        # 2 bodies (ground + 1), 0 joints: M = 6*(2-1) - 0 = 6
        assert dof.mobility == 6

    def test_spherical_joint_ground_to_body(self):
        engine = make_engine_with_n_bodies(1)
        ground = engine.scene.get_ground()
        free   = [b for b in engine.get_bodies() if not b.is_ground][0]
        engine.create_joint(
            JointType.SPHERICAL, ground.id, free.id,
            anchor_a=vec3(), anchor_b=vec3(),
        )
        solver = ConstraintSolver(engine)
        dof = solver.compute_dof()
        # M = 6*(2-1) - 3 = 3
        assert dof.mobility == 3

    def test_revolute_joint_ground_to_body(self):
        engine = make_engine_with_n_bodies(1)
        ground = engine.scene.get_ground()
        free   = [b for b in engine.get_bodies() if not b.is_ground][0]
        engine.create_joint(
            JointType.REVOLUTE, ground.id, free.id,
            anchor_a=vec3(), anchor_b=vec3(),
            axis_a=vec3(0, 0, 1), axis_b=vec3(0, 0, 1),
        )
        solver = ConstraintSolver(engine)
        dof = solver.compute_dof()
        # M = 6*(2-1) - 5 = 1
        assert dof.mobility == 1

    def test_four_bar_linkage_mobility(self):
        """
        4-bar linkage (planar) modelled with 4 revolute joints:
        ground — crank — coupler — rocker — ground
        Planar Grübler: M = 3(n-1) - 2j1 = 3*(4-1) - 2*4 = 1
        But in 3D Grübler with revolute (5 constraints each):
        M = 6*(4-1) - 4*5 = 18 - 20 = -2  (over-constrained in 3D)
        """
        engine = make_engine_with_n_bodies(3)
        bodies = engine.get_bodies()
        ground  = engine.scene.get_ground()
        free    = [b for b in bodies if not b.is_ground]
        crank, coupler, rocker = free

        for a, b in [(ground, crank), (crank, coupler), (coupler, rocker), (rocker, ground)]:
            engine.create_joint(
                JointType.REVOLUTE, a.id, b.id,
                anchor_a=vec3(0, 0, 0), anchor_b=vec3(0, 0, 0),
                axis_a=vec3(0, 0, 1), axis_b=vec3(0, 0, 1),
            )
        solver = ConstraintSolver(engine)
        dof = solver.compute_dof()
        assert dof.mobility == -2   # expected: over-constrained in 3D


# ---------------------------------------------------------------------------
# Jacobian shape and finite-difference sanity
# ---------------------------------------------------------------------------

class TestJacobian:
    def test_jacobian_shape(self):
        engine = make_engine_with_n_bodies(2)
        ground = engine.scene.get_ground()
        bodies = [b for b in engine.get_bodies() if not b.is_ground]

        engine.create_joint(
            JointType.SPHERICAL, ground.id, bodies[0].id,
            anchor_a=vec3(), anchor_b=vec3(),
        )
        engine.create_joint(
            JointType.REVOLUTE, bodies[0].id, bodies[1].id,
            anchor_a=vec3(), anchor_b=vec3(),
            axis_a=vec3(0, 0, 1), axis_b=vec3(0, 0, 1),
        )
        solver = ConstraintSolver(engine)
        poses  = solver.get_poses()
        J = solver.assemble_jacobian(poses)
        # m = 3 + 5 = 8 constraints, 6*2 = 12 columns
        assert J.shape == (8, 12)

    def test_jacobian_nonzero_near_constraints(self):
        engine = make_engine_with_n_bodies(1)
        ground = engine.scene.get_ground()
        free   = [b for b in engine.get_bodies() if not b.is_ground][0]
        engine.create_joint(
            JointType.REVOLUTE, ground.id, free.id,
            anchor_a=vec3(), anchor_b=vec3(),
            axis_a=vec3(0, 0, 1), axis_b=vec3(0, 0, 1),
        )
        solver = ConstraintSolver(engine)
        poses  = solver.get_poses()
        J = solver.assemble_jacobian(poses)
        # Jacobian should not be all-zero
        assert np.any(np.abs(J) > 1e-8)


# ---------------------------------------------------------------------------
# Consistency check
# ---------------------------------------------------------------------------

class TestConsistency:
    def test_fully_constrained_body(self):
        engine = make_engine_with_n_bodies(1)
        ground = engine.scene.get_ground()
        free   = [b for b in engine.get_bodies() if not b.is_ground][0]
        free.frame.translation = vec3(0, 0, 0)

        # Revolute + planar together = 5+3 = 8 constraints on 6 DOF → M=-2
        for jt in [JointType.REVOLUTE, JointType.SPHERICAL]:
            engine.create_joint(
                jt, ground.id, free.id,
                anchor_a=vec3(), anchor_b=vec3(),
                axis_a=vec3(0, 0, 1), axis_b=vec3(0, 0, 1),
            )
        report = ConstraintSolver(engine).check_consistency()
        assert report.status == 'OVERCONSTRAINED'

    def test_unconstrained_reports_underconstrained(self):
        engine = make_engine_with_n_bodies(1)
        report = ConstraintSolver(engine).check_consistency()
        assert report.status == 'UNDERCONSTRAINED'
