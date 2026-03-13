"""
Unit tests for GeometryEngine and core math3d.
Run with: python -m pytest tests/ -v
"""

import math
import numpy as np
import pytest

from src.core.math3d import (
    vec3, quat_identity, quat_from_axis_angle,
    quat_to_matrix3, quat_rotate, quat_normalize, Transform3D,
)
from src.core.primitives import LinePrimitive, CirclePrimitive
from src.engine.geometry_engine import GeometryEngine


# ---------------------------------------------------------------------------
# math3d tests
# ---------------------------------------------------------------------------

class TestMath3D:
    def test_identity_transform_is_no_op(self):
        t = Transform3D()
        p = vec3(1, 2, 3)
        np.testing.assert_allclose(t.apply(p), p, atol=1e-12)

    def test_translation_only(self):
        t = Transform3D(translation=vec3(1, 0, 0))
        np.testing.assert_allclose(t.apply(vec3(0, 0, 0)), vec3(1, 0, 0), atol=1e-12)

    def test_rotation_90_around_z(self):
        q = quat_from_axis_angle(vec3(0, 0, 1), math.pi / 2)
        t = Transform3D(rotation=q)
        result = t.apply(vec3(1, 0, 0))
        np.testing.assert_allclose(result, vec3(0, 1, 0), atol=1e-10)

    def test_round_trip_world_local(self):
        q = quat_from_axis_angle(vec3(1, 1, 0), math.radians(37))
        t = Transform3D(translation=vec3(3, -1, 2), rotation=q)
        p_local = vec3(1, 2, 3)
        p_world = t.apply(p_local)
        p_back  = t.inverse_apply(p_world)
        np.testing.assert_allclose(p_back, p_local, atol=1e-10)

    def test_quat_normalize(self):
        q = np.array([2.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(quat_normalize(q), quat_identity(), atol=1e-12)

    def test_to_gl_matrix_shape(self):
        t = Transform3D()
        m = t.to_gl_matrix()
        assert m.shape == (16,)
        assert m.dtype == np.float32


# ---------------------------------------------------------------------------
# GeometryEngine tests
# ---------------------------------------------------------------------------

class TestGeometryEngine:
    def setup_method(self):
        self.engine = GeometryEngine()

    def test_ground_body_created_on_init(self):
        bodies = self.engine.get_bodies()
        assert any(b.is_ground for b in bodies)

    def test_create_body(self):
        b = self.engine.create_body("Link1")
        assert b.name == "Link1"
        assert not b.is_ground
        assert b in self.engine.get_bodies()

    def test_remove_body(self):
        b = self.engine.create_body("Temp")
        assert self.engine.remove_body(b.id)
        assert b not in self.engine.get_bodies()

    def test_cannot_remove_ground(self):
        ground = self.engine.scene.get_ground()
        assert not self.engine.remove_body(ground.id)

    def test_add_primitive(self):
        b = self.engine.create_body("B")
        line = LinePrimitive(color=(1,0,0), start=vec3(0,0,0), end=vec3(1,0,0))
        result = self.engine.add_primitive(b.id, line)
        assert result is line
        assert line in b.primitives

    def test_world_point_identity_transform(self):
        b = self.engine.create_body("B")
        p_local = vec3(1, 2, 3)
        p_world = self.engine.get_world_point(b.id, p_local)
        np.testing.assert_allclose(p_world, p_local, atol=1e-12)

    def test_world_point_with_translation(self):
        b = self.engine.create_body("B")
        self.engine.set_frame(b.id, Transform3D(translation=vec3(5, 0, 0)))
        p_world = self.engine.get_world_point(b.id, vec3(0, 0, 0))
        np.testing.assert_allclose(p_world, vec3(5, 0, 0), atol=1e-12)

    def test_set_frame_rejected_for_ground(self):
        ground = self.engine.scene.get_ground()
        ok = self.engine.set_frame(ground.id, Transform3D(translation=vec3(99, 0, 0)))
        assert not ok
        # Ground should still be at origin
        p = self.engine.get_world_point(ground.id, vec3(0, 0, 0))
        np.testing.assert_allclose(p, vec3(0, 0, 0), atol=1e-12)

    def test_body_color_palette_cycles(self):
        colors = set()
        for i in range(20):
            b = self.engine.create_body(f"B{i}")
            colors.add(b.color)
        assert len(colors) > 1

    def test_unknown_body_id_returns_none(self):
        assert self.engine.get_world_point("nonexistent-id", vec3()) is None
        assert self.engine.get_frame("nonexistent-id") is None
