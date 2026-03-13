"""
3D math primitives: Vec3 helpers, Quaternion, Transform3D.
Convention: right-hand coordinate system, Z-up, quaternion [w, x, y, z].
"""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


# ---------------------------------------------------------------------------
# Vec3 factory (just a typed numpy shorthand)
# ---------------------------------------------------------------------------

def vec3(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> np.ndarray:
    return np.array([x, y, z], dtype=np.float64)


# ---------------------------------------------------------------------------
# Quaternion utilities  [w, x, y, z]
# ---------------------------------------------------------------------------

def quat_identity() -> np.ndarray:
    return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def quat_normalize(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q)
    return q / n if n > 1e-12 else quat_identity()


def quat_from_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Create quaternion from an axis (need not be unit) and angle in radians."""
    a = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(a)
    if n < 1e-12:
        return quat_identity()
    a = a / n
    s = np.sin(angle_rad / 2.0)
    return np.array([np.cos(angle_rad / 2.0), a[0]*s, a[1]*s, a[2]*s])


def quat_multiply(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Hamilton product p * q."""
    pw, px, py, pz = p
    qw, qx, qy, qz = q
    return np.array([
        pw*qw - px*qx - py*qy - pz*qz,
        pw*qx + px*qw + py*qz - pz*qy,
        pw*qy - px*qz + py*qw + pz*qx,
        pw*qz + px*qy - py*qx + pz*qw,
    ], dtype=np.float64)


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_to_matrix3(q: np.ndarray) -> np.ndarray:
    """Return 3×3 rotation matrix (row-major, numpy convention)."""
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - w*z),     2*(x*z + w*y)],
        [    2*(x*y + w*z), 1 - 2*(x*x + z*z),     2*(y*z - w*x)],
        [    2*(x*z - w*y),     2*(y*z + w*x), 1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector v by quaternion q."""
    return quat_to_matrix3(q) @ np.asarray(v, dtype=np.float64)


# ---------------------------------------------------------------------------
# Transform3D
# ---------------------------------------------------------------------------

@dataclass
class Transform3D:
    translation: np.ndarray = field(default_factory=lambda: vec3())
    rotation: np.ndarray = field(default_factory=quat_identity)

    def apply(self, local_point: np.ndarray) -> np.ndarray:
        """Local → world."""
        return quat_rotate(self.rotation, local_point) + self.translation

    def inverse_apply(self, world_point: np.ndarray) -> np.ndarray:
        """World → local."""
        q_inv = quat_conjugate(self.rotation)
        return quat_rotate(q_inv, np.asarray(world_point) - self.translation)

    def to_gl_matrix(self) -> np.ndarray:
        """4×4 float32 matrix in OpenGL column-major layout (for glMultMatrixf)."""
        m = np.eye(4, dtype=np.float32)
        m[:3, :3] = quat_to_matrix3(self.rotation).astype(np.float32)
        m[:3, 3] = self.translation.astype(np.float32)
        return m.T.flatten()   # column-major for OpenGL

    def copy(self) -> Transform3D:
        return Transform3D(
            translation=self.translation.copy(),
            rotation=self.rotation.copy(),
        )


IDENTITY = Transform3D()


# ---------------------------------------------------------------------------
# Geometry helpers (shared across engine and renderer)
# ---------------------------------------------------------------------------

def perp_basis(n: np.ndarray) -> tuple:
    """Return two orthonormal vectors (u, v) both perpendicular to n."""
    n = np.asarray(n, dtype=np.float64)
    n = n / np.linalg.norm(n)
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(ref, n)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    return u, v
