"""
Orbit camera for the 3D viewport.
Spherical coordinates (azimuth, elevation, distance) around a target point.
Convention: Z-up.
"""

from __future__ import annotations
import math
import numpy as np


class Camera:
    def __init__(self):
        self.target   = np.array([0.0, 0.0, 0.0])
        self.azimuth  = 45.0    # degrees, around Z axis
        self.elevation = 30.0  # degrees, above XY plane
        self.distance = 12.0
        self.fov      = 45.0   # vertical field of view in degrees
        self.near     = 0.05
        self.far      = 500.0

    # ------------------------------------------------------------------
    # Position
    # ------------------------------------------------------------------

    def get_eye(self) -> np.ndarray:
        az = np.radians(self.azimuth)
        el = np.radians(self.elevation)
        x = self.distance * np.cos(el) * np.sin(az)
        y = self.distance * np.cos(el) * np.cos(az)
        z = self.distance * np.sin(el)
        return self.target + np.array([x, y, z])

    def get_up(self) -> np.ndarray:
        """Up vector; flip if elevation is past the pole."""
        if 90 < abs(self.elevation) <= 270:
            return np.array([0.0, 0.0, -1.0])
        return np.array([0.0, 0.0, 1.0])

    # ------------------------------------------------------------------
    # Interaction helpers
    # ------------------------------------------------------------------

    def orbit(self, delta_az: float, delta_el: float):
        self.azimuth   = (self.azimuth + delta_az) % 360.0
        self.elevation = float(np.clip(self.elevation + delta_el, -89.0, 89.0))

    def pan(self, delta_x: float, delta_y: float, viewport_width: int, viewport_height: int):
        """Pan in the camera's XY plane. delta_x/y in pixels."""
        eye = self.get_eye()
        forward = self.target - eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, self.get_up())
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)

        # Scale factor: how many world units per pixel
        scale = 2.0 * self.distance * np.tan(np.radians(self.fov / 2)) / viewport_height
        self.target -= (right * delta_x + up * delta_y) * scale

    def zoom(self, factor: float):
        """Zoom by multiplying distance. factor > 1 zooms out."""
        self.distance = float(np.clip(self.distance * factor, 0.1, 1000.0))

    def fit(self, center: np.ndarray, radius: float):
        """Frame a sphere."""
        self.target = center.copy()
        self.distance = max(radius / np.sin(np.radians(self.fov / 2)) * 1.2, 0.5)

    def reset(self):
        self.__init__()

    # ------------------------------------------------------------------
    # Ray casting
    # ------------------------------------------------------------------

    def get_pick_ray(self, mouse_x: float, mouse_y: float,
                     viewport_w: int, viewport_h: int) -> tuple:
        """Return (eye: ndarray, direction: ndarray) for a mouse-pixel ray."""
        fov_rad = math.radians(self.fov)
        aspect  = viewport_w / max(viewport_h, 1)
        ndc_x   = (2.0 * mouse_x / viewport_w) - 1.0
        ndc_y   = 1.0 - (2.0 * mouse_y / viewport_h)

        eye     = self.get_eye()
        forward = self.target - eye
        forward = forward / np.linalg.norm(forward)
        right   = np.cross(forward, self.get_up())
        right   = right / np.linalg.norm(right)
        up_cam  = np.cross(right, forward)

        half_h  = math.tan(fov_rad / 2)
        half_w  = half_h * aspect
        direction = forward + ndc_x * half_w * right + ndc_y * half_h * up_cam
        direction = direction / np.linalg.norm(direction)
        return eye, direction

    def world_to_screen(self, world_pos: np.ndarray,
                        viewport_w: int, viewport_h: int) -> tuple[float, float]:
        """Project a world position to screen pixels. Returns (-1, -1) if behind camera."""
        eye = self.get_eye()
        forward = self.target - eye
        forward = forward / np.linalg.norm(forward)
        right = np.cross(forward, self.get_up())
        right = right / np.linalg.norm(right)
        up_cam = np.cross(right, forward)

        v = world_pos - eye
        depth = float(np.dot(v, forward))
        if depth <= 0:
            return (-1.0, -1.0)

        fov_rad = math.radians(self.fov)
        half_h = math.tan(fov_rad / 2)
        half_w = half_h * (viewport_w / max(viewport_h, 1))

        ndc_x = float(np.dot(v, right))   / (depth * half_w)
        ndc_y = float(np.dot(v, up_cam))  / (depth * half_h)

        sx = (ndc_x + 1.0) * 0.5 * viewport_w
        sy = (1.0 - ndc_y) * 0.5 * viewport_h
        return (sx, sy)

    def ray_plane_intersect(self, ray_origin: np.ndarray, ray_dir: np.ndarray,
                            plane_origin: np.ndarray, plane_normal: np.ndarray
                            ) -> np.ndarray | None:
        """Intersect a ray with a plane. Returns world point or None if parallel."""
        denom = float(np.dot(ray_dir, plane_normal))
        if abs(denom) < 1e-8:
            return None
        t = float(np.dot(plane_origin - ray_origin, plane_normal)) / denom
        if t < 0:
            return None
        return ray_origin + t * ray_dir
