"""
3D OpenGL viewport widget (PySide6 + PyOpenGL legacy immediate mode).
Handles camera orbit/pan/zoom and draws the scene.
"""

from __future__ import annotations
import math
import numpy as np

from PySide6.QtCore import Qt, QPoint
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtGui import QMouseEvent, QWheelEvent, QKeyEvent, QPainter, QColor, QFont

from OpenGL.GL import *
from OpenGL.GLU import gluPerspective, gluLookAt

from .camera import Camera
from ..core.scene import Scene
from ..core.math3d import perp_basis
from ..core.primitives import (
    PrimitiveType, LinePrimitive, CirclePrimitive, ArcPrimitive,
    PointPrimitive, PlanePrimitive, BoxPrimitive, CylinderPrimitive,
)
from ..core.joint import JointType


_GRID_COLOR_MINOR = (0.22, 0.22, 0.25)
_GRID_COLOR_MAJOR = (0.32, 0.32, 0.36)
_AXIS_COLORS      = [(1.0, 0.25, 0.25), (0.25, 1.0, 0.35), (0.25, 0.55, 1.0)]
_BG_COLOR         = (0.13, 0.13, 0.16, 1.0)


_PICK_ANGULAR_FRAC = 0.06   # pick body if within 6% of distance from camera
_HOVER_COLOR       = (1.0, 1.0, 0.3)


def _residual_color(res: float) -> tuple[float, float, float]:
    """Green → yellow → red based on constraint residual magnitude."""
    if res < 1e-3:
        return (0.2, 1.0, 0.3)   # satisfied — green
    if res < 0.05:
        return (1.0, 0.75, 0.1)  # marginal — yellow
    return (1.0, 0.25, 0.25)     # violated — red


class Viewport(QOpenGLWidget):
    def __init__(self, scene: Scene, parent=None):
        super().__init__(parent)
        self.scene      = scene
        self.camera     = Camera()
        self.k_solver   = None        # set by MainWindow after construction
        self._mouse_last: QPoint | None = None
        self._mouse_btn: Qt.MouseButton = Qt.MouseButton.NoButton
        self.show_grid  = True
        self._hovered_body_id: str | None = None
        self._drag_session = None     # DragSession | None
        self.on_drag_start  = None    # callable() | None — called once when drag begins
        self.on_drag_update = None    # callable(SolveResult) | None — set by MainWindow
        self._label_font = QFont("monospace", 9)
        self.setMouseTracking(True)   # needed for hover
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    # ------------------------------------------------------------------
    # QOpenGLWidget overrides
    # ------------------------------------------------------------------

    def initializeGL(self):
        glClearColor(*_BG_COLOR)
        glEnable(GL_DEPTH_TEST)
        glDepthFunc(GL_LEQUAL)
        glEnable(GL_LINE_SMOOTH)
        glHint(GL_LINE_SMOOTH_HINT, GL_NICEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glLineWidth(1.5)
        glPointSize(6.0)

    def resizeGL(self, w: int, h: int):
        if h == 0:
            h = 1
        glViewport(0, 0, w, h)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(self.camera.fov, w / h, self.camera.near, self.camera.far)
        glMatrixMode(GL_MODELVIEW)

    def paintGL(self):
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()

        eye = self.camera.get_eye()
        tgt = self.camera.target
        up  = self.camera.get_up()
        gluLookAt(eye[0], eye[1], eye[2],
                  tgt[0], tgt[1], tgt[2],
                  up[0],  up[1],  up[2])

        if self.show_grid:
            self._draw_grid()
        self._draw_axes()
        self._draw_scene()
        self._draw_joints()

    def paintEvent(self, event):
        """Draw OpenGL scene first, then overlay 2D labels via QPainter."""
        super().paintEvent(event)   # triggers paintGL
        painter = QPainter(self)
        painter.setFont(self._label_font)
        w, h = self.width(), self.height()
        for body in self.scene.bodies:
            if body.is_ground:
                continue
            sx, sy = self.camera.world_to_screen(body.frame.translation, w, h)
            if sx < 0:
                continue
            r, g, b = body.color
            painter.setPen(QColor(int(r*255), int(g*255), int(b*255)))
            painter.drawText(int(sx) + 8, int(sy) - 4, body.name)
        painter.end()

    # ------------------------------------------------------------------
    # Input events
    # ------------------------------------------------------------------

    def mousePressEvent(self, event: QMouseEvent):
        pos = event.position().toPoint()
        self._mouse_last = pos

        if event.button() == Qt.MouseButton.LeftButton and self.k_solver is not None:
            # Prefer anchor points over body centres
            pick = self._pick_anchor(pos.x(), pos.y())
            if pick is None:
                body_id = self._pick_body(pos.x(), pos.y())
                pick = (body_id, np.zeros(3)) if body_id is not None else None
            if pick is not None:
                body_id, local_pt = pick
                body = self.scene.get_body(body_id)
                eye, _ = self.camera.get_pick_ray(pos.x(), pos.y(),
                                                   self.width(), self.height())
                view_dir = self.camera.target - eye
                view_dir /= np.linalg.norm(view_dir)
                plane_origin = body.frame.apply(local_pt)
                if self.on_drag_start is not None:
                    self.on_drag_start()
                self._drag_session = self.k_solver.start_drag(
                    body_id=body_id,
                    local_point=local_pt,
                    plane_origin=plane_origin,
                    plane_normal=-view_dir,
                )
                return   # consume event — don't start orbit
        self._mouse_btn = event.button()

    def mouseMoveEvent(self, event: QMouseEvent):
        pos   = event.position().toPoint()
        btn   = event.buttons()
        shift = event.modifiers() & Qt.KeyboardModifier.ShiftModifier

        # --- Kinematic drag ---
        if self._drag_session is not None and btn & Qt.MouseButton.LeftButton:
            s = self._drag_session
            eye, ray = self.camera.get_pick_ray(pos.x(), pos.y(),
                                                 self.width(), self.height())
            world_target = self.camera.ray_plane_intersect(
                eye, ray, s.plane_origin, s.plane_normal)
            if world_target is not None:
                result = self.k_solver.update_drag(s, world_target)
                if self.on_drag_update is not None:
                    self.on_drag_update(result)
            self.update()
            return

        # --- Camera controls ---
        if self._mouse_last is not None:
            dx = pos.x() - self._mouse_last.x()
            dy = pos.y() - self._mouse_last.y()
            if btn & Qt.MouseButton.LeftButton and not shift:
                self.camera.orbit(-dx * 0.4, dy * 0.3)
                self.update()
            elif (btn & Qt.MouseButton.MiddleButton) or \
                 (btn & Qt.MouseButton.LeftButton and shift):
                self.camera.pan(dx, -dy, self.width(), self.height())
                self.update()

        # --- Hover picking (no button) ---
        if not btn:
            bid = self._pick_body(pos.x(), pos.y())
            if bid != self._hovered_body_id:
                self._hovered_body_id = bid
                self.update()

        self._mouse_last = pos

    def mouseReleaseEvent(self, event: QMouseEvent):
        if self._drag_session is not None and self.k_solver is not None:
            self.k_solver.end_drag(self._drag_session)
            self._drag_session = None
        self._mouse_last = None
        self._mouse_btn  = Qt.MouseButton.NoButton

    def wheelEvent(self, event: QWheelEvent):
        delta = event.angleDelta().y()
        factor = 0.85 if delta > 0 else 1.0 / 0.85
        self.camera.zoom(factor)
        self.update()

    def keyPressEvent(self, event: QKeyEvent):
        key = event.key()
        if key == Qt.Key.Key_R:
            self.camera.reset()
        elif key == Qt.Key.Key_G:
            self.show_grid = not self.show_grid
        elif key == Qt.Key.Key_X:
            self.camera.azimuth, self.camera.elevation = 90.0, 0.0
        elif key == Qt.Key.Key_Y:
            self.camera.azimuth, self.camera.elevation = 0.0, 0.0
        elif key == Qt.Key.Key_Z:
            self.camera.azimuth, self.camera.elevation = 45.0, 89.0
        elif key == Qt.Key.Key_F:
            self._fit_all()
        self.update()

    # ------------------------------------------------------------------
    # Drawing helpers
    # ------------------------------------------------------------------

    def _draw_grid(self, extent: int = 10, step: float = 1.0):
        glBegin(GL_LINES)
        for i in range(-extent, extent + 1):
            major = (i % 5 == 0)
            glColor3f(*(_GRID_COLOR_MAJOR if major else _GRID_COLOR_MINOR))
            x = i * step
            glVertex3f(x, -extent * step, 0.0)
            glVertex3f(x,  extent * step, 0.0)
            glVertex3f(-extent * step, x, 0.0)
            glVertex3f( extent * step, x, 0.0)
        glEnd()

    def _draw_axes(self, length: float = 1.5):
        axes = [(1,0,0), (0,1,0), (0,0,1)]
        labels = ['X', 'Y', 'Z']
        glLineWidth(2.5)
        glBegin(GL_LINES)
        for axis, color in zip(axes, _AXIS_COLORS):
            glColor3f(*color)
            glVertex3f(0, 0, 0)
            glVertex3f(*(a * length for a in axis))
        glEnd()
        glLineWidth(1.5)

    def _draw_scene(self):
        for body in self.scene.bodies:
            glPushMatrix()
            glMultMatrixf(body.frame.to_gl_matrix())
            hovered = (body.id == self._hovered_body_id)
            dragged = (self._drag_session is not None and
                       self._drag_session.body_id == body.id)
            r, g, b = _HOVER_COLOR if (hovered or dragged) else body.color
            for prim in body.primitives:
                glColor3f(r, g, b)
                self._draw_primitive(prim)
            # Origin marker — brighter when hovered
            if hovered or dragged:
                glColor3f(*_HOVER_COLOR)
                self._draw_point_marker(np.zeros(3), size=0.14)
            else:
                glColor3f(r * 0.6, g * 0.6, b * 0.6)
                self._draw_point_marker(np.zeros(3), size=0.08)
            glPopMatrix()

    # ------------------------------------------------------------------
    # Picking
    # ------------------------------------------------------------------

    def _pick_anchor(self, mouse_x: float, mouse_y: float,
                     screen_thresh: float = 14.0) -> tuple[str, np.ndarray] | None:
        """Return (body_id, local_point) for the nearest joint anchor within screen_thresh pixels."""
        w, h = self.width(), self.height()
        best = None
        best_dist = screen_thresh
        for joint in self.scene.joints:
            for bid, local_pt in [
                (joint.body_a, joint.anchor_a),
                (joint.body_b, joint.anchor_b),
            ]:
                body = self.scene.get_body(bid)
                if body is None or body.is_ground:
                    continue
                world_pt = body.frame.apply(local_pt)
                sx, sy = self.camera.world_to_screen(world_pt, w, h)
                if sx < 0:
                    continue
                d = math.hypot(mouse_x - sx, mouse_y - sy)
                if d < best_dist:
                    best_dist = d
                    best = (bid, local_pt.copy())
        return best

    def _pick_body(self, mouse_x: float, mouse_y: float) -> str | None:
        """Return the id of the non-ground body closest to the mouse ray, or None."""
        if not self.scene.bodies:
            return None
        eye, ray = self.camera.get_pick_ray(mouse_x, mouse_y,
                                             self.width(), self.height())
        best_id   = None
        best_dist = float('inf')
        for body in self.scene.bodies:
            if body.is_ground:
                continue
            p = body.frame.translation
            v = p - eye
            t = float(np.dot(v, ray))
            if t < 0:
                continue
            closest = eye + t * ray
            dist    = float(np.linalg.norm(p - closest))
            depth   = float(np.linalg.norm(p - eye))
            thresh  = _PICK_ANGULAR_FRAC * depth
            if dist < thresh and dist < best_dist:
                best_dist = dist
                best_id   = body.id
        return best_id

    def _draw_primitive(self, prim):
        t = prim.ptype
        if t == PrimitiveType.LINE:
            self._draw_line(prim)
        elif t == PrimitiveType.CIRCLE:
            self._draw_circle(prim.center, prim.radius, prim.normal)
        elif t == PrimitiveType.ARC:
            self._draw_arc(prim)
        elif t == PrimitiveType.POINT:
            self._draw_point_marker(prim.position, size=0.06)
        elif t == PrimitiveType.PLANE:
            self._draw_plane(prim)
        elif t == PrimitiveType.BOX:
            self._draw_box(prim.half_extents)
        elif t == PrimitiveType.CYLINDER:
            self._draw_cylinder(prim)

    def _draw_line(self, prim: LinePrimitive):
        glBegin(GL_LINES)
        glVertex3f(*prim.start)
        glVertex3f(*prim.end)
        glEnd()

    def _draw_circle(self, center, radius, normal, segments: int = 64):
        u, v = perp_basis(np.asarray(normal, dtype=float))
        glBegin(GL_LINE_LOOP)
        for i in range(segments):
            a = 2 * math.pi * i / segments
            p = center + radius * (math.cos(a) * u + math.sin(a) * v)
            glVertex3f(*p)
        glEnd()

    def _draw_arc(self, prim: ArcPrimitive):
        u, v = perp_basis(np.asarray(prim.normal, dtype=float))
        segments = max(3, int(64 * abs(prim.end_angle - prim.start_angle) / (2 * math.pi)))
        glBegin(GL_LINE_STRIP)
        for i in range(segments + 1):
            t = i / segments
            a = prim.start_angle + t * (prim.end_angle - prim.start_angle)
            p = prim.center + prim.radius * (math.cos(a) * u + math.sin(a) * v)
            glVertex3f(*p)
        glEnd()

    def _draw_plane(self, prim: PlanePrimitive):
        u, v = perp_basis(np.asarray(prim.normal, dtype=float))
        s = prim.half_size
        corners = [
            prim.origin + s * u + s * v,
            prim.origin - s * u + s * v,
            prim.origin - s * u - s * v,
            prim.origin + s * u - s * v,
        ]
        glBegin(GL_LINE_LOOP)
        for c in corners:
            glVertex3f(*c)
        glEnd()

    def _draw_box(self, he):
        x, y, z = he
        verts = [
            [-x, -y, -z], [ x, -y, -z], [ x,  y, -z], [-x,  y, -z],
            [-x, -y,  z], [ x, -y,  z], [ x,  y,  z], [-x,  y,  z],
        ]
        edges = [
            (0,1),(1,2),(2,3),(3,0),  # bottom
            (4,5),(5,6),(6,7),(7,4),  # top
            (0,4),(1,5),(2,6),(3,7),  # verticals
        ]
        glBegin(GL_LINES)
        for a, b in edges:
            glVertex3f(*verts[a])
            glVertex3f(*verts[b])
        glEnd()

    def _draw_cylinder(self, prim: CylinderPrimitive, segments: int = 32):
        ax = np.asarray(prim.axis, dtype=float)
        ax /= np.linalg.norm(ax)
        u, v = perp_basis(ax)
        half = ax * prim.height / 2
        r = prim.radius
        glBegin(GL_LINE_LOOP)
        for i in range(segments):
            a = 2 * math.pi * i / segments
            p = -half + r * (math.cos(a) * u + math.sin(a) * v)
            glVertex3f(*p)
        glEnd()
        glBegin(GL_LINE_LOOP)
        for i in range(segments):
            a = 2 * math.pi * i / segments
            p = half + r * (math.cos(a) * u + math.sin(a) * v)
            glVertex3f(*p)
        glEnd()
        glBegin(GL_LINES)
        for i in range(0, segments, segments // 4):
            a = 2 * math.pi * i / segments
            d = r * (math.cos(a) * u + math.sin(a) * v)
            glVertex3f(*(-half + d))
            glVertex3f(*( half + d))
        glEnd()

    def _draw_point_marker(self, pos, size: float = 0.05):
        s = size
        glBegin(GL_LINES)
        glVertex3f(pos[0]-s, pos[1], pos[2]); glVertex3f(pos[0]+s, pos[1], pos[2])
        glVertex3f(pos[0], pos[1]-s, pos[2]); glVertex3f(pos[0], pos[1]+s, pos[2])
        glVertex3f(pos[0], pos[1], pos[2]-s); glVertex3f(pos[0], pos[1], pos[2]+s)
        glEnd()

    # ------------------------------------------------------------------
    # Joint drawing
    # ------------------------------------------------------------------

    def _draw_joints(self):
        from ..core.joint import JOINT_COLORS, JointType
        from ..core.math3d import quat_to_matrix3
        # Compute per-joint residuals if solver is available
        residuals = self._joint_residuals()
        glLineWidth(2.0)
        for ji, joint in enumerate(self.scene.joints):
            body_a = self.scene.get_body(joint.body_a)
            body_b = self.scene.get_body(joint.body_b)
            if body_a is None or body_b is None:
                continue
            p_a = body_a.frame.apply(joint.anchor_a)
            p_b = body_b.frame.apply(joint.anchor_b)
            # Choose color: residual overrides default joint color
            res = residuals[ji] if ji < len(residuals) else None
            if res is not None:
                color = _residual_color(res)
            else:
                color = JOINT_COLORS.get(joint.type, (1, 1, 1))
            glColor3f(*color)
            # Connection line
            glBegin(GL_LINES)
            glVertex3f(*p_a)
            glVertex3f(*p_b)
            glEnd()
            # Anchor markers
            s = 0.12
            for p in (p_a, p_b):
                self._draw_point_marker(p, size=s)
            # Axis arrow at anchor A (for joints with a meaningful axis)
            if joint.type in (JointType.REVOLUTE, JointType.PRISMATIC,
                               JointType.CYLINDRICAL, JointType.UNIVERSAL):
                R_a = quat_to_matrix3(body_a.frame.rotation)
                ax = R_a @ joint.axis_a
                ax = ax / (np.linalg.norm(ax) + 1e-12)
                tip = p_a + ax * 0.5
                glBegin(GL_LINES)
                glVertex3f(*p_a)
                glVertex3f(*tip)
                glEnd()
        glLineWidth(1.5)

    def _joint_residuals(self) -> list[float]:
        """Return per-joint constraint residual norms (empty list if no solver)."""
        if self.k_solver is None:
            return []
        try:
            from ..core.joint import JOINT_CONSTRAINTS
            csolver = self.k_solver._csolver
            poses = csolver.get_poses()
            phi = csolver.assemble_constraint_vector(poses)
            if phi.size == 0:
                return []
            residuals = []
            offset = 0
            for joint in self.scene.joints:
                nc = JOINT_CONSTRAINTS.get(joint.type, 0)
                chunk = phi[offset:offset + nc]
                residuals.append(float(np.linalg.norm(chunk)))
                offset += nc
            return residuals
        except Exception:
            return []

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def _fit_all(self):
        pts = [body.frame.translation.copy() for body in self.scene.bodies]
        if pts:
            center = np.mean(pts, axis=0)
            self.camera.fit(center, max(2.0, float(np.max([np.linalg.norm(p - center) for p in pts])) + 2))
