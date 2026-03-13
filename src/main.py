"""
EasyMeca entry point.
Sets up OpenGL compatibility profile, builds a 4-bar linkage demo, launches the window.
"""

import sys
import math

from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QSurfaceFormat

from .engine.geometry_engine import GeometryEngine
from .core.math3d import Transform3D, vec3, quat_from_axis_angle
from .core.primitives import LinePrimitive, CirclePrimitive, PointPrimitive, CylinderPrimitive
from .core.joint import JointType
from .ui.main_window import MainWindow


def _configure_opengl():
    """Request a legacy (compatibility) OpenGL 2.1 context with MSAA."""
    fmt = QSurfaceFormat()
    fmt.setRenderableType(QSurfaceFormat.RenderableType.OpenGL)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CompatibilityProfile)
    fmt.setVersion(2, 1)
    fmt.setDepthBufferSize(24)
    fmt.setSamples(4)
    QSurfaceFormat.setDefaultFormat(fmt)


def _build_4bar_demo(engine: GeometryEngine):
    """
    Analytically assembled 4-bar (crank-coupler-rocker) linkage.

    Ground pivots: A = (0,0,0)   D = (3,0,0)
    Link lengths:  crank=1.5  coupler=3.0  rocker=2.0
    Crank initial angle: -45° (tip in first quadrant).
    """
    ground = engine.scene.get_ground()

    # -- Link lengths and pivot positions ---------------------------------
    LA = 1.5    # crank length
    LB = 3.0    # coupler length
    LC = 2.0    # rocker length
    Ax, Ay = 0.0, 0.0   # ground-left pivot A
    Dx, Dy = 3.0, 0.0   # ground-right pivot D

    # Ground geometry: baseline + pivot markers
    engine.add_primitive(ground.id, LinePrimitive(color=ground.color,
        start=vec3(-0.4, 0, 0), end=vec3(3.4, 0, 0)))
    engine.add_primitive(ground.id, PointPrimitive(color=(0.9, 0.9, 0.9),
        position=vec3(Ax, Ay, 0)))
    engine.add_primitive(ground.id, PointPrimitive(color=(0.9, 0.9, 0.9),
        position=vec3(Dx, Dy, 0)))

    # -- Compute body positions ------------------------------------------
    # Crank body frame at A, rotated so its +Y axis (length LA) points to B.
    # Rz(alpha) * (0, LA, 0) = (-LA*sin(alpha), LA*cos(alpha), 0) = B - A
    crank_alpha = math.radians(-45.0)
    Bx = Ax - math.sin(crank_alpha) * LA   # ≈ 1.0607
    By = Ay + math.cos(crank_alpha) * LA   # ≈ 1.0607

    # Circle-circle intersection: find C at |BC|=LB, |DC|=LC
    dx, dy = Dx - Bx, Dy - By
    d = math.hypot(dx, dy)
    a = (LB * LB - LC * LC + d * d) / (2.0 * d)
    h = math.sqrt(max(0.0, LB * LB - a * a))
    # Take the branch that puts C above the BD line (positive Z cross product)
    Cx = (Bx + a * dx / d) + h * (-dy) / d
    Cy = (By + a * dy / d) + h * dx / d

    # Coupler body frame at B; +Y points toward C.
    # Rz(coupler_alpha) * (0,1,0) = (-sin(coupler_alpha), cos(coupler_alpha))
    #   = ((Cx-Bx)/LB, (Cy-By)/LB)
    coupler_alpha = math.atan2(-(Cx - Bx), (Cy - By))

    # Rocker body frame at D; +Y points toward C.
    rocker_alpha = math.atan2(-(Cx - Dx), (Cy - Dy))

    # -- Build bodies -----------------------------------------------------
    crank = engine.create_body("Crank")
    crank.frame = Transform3D(
        translation=vec3(Ax, Ay, 0),
        rotation=quat_from_axis_angle(vec3(0, 0, 1), crank_alpha),
    )
    engine.add_primitive(crank.id, LinePrimitive(color=crank.color,
        start=vec3(0, 0, 0), end=vec3(0, LA, 0)))
    engine.add_primitive(crank.id, CirclePrimitive(color=crank.color,
        radius=0.12, normal=vec3(0, 0, 1)))
    engine.add_primitive(crank.id, CirclePrimitive(color=crank.color,
        center=vec3(0, LA, 0), radius=0.10, normal=vec3(0, 0, 1)))

    coupler = engine.create_body("Coupler")
    coupler.frame = Transform3D(
        translation=vec3(Bx, By, 0),
        rotation=quat_from_axis_angle(vec3(0, 0, 1), coupler_alpha),
    )
    engine.add_primitive(coupler.id, LinePrimitive(color=coupler.color,
        start=vec3(0, 0, 0), end=vec3(0, LB, 0)))
    engine.add_primitive(coupler.id, CirclePrimitive(color=coupler.color,
        radius=0.10, normal=vec3(0, 0, 1)))
    engine.add_primitive(coupler.id, CirclePrimitive(color=coupler.color,
        center=vec3(0, LB, 0), radius=0.10, normal=vec3(0, 0, 1)))

    rocker = engine.create_body("Rocker")
    rocker.frame = Transform3D(
        translation=vec3(Dx, Dy, 0),
        rotation=quat_from_axis_angle(vec3(0, 0, 1), rocker_alpha),
    )
    engine.add_primitive(rocker.id, LinePrimitive(color=rocker.color,
        start=vec3(0, 0, 0), end=vec3(0, LC, 0)))
    engine.add_primitive(rocker.id, CirclePrimitive(color=rocker.color,
        radius=0.12, normal=vec3(0, 0, 1)))
    engine.add_primitive(rocker.id, CirclePrimitive(color=rocker.color,
        center=vec3(0, LC, 0), radius=0.10, normal=vec3(0, 0, 1)))

    # -- Build joints -----------------------------------------------------
    #
    # Mobility analysis (Grübler 3D):  M = 6(n−1) − Σci
    #   n = 4 bodies  →  6×3 = 18 free DOF
    #
    # Joint topology chosen to avoid hyperstatism:
    #   REVOLUTE at ground pivots A and D  (5c each) — define the rotation
    #     axis and fully constrain crank / rocker planarity.
    #   SPHERICAL at floating pins B and C  (3c each) — pin position only;
    #     the coupler is free to spin axially (passive DOF).
    #
    #   Total constraints = 5+3+3+5 = 16  →  M = 18−16 = +2
    #   DOF 1: the 4-bar mechanism motion (useful).
    #   DOF 2: axial spin of the coupler around the BC axis (passive,
    #           does not affect the kinematic output).
    #
    # Using 4 REVOLUTE joints instead would give M = 18−20 = −2
    # (hyperstatic by 2), which is geometrically consistent for a planar
    # mechanism but prevents the solver from converging cleanly.

    # J1: Ground ↔ Crank  —  REVOLUTE at A  (crank rotates around Z)
    engine.create_joint(
        JointType.REVOLUTE, ground.id, crank.id,
        anchor_a=vec3(Ax, Ay, 0),    # A in ground (world) frame
        anchor_b=vec3(0, 0, 0),      # A in crank local frame
        axis_a=vec3(0, 0, 1), axis_b=vec3(0, 0, 1),
    )

    # J2: Crank ↔ Coupler  —  SPHERICAL at B  (pin position, 3c)
    engine.create_joint(
        JointType.SPHERICAL, crank.id, coupler.id,
        anchor_a=vec3(0, LA, 0),     # B in crank local frame
        anchor_b=vec3(0, 0, 0),      # B in coupler local frame
    )

    # J3: Coupler ↔ Rocker  —  SPHERICAL at C  (pin position, 3c)
    engine.create_joint(
        JointType.SPHERICAL, coupler.id, rocker.id,
        anchor_a=vec3(0, LB, 0),     # C in coupler local frame
        anchor_b=vec3(0, LC, 0),     # C in rocker local frame
    )

    # J4: Rocker ↔ Ground  —  REVOLUTE at D  (rocker rotates around Z)
    engine.create_joint(
        JointType.REVOLUTE, rocker.id, ground.id,
        anchor_a=vec3(0, 0, 0),      # D in rocker local frame
        anchor_b=vec3(Dx, Dy, 0),    # D in ground (world) frame
        axis_a=vec3(0, 0, 1), axis_b=vec3(0, 0, 1),
    )

def _build_cylindrical_example(engine: GeometryEngine):
    """
    Minimal 2-body mechanism: ground + one body connected by a cylindrical joint.

    The cylindrical joint is aligned along the Z-axis, giving 2 DOF:
      - rotation about Z
      - translation along Z

    Grübler (3D):  M = 6(n-1) - Σci = 6(2-1) - 4 = 2  ✓
    """
    ground = engine.scene.get_ground()

    # Ground: a flat cross to mark the origin and the joint axis
    engine.add_primitive(ground.id, LinePrimitive(color=ground.color,
        start=vec3(-1.5, 0, 0), end=vec3(1.5, 0, 0)))
    engine.add_primitive(ground.id, LinePrimitive(color=ground.color,
        start=vec3(0, -1.5, 0), end=vec3(0, 1.5, 0)))
    engine.add_primitive(ground.id, LinePrimitive(color=ground.color,
        start=vec3(0, 0, -0.5), end=vec3(0, 0, 2.5)))  # axis indicator

    # Moving body: a cylinder sitting 1 unit up the Z-axis
    slider = engine.create_body("Slider")
    slider.frame = Transform3D(translation=vec3(0, 0, 1))
    engine.add_primitive(slider.id, CylinderPrimitive(color=slider.color,
        axis=vec3(0, 0, 1), radius=0.3, height=1.0))
    engine.add_primitive(slider.id, CirclePrimitive(color=slider.color,
        center=vec3(0, 0, 0), radius=0.3, normal=vec3(0, 0, 1)))
    engine.add_primitive(slider.id, CirclePrimitive(color=slider.color,
        center=vec3(0, 0, 1), radius=0.3, normal=vec3(0, 0, 1)))

    # Cylindrical joint: ground ↔ Slider along Z
    engine.create_joint(
        JointType.CYLINDRICAL, ground.id, slider.id,
        anchor_a=vec3(0, 0, 0),   # joint centre in ground frame
        anchor_b=vec3(0, 0, 0),   # joint centre in slider local frame
        axis_a=vec3(0, 0, 1),     # Z-axis in ground
        axis_b=vec3(0, 0, 1),     # Z-axis in slider
    )


def main():
    _configure_opengl()
    app = QApplication(sys.argv)
    app.setApplicationName("EasyMeca")

    engine = GeometryEngine()
    # _build_4bar_demo(engine)
    _build_cylindrical_example(engine)

    window = MainWindow(engine)
    # Snap to constraint manifold immediately so joints show green on first frame
    window.k_solver.solve_assembly()
    window._refresh()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
