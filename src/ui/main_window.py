"""
Main application window.
"""

from __future__ import annotations
import numpy as np

from PySide6.QtCore import Qt, QKeyCombination
from PySide6.QtGui import QAction, QFont, QKeySequence
from PySide6.QtWidgets import (
    QMainWindow, QToolBar, QStatusBar, QDockWidget,
    QWidget, QVBoxLayout, QLabel, QInputDialog, QFileDialog, QMenuBar,
)

from .viewport import Viewport
from .joint_dialog import JointDialog
from ..engine.geometry_engine import GeometryEngine
from ..engine.constraint_solver import ConstraintSolver
from ..engine.kinematic_solver import KinematicSolver
from ..engine.scene_io import scene_to_dict, scene_from_dict, save_scene, load_scene
from ..core.math3d import Transform3D, vec3, quat_from_axis_angle
from ..core.primitives import (
    LinePrimitive, CirclePrimitive, BoxPrimitive, CylinderPrimitive,
)

_STATUS_COLORS = {
    'OK':               '#2ecc71',
    'UNDERCONSTRAINED': '#f39c12',
    'OVERCONSTRAINED':  '#e74c3c',
    'REDUNDANT':        '#e67e22',
}


class MainWindow(QMainWindow):
    def __init__(self, engine: GeometryEngine):
        super().__init__()
        self.engine   = engine
        self.c_solver = ConstraintSolver(engine)
        self.k_solver = KinematicSolver(engine, self.c_solver)
        self.setWindowTitle("EasyMeca — Mechanical Prototype Designer")
        self.resize(1280, 800)

        self._undo_stack: list[dict] = []   # JSON snapshots (scene_to_dict)
        self._redo_stack: list[dict] = []

        self.viewport = Viewport(engine.scene, parent=self)
        self.viewport.k_solver = self.k_solver
        self.viewport.on_drag_start  = self._snapshot       # snapshot before drag
        self.viewport.on_drag_update = self._on_drag_update # live residual
        self.setCentralWidget(self.viewport)

        self._build_menubar()
        self._build_toolbar()
        self._build_side_panel()
        self._build_statusbar()
        self._refresh()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_menubar(self):
        mb = self.menuBar()

        # File
        file_menu = mb.addMenu("File")
        self._add_menu_action(file_menu, "Save…",     "Ctrl+S", self._file_save)
        self._add_menu_action(file_menu, "Open…",     "Ctrl+O", self._file_open)

        # Edit
        edit_menu = mb.addMenu("Edit")
        self._undo_action = self._add_menu_action(
            edit_menu, "Undo", "Ctrl+Z", self._undo)
        self._redo_action = self._add_menu_action(
            edit_menu, "Redo", "Ctrl+Y", self._redo)
        self._update_undo_redo_actions()

    @staticmethod
    def _add_menu_action(menu, label: str, shortcut: str, slot) -> QAction:
        a = QAction(label)
        a.setShortcut(QKeySequence(shortcut))
        a.triggered.connect(slot)
        menu.addAction(a)
        return a

    def _build_toolbar(self):
        tb = QToolBar("Main")
        tb.setMovable(False)
        self.addToolBar(tb)

        def act(label, tip, slot):
            a = QAction(label, self)
            a.setToolTip(tip)
            a.triggered.connect(slot)
            tb.addAction(a)
            return a

        act("Add Body",     "Add a new rigid body",        self._add_body)
        act("Add Line",     "Add line primitive",           self._add_line)
        act("Add Circle",   "Add circle primitive",         self._add_circle)
        act("Add Box",      "Add box primitive",            self._add_box)
        act("Add Cylinder", "Add cylinder primitive",       self._add_cylinder)
        tb.addSeparator()
        act("Add Joint",    "Connect two bodies",           self._add_joint)
        act("Assemble",     "Satisfy constraints from current pose", self._assemble)
        tb.addSeparator()
        act("Reset View",   "Reset camera  [R]",            self._reset_view)
        act("Fit All",      "Fit all bodies  [F]",          self._fit_all)
        act("Toggle Grid",  "Toggle grid  [G]",             self._toggle_grid)
        tb.addSeparator()
        act("Delete Body",  "Delete last non-ground body",  self._delete_body)
        act("Delete Joint", "Delete last joint",            self._delete_joint)

    def _build_side_panel(self):
        dock = QDockWidget("Scene", self)
        dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        def bold_label(text):
            lbl = QLabel(text)
            f = lbl.font(); f.setBold(True); lbl.setFont(f)
            return lbl

        # Bodies
        layout.addWidget(bold_label("Bodies"))
        self._body_list_label = QLabel()
        self._body_list_label.setWordWrap(True)
        layout.addWidget(self._body_list_label)

        layout.addSpacing(8)

        # Joints
        layout.addWidget(bold_label("Joints"))
        self._joint_list_label = QLabel()
        self._joint_list_label.setWordWrap(True)
        layout.addWidget(self._joint_list_label)

        layout.addSpacing(8)

        # DOF info
        layout.addWidget(bold_label("DOF Analysis"))
        self._dof_label = QLabel()
        self._dof_label.setWordWrap(True)
        layout.addWidget(self._dof_label)

        layout.addSpacing(12)
        tips = QLabel(
            "<b>Keys:</b>  R reset · F fit · G grid<br>"
            "X/Y/Z — align view to axis<br>"
            "LMB drag — orbit<br>"
            "MMB / Shift+LMB — pan<br>"
            "Scroll — zoom"
        )
        tips.setWordWrap(True)
        layout.addWidget(tips)

        dock.setWidget(panel)

    def _build_statusbar(self):
        sb = QStatusBar()
        self.setStatusBar(sb)
        self._status = QLabel("EasyMeca ready.")
        sb.addWidget(self._status)
        self._dof_status = QLabel()
        sb.addPermanentWidget(self._dof_status)

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def _add_body(self):
        name, ok = QInputDialog.getText(
            self, "New Body", "Name:", text=f"Body{len(self.engine.get_bodies())}"
        )
        if not ok or not name.strip():
            return
        self._snapshot()
        body = self.engine.create_body(name.strip())
        n = len(self.engine.get_bodies())
        body.frame.translation = vec3((n - 1) * 2.5, 0, 0)
        self._refresh()

    def _add_line(self):
        body = self._pick_last_non_ground()
        if body:
            self.engine.add_primitive(
                body.id, LinePrimitive(color=body.color, start=vec3(-1, 0, 0), end=vec3(1, 0, 0))
            )
            self._refresh()

    def _add_circle(self):
        body = self._pick_last_non_ground()
        if body:
            self.engine.add_primitive(body.id, CirclePrimitive(color=body.color, radius=1.0))
            self._refresh()

    def _add_box(self):
        body = self._pick_last_non_ground()
        if body:
            self.engine.add_primitive(body.id, BoxPrimitive(color=body.color))
            self._refresh()

    def _add_cylinder(self):
        body = self._pick_last_non_ground()
        if body:
            self.engine.add_primitive(body.id, CylinderPrimitive(color=body.color))
            self._refresh()

    def _add_joint(self):
        bodies = self.engine.get_bodies()
        if len(bodies) < 2:
            self._status.setText("Need at least 2 bodies to add a joint.")
            return
        dlg = JointDialog(bodies, parent=self)
        if dlg.exec() != JointDialog.DialogCode.Accepted:
            return
        if dlg.get_body_a_id() == dlg.get_body_b_id():
            self._status.setText("Body A and Body B must be different.")
            return
        self._snapshot()
        axis = dlg.get_axis()
        self.engine.create_joint(
            joint_type=dlg.get_joint_type(),
            body_a_id=dlg.get_body_a_id(),
            body_b_id=dlg.get_body_b_id(),
            anchor_a=dlg.get_anchor_a(),
            anchor_b=dlg.get_anchor_b(),
            axis_a=axis,
            axis_b=axis,
        )
        self._refresh()

    def _reset_view(self):
        self.viewport.camera.reset()
        self.viewport.update()

    def _fit_all(self):
        self.viewport._fit_all()
        self.viewport.update()

    def _toggle_grid(self):
        self.viewport.show_grid = not self.viewport.show_grid
        self.viewport.update()

    def _assemble(self):
        """Run the kinematic solver to satisfy constraints from the current pose."""
        result = self.k_solver.solve_assembly()
        msg = "Assembled" if result.converged else f"Did not converge (residual {result.residual:.2e})"
        self._status.setText(f"{msg}  — {result.iterations} iterations")
        self._refresh()

    def _delete_body(self):
        self._snapshot()
        bodies = [b for b in self.engine.get_bodies() if not b.is_ground]
        if not bodies:
            self._status.setText("No bodies to delete.")
            return
        body = bodies[-1]
        self.engine.remove_body(body.id)
        self._status.setText(f"Deleted body '{body.name}'.")
        self._refresh()

    def _delete_joint(self):
        self._snapshot()
        joints = self.engine.get_joints()
        if not joints:
            self._status.setText("No joints to delete.")
            return
        joint = joints[-1]
        self.engine.remove_joint(joint.id)
        self._status.setText(f"Deleted joint {joint.type.name}.")
        self._refresh()

    # ------------------------------------------------------------------
    # Undo / Redo
    # ------------------------------------------------------------------

    _MAX_UNDO = 50

    def _snapshot(self):
        """Push current scene state onto the undo stack, clear redo."""
        self._undo_stack.append(scene_to_dict(self.engine.scene))
        if len(self._undo_stack) > self._MAX_UNDO:
            self._undo_stack.pop(0)
        self._redo_stack.clear()
        self._update_undo_redo_actions()

    def _undo(self):
        if not self._undo_stack:
            return
        self._redo_stack.append(scene_to_dict(self.engine.scene))
        scene_from_dict(self.engine, self._undo_stack.pop())
        self._update_undo_redo_actions()
        self._refresh()

    def _redo(self):
        if not self._redo_stack:
            return
        self._undo_stack.append(scene_to_dict(self.engine.scene))
        scene_from_dict(self.engine, self._redo_stack.pop())
        self._update_undo_redo_actions()
        self._refresh()

    def _update_undo_redo_actions(self):
        if hasattr(self, '_undo_action'):
            self._undo_action.setEnabled(bool(self._undo_stack))
            self._redo_action.setEnabled(bool(self._redo_stack))

    # ------------------------------------------------------------------
    # File I/O
    # ------------------------------------------------------------------

    def _file_save(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Scene", "", "EasyMeca Scene (*.emeca);;All Files (*)"
        )
        if path:
            if not path.endswith(".emeca"):
                path += ".emeca"
            save_scene(self.engine.scene, path)
            self._status.setText(f"Saved: {path}")

    def _file_open(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Scene", "", "EasyMeca Scene (*.emeca);;All Files (*)"
        )
        if path:
            self._snapshot()
            try:
                load_scene(self.engine, path)
                self._status.setText(f"Opened: {path}")
            except Exception as e:
                self._status.setText(f"Load error: {e}")
            self._refresh()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _on_drag_update(self, result):
        """Called by viewport after each drag iteration; shows live residual."""
        icon = "✓" if result.converged else "!"
        self._status.setText(
            f"{icon} drag  residual={result.residual:.2e}  iter={result.iterations}"
        )

    def _pick_last_non_ground(self):
        bodies = [b for b in self.engine.get_bodies() if not b.is_ground]
        if not bodies:
            self._status.setText("Create a body first.")
            return None
        return bodies[-1]

    def _refresh(self):
        # Bodies
        lines = []
        for b in self.engine.get_bodies():
            tag = " [ground]" if b.is_ground else ""
            lines.append(f"• {b.name}{tag}  ({len(b.primitives)} prim)")
        self._body_list_label.setText("\n".join(lines) or "(none)")

        # Joints
        jlines = []
        for j in self.engine.get_joints():
            ba = self.engine.scene.get_body(j.body_a)
            bb = self.engine.scene.get_body(j.body_b)
            na = ba.name if ba else "?"
            nb = bb.name if bb else "?"
            jlines.append(f"• {j.type.name}  {na} ↔ {nb}")
        self._joint_list_label.setText("\n".join(jlines) or "(none)")

        # DOF
        dof = self.c_solver.compute_dof()
        self._dof_label.setText(
            f"Bodies: {dof.body_count}   Joints: {dof.joint_count}\n"
            f"Constraints: {dof.total_constraints}\n"
            f"Mobility M = {dof.mobility}"
        )

        # Status bar DOF indicator
        report = self.c_solver.check_consistency()
        color  = _STATUS_COLORS.get(report.status, '#ffffff')
        self._dof_status.setText(
            f'<span style="color:{color}; font-weight:bold;">'
            f'  M={dof.mobility}  [{report.status}]</span>'
        )

        self.viewport.update()
