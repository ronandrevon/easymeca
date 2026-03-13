"""
Dialog for adding a joint between two bodies.
"""

from __future__ import annotations
import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QFormLayout, QComboBox,
    QDoubleSpinBox, QGroupBox, QVBoxLayout, QHBoxLayout, QLabel,
)

from ..core.joint import JointType,JOINT_CONSTRAINTS
from ..core.rigid_body import RigidBody

_JOINT_LABELS = {
    JointType.SPHERICAL:   "Spherical (ball)",
    JointType.REVOLUTE:    "Revolute (pin)",
    JointType.PRISMATIC:   "Prismatic (slider)",
    JointType.CYLINDRICAL: "Cylindrical",
    JointType.UNIVERSAL:   "Universal (Hooke)",
    JointType.PLANAR:      "Planar",
}

# Joint types that need an explicit axis
_NEEDS_AXIS = {JointType.REVOLUTE, JointType.PRISMATIC, JointType.CYLINDRICAL, JointType.UNIVERSAL}


def _vec_spinboxes(default=(0.0, 0.0, 0.0)) -> tuple[list[QDoubleSpinBox], QHBoxLayout]:
    boxes = []
    row = QHBoxLayout()
    for v, lbl in zip(default, ("x", "y", "z")):
        sb = QDoubleSpinBox()
        sb.setRange(-1000, 1000)
        sb.setSingleStep(0.1)
        sb.setValue(v)
        sb.setPrefix(f"{lbl}: ")
        sb.setDecimals(3)
        row.addWidget(sb)
        boxes.append(sb)
    return boxes, row


class JointDialog(QDialog):
    def __init__(self, bodies: list[RigidBody], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Add Joint")
        self.setMinimumWidth(420)

        layout = QVBoxLayout(self)
        form = QFormLayout()

        # Joint type
        self._type_combo = QComboBox()
        for jt, label in _JOINT_LABELS.items():
            self._type_combo.addItem(f"{label}  [{6 - JOINT_CONSTRAINTS[jt]} DOF]", jt)
        self._type_combo.setCurrentIndex(1)   # default: revolute
        form.addRow("Joint type:", self._type_combo)

        # Body A
        self._body_a = QComboBox()
        for b in bodies:
            self._body_a.addItem(b.name + (" [ground]" if b.is_ground else ""), b.id)
        form.addRow("Body A:", self._body_a)

        # Body B
        self._body_b = QComboBox()
        for b in bodies:
            self._body_b.addItem(b.name + (" [ground]" if b.is_ground else ""), b.id)
        if len(bodies) > 1:
            self._body_b.setCurrentIndex(1)
        form.addRow("Body B:", self._body_b)

        layout.addLayout(form)

        # Anchor A
        grp_a = QGroupBox("Anchor on Body A  (local frame)")
        self._anchor_a, row_a = _vec_spinboxes()
        QVBoxLayout(grp_a).addLayout(row_a)
        layout.addWidget(grp_a)

        # Anchor B
        grp_b = QGroupBox("Anchor on Body B  (local frame)")
        self._anchor_b, row_b = _vec_spinboxes()
        QVBoxLayout(grp_b).addLayout(row_b)
        layout.addWidget(grp_b)

        # Axis group (shown only when relevant)
        self._axis_grp = QGroupBox("Joint axis  (local frame of Body A, used for B too)")
        self._axis_sbs, row_ax = _vec_spinboxes((0.0, 0.0, 1.0))
        QVBoxLayout(self._axis_grp).addLayout(row_ax)
        layout.addWidget(self._axis_grp)

        # Button box
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

        self._type_combo.currentIndexChanged.connect(self._update_axis_visibility)
        self._update_axis_visibility()

    # ------------------------------------------------------------------

    def _update_axis_visibility(self):
        jt = self._type_combo.currentData()
        self._axis_grp.setVisible(jt in _NEEDS_AXIS)
        self.adjustSize()

    def get_joint_type(self) -> JointType:
        return self._type_combo.currentData()

    def get_body_a_id(self) -> str:
        return self._body_a.currentData()

    def get_body_b_id(self) -> str:
        return self._body_b.currentData()

    def get_anchor_a(self) -> np.ndarray:
        return np.array([sb.value() for sb in self._anchor_a])

    def get_anchor_b(self) -> np.ndarray:
        return np.array([sb.value() for sb in self._anchor_b])

    def get_axis(self) -> np.ndarray:
        return np.array([sb.value() for sb in self._axis_sbs])
