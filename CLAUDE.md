# EasyMeca — Mechanical Prototype Design Tool

## Project Overview

EasyMeca is an interactive 3D mechanism design application. Users assemble rigid bodies from geometric primitives (lines, circles, arcs, planes) and connect them with standard mechanical joints. The system automatically computes degrees of freedom (DOF) and enforces kinematic constraints, so that dragging any point propagates motion through the entire mechanism.

The UI paradigm is a 3D extension of the FreeCAD Sketcher: constraint-driven, interactive, and feedback-rich.

---

## Architecture

The system is composed of five cooperating modules (agents):

| Agent | Responsibility |
|---|---|
| [Geometry Engine](agents/geometry-engine.md) | Primitives, rigid body construction, coordinate frames |
| [Joint Library](agents/joint-library.md) | Catalogue of standard joints and their constraint equations |
| [Constraint Solver](agents/constraint-solver.md) | DOF analysis, constraint graph, Grübler formula |
| [Kinematic Solver](agents/kinematic-solver.md) | Incremental position solving when user drags a point |
| [Renderer](agents/renderer.md) | 3D viewport, picking, overlay (DOF counter, constraint indicators) |

Data flows in one direction: **Renderer → Kinematic Solver → Constraint Solver → Geometry Engine**, with the Joint Library consulted by both the Constraint and Kinematic solvers.

---

## Core Data Model

```
Scene
├── bodies: RigidBody[]
│   ├── id: UUID
│   ├── primitives: Primitive[]   # lines, circles, planes
│   └── frame: Transform3D        # position + orientation in world space
│
├── joints: Joint[]
│   ├── id: UUID
│   ├── type: JointType
│   ├── bodyA: UUID
│   ├── bodyB: UUID
│   └── anchors: [Point3D, Point3D]  # attachment points on each body
│
└── ground: UUID   # the fixed reference body
```

---

## Key Conventions

- **Right-hand coordinate system**, Z-up.
- Bodies are defined in their own local frame; the Geometry Engine maintains world transforms.
- Joints attach at exactly **two anchor points** (one per body), expressed in the respective body's local frame.
- DOF is computed with the **3D Grübler formula**: `M = 6(n-1) - Σci`, where `n` = number of bodies (including ground), `ci` = constraints removed by joint `i`.
- The Kinematic Solver uses **Newton-Raphson** on the constraint equations for incremental dragging.

---

## Technology Stack

- **Language**: Python 3.10+
- **UI**: PySide6 (Qt6)
- **3D rendering**: PyOpenGL — legacy immediate-mode (OpenGL 2.1 compatibility profile + MSAA)
- **Linear algebra**: NumPy
- **Constraint / kinematic solving**: custom Newton-Raphson + task-priority nullspace formulation

---

## Development Phases

| Phase | Status | Description |
|---|---|---|
| 1 | ✅ Done | Core primitives & scene graph (Geometry Engine) |
| 2 | ✅ Done | Joint library & constraint equations |
| 3 | ✅ Done | DOF analysis & validation (Grübler formula) |
| 4 | ✅ Done | Kinematic solver — nullspace drag |
| 5 | ✅ Done | 3D renderer, picking, QPainter overlay, per-joint residual colors |
| 6 | ✅ Done | Undo/Redo (Ctrl+Z/Y), JSON save/load (.emeca), delete actions |

---

## Running the Project

```bash
# Install dependencies
pip install PySide6 PyOpenGL PyOpenGL_accelerate numpy

# Launch from the repository root
python -m src.main
```

## Running Tests

```bash
python -m pytest tests/ -v
```

## File Save Format

Scenes are saved as `.emeca` files (JSON).  Use **File → Save** / **File → Open**.
Undo history (Ctrl+Z up to 50 steps) is maintained in-memory per session.
