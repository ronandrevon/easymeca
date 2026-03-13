# Agent: Renderer

## Role

Owns the **3D viewport** and all user interaction. Responsibilities:

- Render bodies (primitives) and joints in 3D.
- Handle camera navigation (orbit, pan, zoom).
- **Pick** geometry under the mouse cursor.
- Dispatch **drag events** to the Kinematic Solver.
- Display real-time **overlays**: DOF counter, constraint status, joint labels, singularity warnings.

---

## Viewport

| Feature | Description |
|---|---|
| Projection | Perspective (default) / Orthographic toggle |
| Camera control | Orbit (LMB drag), Pan (MMB drag), Zoom (scroll) |
| Grid | Ground-plane grid, togglable |
| Axes indicator | XYZ triad in corner |
| Background | Dark neutral (FreeCAD-style) |

---

## Rendering Layers

1. **Ground plane** — semi-transparent grid
2. **Rigid bodies** — primitives drawn in their world-space transform
   - Lines → thick strokes
   - Circles / Arcs → smooth curves
   - Box / Cylinder → wireframe or solid with transparency
3. **Joint markers** — icon at each anchor point indicating joint type
4. **Draggable points** — highlighted handles on bodies (shown on hover)
5. **Constraint overlay** — coloured indicators:
   - Green: fully constrained
   - Yellow: under-constrained (free DOF remaining)
   - Red: over-constrained or conflicting
6. **DOF counter** — top-left HUD: `Mobility: M = 3`
7. **Singularity warning** — flashing icon when Kinematic Solver reports high condition number

---

## Interaction Model

```
Mouse button down on a draggable point
  → Renderer calls KinematicSolver.startDrag(bodyId, localPoint)

Mouse move (during drag)
  → Renderer ray-casts mouse into 3D to get worldTarget
  → calls KinematicSolver.updateDrag(session, worldTarget)
  → receives newPoses, calls GeometryEngine.setFrame() for each body
  → triggers scene re-render

Mouse button up
  → calls KinematicSolver.endDrag(session)
```

### Picking (ray-casting)

- Cast a ray from camera through mouse pixel.
- Intersect against all draggable point handles (spheres of radius `pickRadius`).
- Closest hit wins.
- If no hit: camera orbit mode.

---

## Joint Placement UI

Adding a joint requires the user to:
1. Select joint type from palette.
2. Click a point on **Body A** → sets `anchorA`.
3. Click a point on **Body B** → sets `anchorB`.
4. (Optional) Click/drag to set joint axis direction.
5. Renderer calls `JointLibrary.createJoint(...)`.

---

## Overlay HUD Layout

```
┌─────────────────────────────────┐
│ [DOF: M = 2]  [⚠ Singular]      │  ← top-left
│                                 │
│          3D viewport            │
│                                 │
│ [Joint palette]  [Body palette] │  ← bottom toolbar
└─────────────────────────────────┘
```

---

## API (to implement)

```
init(canvasElement) → void
render() → void                    # called every animation frame
setScene(scene: Scene) → void      # load or reload scene from data model
highlightBody(bodyId, on) → void
showDOFOverlay(dofResult) → void
showSingularityWarning(on) → void
onDragStart(callback) → void
onDragMove(callback) → void
onDragEnd(callback) → void
onJointPlaced(callback) → void
setCameraMode(mode: 'orbit' | 'fly') → void
```

---

## Notes

- The Renderer is purely a **view + input layer**. It does not mutate the scene data model directly.
- All geometry is re-read from the Geometry Engine after each solver step.
- Aim for **60 fps** during dragging; solver must complete within one frame budget (~16 ms).
- Accessibility: keyboard shortcuts for adding bodies, joints, and toggling overlays.
