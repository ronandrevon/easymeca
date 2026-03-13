# Agent: Geometry Engine

## Role

Owns the scene graph. Provides:
- Creation and storage of **rigid bodies** and their **geometric primitives**.
- Management of **world-space transforms** for every body.
- Queries: point on body in world space, distance between primitives, bounding volumes.

---

## Primitives Supported

| Primitive | Parameters (local frame) |
|---|---|
| `Point` | `position: Vec3` |
| `Line` | `start: Vec3`, `end: Vec3` |
| `Circle` | `center: Vec3`, `radius: float`, `normal: Vec3` |
| `Arc` | `center: Vec3`, `radius: float`, `normal: Vec3`, `startAngle`, `endAngle` |
| `Plane` | `origin: Vec3`, `normal: Vec3` |
| `Box` | `halfExtents: Vec3` (for visualisation only) |
| `Cylinder` | `axis: Vec3`, `radius: float`, `height: float` (for visualisation only) |

---

## RigidBody

```
RigidBody {
  id:         UUID
  name:       string
  primitives: Primitive[]
  frame:      Transform3D   # rotation (quaternion) + translation
  isGround:   bool          # ground body is fixed; frame never changes
}
```

### Transform3D

```
Transform3D {
  translation: Vec3
  rotation:    Quaternion
}
```

World position of a local point `p`:
```
p_world = rotation * p_local + translation
```

---

## API (to implement)

```
createBody(name, isGround?) → RigidBody
addPrimitive(bodyId, primitive) → Primitive
setFrame(bodyId, transform) → void
getWorldPoint(bodyId, localPoint) → Vec3
getLocalPoint(bodyId, worldPoint) → Vec3
getBodies() → RigidBody[]
removeBody(bodyId) → void
```

---

## Responsibilities Boundary

- The Geometry Engine does **not** know about joints or constraints.
- It does **not** move bodies on its own; frame updates are driven by the Kinematic Solver.
- It is the **single source of truth** for all geometric data.

---

## Notes

- Primitives are always stored in local body coordinates. The engine applies `Transform3D` on the fly for world-space queries.
- The ground body has a fixed identity transform `(translation=[0,0,0], rotation=[1,0,0,0])`.
- When a body is removed, all joints referencing it must be invalidated (handled by the Constraint Solver).
