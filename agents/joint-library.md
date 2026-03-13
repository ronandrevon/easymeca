# Agent: Joint Library

## Role

Provides the catalogue of standard mechanical joints. For each joint type, defines:
- The **number of constraints** it removes from the relative DOF between two bodies.
- The **geometric constraint equations** it imposes (used by the Constraint Solver and Kinematic Solver).
- The **remaining relative DOF** (motion type allowed).

---

## Standard Joints (3D)

Recall that two unconstrained bodies in 3D have 6 relative DOF.

| Joint Type | Constraints Removed | Remaining DOF | Motion Allowed |
|---|---|---|---|
| Rigid / Weld | 6 | 0 | None — bodies move as one |
| Revolute (pin) | 5 | 1 | Rotation about one axis |
| Prismatic (slider) | 5 | 1 | Translation along one axis |
| Cylindrical | 4 | 2 | Rotation + translation along same axis |
| Universal (Hooke) | 4 | 2 | Rotation about two perpendicular axes |
| Spherical (ball) | 3 | 3 | Rotation about any axis (no translation) |
| Planar | 3 | 3 | Translation in a plane + rotation about normal |
| Point-on-line | 2 | 4 | — |
| Point-on-plane | 1 | 5 | — |

---

## Joint Data Structure

```
Joint {
  id:           UUID
  type:         JointType
  bodyA:        UUID          # first body
  bodyB:        UUID          # second body
  anchorA:      Vec3          # attachment point in bodyA local frame
  anchorB:      Vec3          # attachment point in bodyB local frame
  axisA?:       Vec3          # joint axis in bodyA local frame (for revolute, prismatic…)
  axisB?:       Vec3          # corresponding axis in bodyB local frame
  constraints:  ConstraintEq[]   # generated constraint equations
}
```

---

## Constraint Equations per Joint Type

Each equation is a scalar function `f(q) = 0` where `q` is the vector of all body poses.

### Revolute Joint
Anchor coincidence (3 equations) + two axes perpendicular to the rotation axis are parallel (2 equations):
```
(p_A - p_B) = 0          # 3 point-coincidence equations
dot(n1_A, axis_B) = 0     # axis alignment (×2 perpendicular vectors)
```

### Prismatic Joint
Two rotational axes locked (3 equations) + translation constrained to one axis (2 equations):
```
Rotation of A relative to B fixed except along axis  (3 orientation equations)
(p_A - p_B) × axis = 0   # 2 equations forcing translation along axis
```

### Spherical Joint
Anchor coincidence only (3 equations):
```
p_A_world - p_B_world = 0
```

### Planar Joint
One axis alignment (1 equation) + translation along that axis = 0 (2 equations):
```
dot(normal_A, normal_B) = 1    # normals parallel
dot(p_A - p_B, normal_A) = 0  # points on same plane
```

---

## API (to implement)

```
createJoint(type, bodyA, bodyB, anchorA, anchorB, options?) → Joint
getConstraintEquations(jointId) → ConstraintEq[]
getJointDOF(type) → int              # remaining DOF
getConstraintCount(type) → int       # constraints removed
listJoints() → Joint[]
removeJoint(jointId) → void
validateJoint(jointId) → ValidationResult   # checks anchors exist on bodies
```

---

## Notes

- `anchorA` and `anchorB` are expressed in their respective body's **local frame**.
- Joint axes are also in the local frame of the body they belong to.
- The library only **defines** constraint equations; it does not **solve** them (that is the Kinematic Solver's job).
- A joint between a body and the **ground** body is common and fully supported.
