# Agent: Constraint Solver

## Role

- Maintains the **constraint graph** of the mechanism.
- Computes **degrees of freedom** using the Grübler formula.
- Detects **over-constraint**, **under-constraint**, and **redundant constraints**.
- Assembles the **Jacobian matrix** of all constraint equations for use by the Kinematic Solver.

---

## DOF Analysis — Grübler Formula (3D)

```
M = 6(n - 1) - Σ ci
```

Where:
- `n` = total number of bodies (including ground)
- `ci` = number of constraints removed by joint `i`
- `M` = mechanism mobility (total DOF)

> Example: 4-bar linkage in 3D
> n=4 bodies, 4 revolute joints each removing 5 constraints
> M = 6(4-1) - 4×5 = 18 - 20 = **-2** → over-constrained in 3D
> (A 4-bar linkage must be modelled as a planar mechanism or use planar joints.)

---

## Constraint Graph

```
ConstraintGraph {
  nodes: Map<UUID, BodyNode>
  edges: Map<UUID, JointEdge>
}

BodyNode {
  bodyId:  UUID
  dof:     int   # 0 for ground, 6 for free body (before joints applied)
}

JointEdge {
  jointId:   UUID
  bodyA:     UUID
  bodyB:     UUID
  equations: ConstraintEq[]
}
```

---

## Jacobian Assembly

The Kinematic Solver needs the Jacobian `J` of the constraint vector `Φ(q)` with respect to the generalised coordinates `q`:

```
q = [t_1, r_1, t_2, r_2, ..., t_n, r_n]   # translation + rotation for each body
                                             # (7 values each: 3 translation + 4 quaternion)
Φ(q) = [φ_1(q), φ_2(q), ..., φ_m(q)]      # m scalar constraint equations
J = ∂Φ/∂q                                   # m × 7n Jacobian matrix
```

The Constraint Solver is responsible for **building and returning** `J` given the current pose `q`. Differentiation can be analytic (preferred) or numerical (finite differences for prototyping).

---

## API (to implement)

```
addConstraint(jointId) → void
removeConstraint(jointId) → void

computeDOF() → DOFResult
  # DOFResult { mobility: int, bodyCount: int, jointCount: int, warnings: string[] }

checkConsistency() → ConsistencyReport
  # DetectS: over-constraint (M < 0), free bodies (M > intended), redundant constraints

assembleJacobian(q) → Matrix   # shape: [numConstraints × 7*numBodies]
assembleConstraintVector(q) → Vector   # Φ(q), shape: [numConstraints]

getDOFBreakdown() → { body: UUID, dof: int }[]
```

---

## Constraint Status Codes

| Code | Meaning |
|---|---|
| `OK` | Mechanism is properly constrained |
| `UNDERCONSTRAINED` | Mobility > intended (floating bodies or mechanisms) |
| `OVERCONSTRAINED` | Mobility < 0 (conflicting constraints) |
| `REDUNDANT` | Constraints are linearly dependent (rank deficiency in J) |
| `DISCONNECTED` | One or more bodies not connected to ground |

---

## Notes

- The ground body contributes 0 DOF; it is always fixed.
- Quaternion representation of rotation requires a **unit-norm constraint** `|q|² - 1 = 0` per body, adding `n-1` extra scalar equations (ground excluded). These are included in `Φ`.
- Redundant constraint detection is done by checking `rank(J) < numConstraints`.
- DOF warnings are shown in the Renderer's overlay in real time.
