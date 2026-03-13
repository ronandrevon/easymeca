# Agent: Kinematic Solver

## Role

Drives mechanism motion in response to user interaction. When the user drags a point on the mechanism, the Kinematic Solver:

1. Takes the user's **desired new position** as a driving constraint.
2. Solves the full constraint system iteratively (Newton-Raphson).
3. Pushes updated body transforms back to the Geometry Engine.

---

## Algorithm — Newton-Raphson Incremental Solver

Given the current pose vector `q` and a small perturbation (drag), find the new pose `q*` such that `Φ(q*) = 0`.

```
Repeat until convergence (||Φ(q)|| < ε):
  J  = ConstraintSolver.assembleJacobian(q)     # m × 7n
  Φ  = ConstraintSolver.assembleConstraintVector(q)
  Δq = -pinv(J) · Φ                             # least-squares step
  q  ← q + Δq
  normalise all quaternions in q
```

`pinv(J)` is the **Moore-Penrose pseudoinverse**. For under-constrained systems it returns the minimum-norm solution, which corresponds to the smallest motion that satisfies the drag. This gives natural, physics-like behaviour.

---

## Driving Constraint

When the user drags point `p` on `body B` to world position `p_target`:

```
φ_drag(q) = p_B_world(q) - p_target = 0    # 3 scalar equations (one per axis)
```

These are added temporarily to `Φ` and `J` for the duration of the drag, then removed.

---

## Pose Vector Layout

```
q = [ tx, ty, tz, qw, qx, qy, qz ]  ×  (n bodies, excluding ground)
```

Ground body is excluded because its pose is fixed. The solver only optimises over free bodies.

---

## Convergence Criteria

| Parameter | Default |
|---|---|
| Max iterations | 50 |
| Convergence tolerance ε | 1e-6 |
| Max step size (clamped) | 0.1 m per iteration |
| Quaternion re-normalisation | Every iteration |

---

## Handling Singularities

- If `rank(J) < m`, the mechanism is at a **singular configuration** (e.g. straight-line 4-bar).
- Strategy: detect via condition number of `J`. If `cond(J) > 1e8`, warn the Renderer to show a singularity indicator and clamp the step.
- Do **not** crash — continue with the pseudoinverse solution (it degrades gracefully).

---

## API (to implement)

```
startDrag(bodyId, localPoint) → DragSession
  # Returns a session object; called when mouse button pressed

updateDrag(session, worldTarget) → SolveResult
  # Called every frame during drag
  # SolveResult { converged: bool, iterations: int, residual: float, newPoses: Map<UUID, Transform3D> }

endDrag(session) → void
  # Cleans up temporary driving constraints

solve(fixedBodyId?, drivingConstraints?) → SolveResult
  # General solve; used for assembly and animation
```

---

## Integration with Other Agents

- Reads `J` and `Φ` from **Constraint Solver**.
- Writes updated `Transform3D` for each body back to **Geometry Engine** via `setFrame()`.
- Notified by **Renderer** of drag start/update/end events.

---

## Notes

- The solver operates on **incremental** steps (small Δq per frame) rather than large jumps, which keeps the mechanism on the solution branch closest to the current configuration — important for mechanisms with multiple solutions.
- For animation (motor-driven joints), the driving constraint is a prescribed angle/displacement varying with time.
- Future: replace NR with a **position-based dynamics** (PBD) approach for real-time stability.
