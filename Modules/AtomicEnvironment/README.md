# Wind, litter and surface fire

`AtomicEnvironment` computes wind, moves light litter in it and spreads fire over a grid. It draws nothing: the host reads the results and shows them.

## Use the field in a host

Add the optional `AtomicEnvironment` library product alongside the host's other
dependencies. It has no renderer dependency and changes no existing defaults or formats.

```swift
import AtomicEnvironment

var field = WindField(direction: SIMD2(1, 0), speed: 4)
field.launchGust(at: SIMD2(-18, 0), strength: 13, radius: 5, travelSpeed: 9)
var branch = WindResponse()

// Once per fixed step, before consumers read the field.
field.advance(by: 1 / 60)
let velocity = field.velocity(at: SIMD2(3, -2))
branch.advance(toward: velocity * 0.016, angularFrequency: 5, seconds: 1 / 60)
```

Positions use world XZ metres and velocity points downwind in metres per second.
The base flow has a 12 m ripple. A single perpendicular band adds speed with a
smooth falloff to zero at either edge. The band keeps travelling until replaced.
WindField alone is horizontal and unobstructed. The spring assumes a
constant target over each step.

## Move leaves and paper

`WindBodies` moves light litter. A body trembles in a breeze, wanders and skips along the
ground, lifts in a gust, glides down like a thin plate and rests again. Resting bodies cost almost nothing,
so thousands can lie in a street.

```swift
var litter = WindBodies(seed: 7)
let leaf = WindBody.Kind(fallSpeed: 1.2, radius: 0.06, slideSpeed: 2, liftSpeed: 3)
litter.add(WindBody(leaf, at: SIMD3(3, 0, -2), isGrounded: true))

// Once per fixed step, after the field.
let moved = litter.awake
litter.step(by: 1 / 60, wind: field.velocity(at:), ground: { _ in 0 })
for index in Set(moved).union(litter.awake) { draw(litter.bodies[index]) }
```

`ground` returns the height at a point, or `nil` for a wall. Bodies stop at a wall and at a
curb higher than 3 cm, and drop from a ledge. Give a heavy sheet an infinite `liftSpeed`
to keep it on the ground. Return zero wind where nobody looks, and the bodies there
go to sleep. A body can come to rest within a step, so also draw those that were awake
before it. Equal seeds and calls give equal motion. Bodies do not touch each other or rigid bodies.

`kick(_:velocity:)` sends a body off, as a foot does. A little upward velocity makes it hop.

A breeze with `WindField(direction:speed:gustiness:)` near 1 comes in soft puffs with lulls
between them, which suits litter better than a steady flow. The default is the ripple of 32%.

`Mesh.deform(with:parameters:bounds:)` can place many bodies on the GPU with two vectors
per body.

## Simulate a surface fire

`SurfaceFire` holds a rectangular grid of half-metre cells. Index zero is at the
minimum XZ corner. Set fuel to zero for bare ground. Moisture slows ignition
and reduces outgoing heat. Saturated cells cannot ignite. No existing host
settings or asset formats change.

```swift
var cells = [SurfaceFire.Cell](repeating: .init(fuel: 2, moisture: 0.1), count: 32 * 16)
for row in 0..<16 { cells[row * 32 + 15] = .init(fuel: 0) }
if var fire = SurfaceFire(width: 32, height: 16, cells: cells) {
    fire.ignite(at: SIMD2(2, 4))
    for _ in 0..<60 {
        field.advance(by: SurfaceFire.step)
        fire.advance(wind: field)
    }
}
```

Advance the fire at 20 Hz. The wind may advance at another rate.
A separate heat buffer keeps newly lit cells from transmitting heat during
that same tick. Fuel runs out permanently. The grid simulates up to 48 live
embers, with a deterministic sequence for a given input history. The grid ignores
slope and vertical flow.

Use `fire.advance(velocityAt:)` to sample local XZ velocity in metres per
second at each source and airborne ember. Nonfinite samples count as calm.
The original `advance(wind:)` delegates to this overload.
