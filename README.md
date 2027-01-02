# Atomic

Atomic is a rendering engine for Apple platforms, written in Swift and Metal. It comes as a Swift package and draws the same scene with a real-time rasterizer or a path tracer.

![A sunlit courtyard with terracotta walls, a mosaic pool, a stone stair and spheres of glass, gold and lacquer](docs/images/courtyard-raster.webp)

*Drawn by the rasterizer, with traced soft shadows, light probes that carry the colour of the walls into the shade, and screen-space reflections in the pool.*

| | |
| --- | --- |
| ![The same courtyard with light refracted through the glass globe](docs/images/courtyard-path-traced.webp) | ![The courtyard at night, lit by lanterns and coloured lamps](docs/images/courtyard-night-raster.webp) |
| **Path tracer.** The same scene and camera. The glass now bends the light. | **Rasterizer.** Lanterns, coloured lamps and thin haze. |
| ![Spheres of gold, lacquer, jade, brushed steel, velvet and marble on a terrazzo bench](docs/images/materials-path-traced.webp) | ![Sunbeams crossing a vaulted hall with a flooded floor](docs/images/hall-path-traced.webp) |
| **Path tracer.** Clear coat, brushed metal and depth of field. | **Path tracer.** Sunbeams in a hazy hall. |

## What it does

- **Rasterizer.** Physically based materials, image-based lighting, cascaded, point and spot shadows, area lights, tiled lighting for hundreds of lamps, order-independent transparency, volumetric fog and particles.
- **Screen-space effects.** Temporal anti-aliasing, ambient occlusion, reflections, diffuse global illumination, bloom and tone mapping.
- **Ray tracing.** A progressive path tracer with glass, clear coat and depth of field. On hardware that supports it, the rasterizer can use traced soft shadows, reflections and light probes for bounced light.
- **Your own shaders.** Register a Metal fragment function and use it as a material with named textures and parameters.
- **SwiftUI.** `SceneView` puts a scene in a SwiftUI app. Scenes can also be rendered offscreen to an image.

## Made with Atomic

![A one-bedroom apartment as a 3D model in Quinta, with the nearest walls stepped aside](docs/images/quinta.webp)

*[Quinta](https://github.com/artemshuba/quintaapp), an app for designing your home on the Mac. It is on the [App Store](https://apps.apple.com/app/id6839095478).*

![A man fires a pistol at a skinless dog on a dark street: flat and blocky on the left, with smoke, leaves and soft light on the right](docs/images/shr.jpg)

*[SHR](https://github.com/artemshuba/shr), a port of the first Silent Hill to Swift. Left: the original look. Right: the same moment with modern lighting and effects. You need your own copy of the game to play it.*

A few more demos built with Atomic:

| | |
| --- | --- |
| ![A torchlit stone hall from Quake with a soldier and an ogre](docs/images/quake.webp) | ![Saturn and its rings in front of the Milky Way](docs/images/universe.webp) |
| **Quake.** A port of the 1996 game to Swift, drawn by the rasterizer. | **Atomic Universe.** A space visualizer for the Mac. |

## Requirements

- Apple silicon
- macOS 27, iOS 27 or tvOS 27.2
- Xcode with Swift 6.4

## Getting started

Atomic has no numbered releases. Pin a commit and move the pin when you want newer work.

```swift
.package(url: "https://github.com/artemshuba/Atomic.git", revision: "<commit SHA>")
```

Add the `AtomicBase` product to your target, then show a scene.

```swift
import AtomicBase
import SwiftUI

struct ContentView: View {
    private let runtime = try! SceneRuntime { _ in
        let scene = AtomicBase.Scene()
        scene.addCamera(position: Vector3(0, 2, 5), lookAt: .zero)
        scene.addLight(type: .directional, rotation: Vector3(-0.6, -0.7, 0))
        scene.addMesh(
            name: "Cube",
            mesh: Primitives.cube(),
            material: BasicMaterial(color: Vector3(0.8, 0.2, 0.2))
        )
        return scene
    }

    var body: some View {
        SceneView(runtime: runtime)
    }
}
```

## Modules

`AtomicBase` is the engine. The other modules are optional and at an early stage. One you don't name in your target is never compiled.

| Product | What it adds |
| --- | --- |
| `AtomicBase` | Scene graph, assets, input, the rasterizer and the path tracer |
| `AtomicGravity`, `AtomicCollision` | Rigid bodies and collision queries |
| `AtomicDestruction`, `AtomicCloth` | Breakable objects and cloth |
| `AtomicAnimation` | Skeletons, clips and GPU skinning |
| `AtomicFPS` | First-person movement |
| `AtomicSound` | Positioned sound through Apple's PHASE |
| `AtomicEnvironment` | Wind and spreading fire |
| `AtomicTerrain` | Heightfield terrain |

## History

| | |
| --- | --- |
| ![A triangle with red, green and blue corners](docs/images/2025-08-triangle.webp) | ![Five spheres with blocky reflections](docs/images/2026-06-first-path-tracer.webp) |
| **August 2025.** The first triangle. | **June 2026.** The first path tracer, blocky reflections included. |
| ![The spheres at night over a polished floor lit by coloured lamps](docs/images/2026-06-reflections.webp) | ![The same scene among 240 coloured lamps](docs/images/2026-10-many-lights.webp) |
| **June 2026.** Reflections, bloom and particles. | **October 2026.** The same scene with 240 lights. |

Each picture was made by building that version of the engine and rendering with it.

## How it is made

Atomic is a personal project, and I build it with AI coding agents. I decide what the engine should do and how the result should look. The agents help write the code and its tests. Changes are checked against unit tests, reference images and performance baselines.

The API changes whenever my own projects need it to. Bug reports are welcome, but I can't promise support or a roadmap.

## License

[Apache License 2.0](LICENSE). Third-party data is listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
