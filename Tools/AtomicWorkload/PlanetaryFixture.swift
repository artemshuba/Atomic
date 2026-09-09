import AtomicBase
import Foundation
import Metal

/// Engine-owned workload content, deliberately outside the reusable library. Distances are km.
@MainActor
final class PlanetaryFixture {
    let scene: Scene
    let camera: Node
    let planet: Node
    let clouds: Node
    let profile: PlanetaryProfile
    private let assets: PlanetaryAssets?
    private(set) var auxiliaryBodies: [(node: Node, offset: Vector3D)] = []
    private(set) var originShiftCount = 0
    private(set) var maximumRebaseError: Double = 0
    private var lastShift = 0

    init(renderer: MetalRenderer, profile: PlanetaryProfile = .minimum, assets: PlanetaryAssets? = nil) throws {
        self.profile = profile
        self.assets = assets
        if (profile == .hostExtended) != (assets != nil) { throw CocoaError(.coderValueNotFound) }
        scene = Scene(environment: SceneEnvironment(background: .proceduralSky(ProceduralSky(
            zenithColor: .zero, horizonColor: .zero, groundColor: .zero,
            colorEncoding: .linear, sunDirection: Vector3(0, 0, 1),
            sunColor: Vector3(1, 1, 1), sunIntensity: 5))))
        camera = scene.addCamera(position: .zero, fov: 50, near: 0.1, far: 50_000)
        camera.getComponent(CameraComponent.self)?.aspect = 2560.0 / 1440.0
        if let assets {
            try PlanetarySurface.register(renderer: renderer)
            planet = scene.addMesh(name: "Planet", mesh: Primitives.cubeSphere(radius: 6_360, subdivisions: profile.subdivisions),
                                   material: PlanetarySurface.material(assets: assets))
        } else {
            planet = scene.addMesh(name: "Planet", mesh: Primitives.cubeSphere(radius: 6_360, subdivisions: profile.subdivisions),
                                   material: BasicMaterial(color: Vector3(0.08, 0.25, 0.5)))
        }
        scene.addLight(type: .directional, intensity: 3, rotation: Vector3(-0.3, 0.4, 0))
        let source = try ShaderMaterialSourceSupport.shaderMaterialHeader() + """

        fragment float4 workload_cloud(ShaderMaterialVertex in [[stage_in]]) {
            float density = smoothstep(0.35, 0.7, atomic_fbm(in.uv * 24.0, 4));
            return float4(float3(0.8, 0.85, 1.0), density * 0.18);
        }
        """
        let library = try renderer.device.makeLibrary(source: source, options: nil)
        try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
            shaderID: "atomic.workload.cloud", fragmentFunctionName: "workload_cloud", library: library))
        clouds = scene.addMesh(name: "Reduced cloud layer",
            mesh: Primitives.cubeSphere(radius: 6_375, subdivisions: 64),
            material: ShaderMaterial(shaderID: "atomic.workload.cloud",
                fallbackSurface: SurfaceProperties(baseColor: Vector3(0.8, 0.85, 1), transmission: 0.9),
                rasterBlendMode: .alphaBlend,
                reducedResolution: RendererReducedResolutionSettings(scale: 0.5, upsample: .bilinear)),
            castsShadows: false)
        if let assets {
            let prototype = Primitives.cubeSphere(radius: 500, subdivisions: 48)
            for index in 0..<8 {
                let angle = Double(index) * .pi / 4
                let offset = Vector3D(cos(angle) * 11_000, sin(angle) * 8_000, -2_000)
                let node = scene.addMesh(name: "Auxiliary \(index)", mesh: prototype,
                    material: BasicMaterial(color: Vector3(0.35 + Float(index) * 0.04, 0.3, 0.25)))
                auxiliaryBodies.append((node, offset))
            }
            scene.addMesh(name: "Backdrop", mesh: Primitives.cubeSphere(radius: 45_000, subdivisions: 24),
                material: ShaderMaterial(shaderID: "atomic.workload.backdrop",
                    textures: [.generated(assets.backdrop, colorEncoding: .linear)],
                    fallbackSurface: SurfaceProperties(baseColor: .zero), rasterBlendMode: .opaque, cullMode: .none),
                isSelectable: false, castsShadows: false)
        }
        renderer.atmosphere = RendererAtmosphereSettings(isEnabled: true, profile: AtmosphereProfile())
        update(measuredFrame: 0, measuredFrames: 10_000, renderer: renderer)
    }

    /// Cold evidence from the actual scene and bound source assets, outside the frame loop.
    func contentDescriptor() throws -> [String: Any] {
        guard let camera = camera.getComponent(CameraComponent.self) else { throw CocoaError(.coderValueNotFound) }
        let submission = SceneRenderCollector().collect(scene: scene, camera: camera)
        var textures: [String: Any] = [:]
        if let assets {
            for (name, asset, encoding) in [("albedo", assets.albedo, "sRGB"),
                ("surface", assets.surface, "linear"), ("emission", assets.emission, "linear"),
                ("backdrop", assets.backdrop, "linear")] {
                textures[name] = ["width": asset.width, "height": asset.height,
                    "pixelFormat": asset.pixelFormat.rawValue, "colorEncoding": encoding,
                    "sourceBytes": asset.bytes.count, "sha256": assets.hashes[name] ?? ""]
            }
        }
        return ["profile": profile.rawValue, "primarySubdivisions": profile.subdivisions,
            "sceneTriangles": submission.sceneTriangleCount, "sceneItems": submission.sceneItems.count,
            "uniqueMeshIDs": submission.activeMeshIDs.count,
            "activeTextureReferences": submission.activeTextureReferences.count, "textures": textures]
    }

    func update(measuredFrame: Int, measuredFrames: Int, renderer: MetalRenderer, absoluteShiftOverride: Int? = nil) {
        // Every hundredth of the run shifts the absolute Double coordinate system. Neither mesh
        // storage nor relative camera/object geometry changes because of this shift.
        let shift = absoluteShiftOverride ?? min(100, max(0, measuredFrame) * 100 / max(1, measuredFrames - 1))
        if shift != lastShift { originShiftCount += 1; lastShift = shift }
        let absoluteCenter = Vector3D(1e12 + Double(shift) * 131_072,
                                     -1e12 - Double(shift) * 65_536, 1e12)
        let phase = Double(max(0, measuredFrame)) / Double(max(1, measuredFrames - 1))
        // Two smooth overview/focus round trips, with a near-surface minimum altitude of 40 km.
        let distance = 6_400 + 13_600 * (0.5 + 0.5 * cos(phase * .pi * 4))
        let azimuth = phase * .pi * 0.5
        let offset = Vector3D(sin(azimuth) * distance, 0, cos(azimuth) * distance)
        let origin = absoluteCenter + offset
        let relative = Vector3.cameraRelative(world: absoluteCenter, origin: origin)
        maximumRebaseError = max(maximumRebaseError,
            abs(Double(relative.x) + offset.x), abs(Double(relative.z) + offset.z))
        planet.position = relative
        clouds.position = relative
        for body in auxiliaryBodies {
            body.node.position = Vector3.cameraRelative(world: absoluteCenter + body.offset, origin: origin)
        }
        // Forward Float depth loses shell separation if near stays at 0.1 km in the overview.
        // Keep near at one percent of the nearest cloud-shell clearance: enough depth precision,
        // while staying well in front of the surface throughout the overview/focus orbit.
        camera.getComponent(CameraComponent.self)?.near = Float(max(0.1, (distance - 6_375) * 0.01))
        camera.lookAt(target: relative)
        renderer.atmosphere.profile.planetCenter = relative
    }
}
