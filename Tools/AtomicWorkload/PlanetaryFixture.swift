import AtomicBase
import Metal

/// Engine-owned workload content, deliberately outside the reusable library. Distances are km.
@MainActor
final class PlanetaryFixture {
    let scene: Scene
    let camera: Node
    let planet: Node
    let clouds: Node
    private(set) var originShiftCount = 0
    private(set) var maximumRebaseError: Double = 0
    private var lastShift = 0

    init(renderer: MetalRenderer) throws {
        scene = Scene(environment: SceneEnvironment(background: .proceduralSky(ProceduralSky(
            zenithColor: .zero, horizonColor: .zero, groundColor: .zero,
            colorEncoding: .linear, sunDirection: Vector3(0, 0, 1),
            sunColor: Vector3(1, 1, 1), sunIntensity: 5))))
        camera = scene.addCamera(position: .zero, fov: 50, near: 0.1, far: 50_000)
        camera.getComponent(CameraComponent.self)?.aspect = 2560.0 / 1440.0
        planet = scene.addMesh(name: "Planet", mesh: Primitives.cubeSphere(radius: 6_360, subdivisions: 64),
                               material: BasicMaterial(color: Vector3(0.08, 0.25, 0.5)))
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
        renderer.atmosphere = RendererAtmosphereSettings(isEnabled: true, profile: AtmosphereProfile())
        update(measuredFrame: 0, measuredFrames: 10_000, renderer: renderer)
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
        camera.lookAt(target: relative)
        renderer.atmosphere.profile.planetCenter = relative
    }
}
