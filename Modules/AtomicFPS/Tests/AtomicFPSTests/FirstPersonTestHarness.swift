import AtomicBase
import AtomicFPS
import CoreGraphics

/// A renderer that draws nothing: `RenderLoop.step` never renders, but the loop needs one.
@MainActor
final class HeadlessTestRenderer: Renderer {
    var isWireframeModeEnabled = false
    var hasPendingRenderResources: Bool { false }
    var wantsContinuousRendering: Bool { false }

    func updateDrawableSize(to size: CGSize) {}
    func clearResourceCache() {}
    func render(scene: Scene) {}
    func render(scene: Scene, cameraOverride: Node?) {}
}

/// One scene with one controlled node, driven headlessly: input goes in through a
/// `VirtualInputSource` on a private `Input` scope, and time advances in exact fixed steps.
@MainActor
final class FirstPersonHarness {
    static let fixedStep: Float = 1.0 / 60.0

    let input = Input()
    let source: VirtualInputSource
    let node = Node(name: "Viewer")
    let controller: FirstPersonControllerComponent
    private let loop = RenderLoop(renderer: HeadlessTestRenderer())
    private let scene = Scene()

    init(
        rig: FirstPersonCameraRig = FirstPersonCameraRig(),
        mode: FirstPersonNavigationMode,
        keyBindings: FirstPersonKeyBindings = .standard,
        lookActivation: FirstPersonLookActivation = .always,
        flySpeed: Float = 4,
        sprintMultiplier: Float = 3
    ) {
        source = VirtualInputSource(input: input)
        controller = FirstPersonControllerComponent(
            rig: rig,
            mode: mode,
            keyBindings: keyBindings,
            lookActivation: lookActivation,
            flySpeed: flySpeed,
            sprintMultiplier: sprintMultiplier,
            input: input
        )
        node.addComponent(controller)
        scene.root.addChild(node)
        loop.setScene(scene)
    }

    /// Advances `count` fixed steps with the currently held input.
    func step(_ count: Int = 1) {
        for _ in 0..<count {
            loop.step(fixedDeltaTime: Self.fixedStep)
        }
    }

    /// Holds `keys` for `count` fixed steps, then releases them.
    func hold(_ keys: [UInt16], for count: Int) {
        keys.forEach(source.keyDown)
        step(count)
        keys.forEach(source.keyUp)
    }
}

/// A small deterministic generator for scripted input (64-bit LCG, Knuth's MMIX constants).
struct ScriptedInputGenerator {
    private var state: UInt64

    init(seed: UInt64) {
        state = seed
    }

    mutating func next() -> UInt64 {
        state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return state >> 33
    }

    mutating func unit() -> Float {
        Float(next() % 10_000) / 10_000
    }
}
