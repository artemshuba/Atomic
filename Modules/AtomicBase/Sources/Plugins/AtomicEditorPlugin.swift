import Foundation

/// Version of the in-process Atomic editor plug-in ABI expected by this build.
public enum AtomicEditorPluginAPIVersion {
    /// The only plug-in API version accepted by this build of Atomic Editor.
    public static let current = 1
}

/// Static metadata used by the editor to identify and route an in-process plug-in.
public struct AtomicEditorPluginDescriptor: Equatable, Sendable {
    /// Stable reverse-DNS identifier used to de-duplicate and update installed plug-ins.
    public var identifier: String

    /// Human-readable name shown in editor diagnostics and installation prompts.
    public var displayName: String

    /// Plug-in version string shown to users during installation and update prompts.
    public var version: String

    /// Plug-in ABI version. It must match ``AtomicEditorPluginAPIVersion/current``.
    public var apiVersion: Int

    /// Lowercase document extensions this plug-in contributes support for, without leading dots.
    public var supportedDocumentExtensions: Set<String>

    /// Creates a descriptor for an editor plug-in.
    ///
    /// - Parameters:
    ///   - identifier: Stable reverse-DNS identifier used for replacement/update matching.
    ///   - displayName: Human-readable name shown in editor UI.
    ///   - version: Plug-in version string.
    ///   - apiVersion: Plug-in ABI version. Defaults to the current editor API version.
    ///   - supportedDocumentExtensions: Document extensions supported by the plug-in.
    public init(
        identifier: String,
        displayName: String,
        version: String,
        apiVersion: Int = AtomicEditorPluginAPIVersion.current,
        supportedDocumentExtensions: Set<String> = []
    ) {
        self.identifier = identifier
        self.displayName = displayName
        self.version = version
        self.apiVersion = apiVersion
        self.supportedDocumentExtensions = Set(
            supportedDocumentExtensions.map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() }
        )
    }
}

/// What a plug-in scene action receives when the user invokes it.
///
/// Deliberately minimal and generic: the engine says nothing about what an action does with the
/// scene. Exporting to a host-specific format, running an audit, and generating a report are all
/// the same shape from the editor's side.
@MainActor
public struct AtomicEditorPluginSceneActionContext {
    /// The scene currently open in the editor, live — not a copy.
    public let scene: Scene

    /// On-disk location of the open scene document, when it has one (unsaved scenes have none).
    /// An exporter typically derives its default output path from this.
    public let sceneURL: URL?

    /// Root of the open project package, when a project is open.
    public let projectURL: URL?

    private let sceneDidChangeHandler: @MainActor (String?) -> Void

    /// Creates an action context. The editor builds this; plug-ins receive it.
    ///
    /// - Parameter sceneDidChange: Editor-supplied reconciliation hook. It defaults to a no-op so a
    ///   host constructing a context outside the editor (tests, tooling) need not supply one.
    public init(
        scene: Scene,
        sceneURL: URL?,
        projectURL: URL?,
        sceneDidChange: @escaping @MainActor (String?) -> Void = { _ in }
    ) {
        self.scene = scene
        self.sceneURL = sceneURL
        self.projectURL = projectURL
        self.sceneDidChangeHandler = sceneDidChange
    }

    /// Declares that this action mutated the scene, so the editor reconciles the state it derives
    /// from the scene graph: the hierarchy outline, a redraw, and an undo entry.
    ///
    /// An action that only reads the scene must not call this. Reconciliation runs once after the
    /// action returns, not at the moment of the call, so mutating further afterwards is safe and
    /// calling it several times costs nothing — the last non-nil `actionName` wins.
    ///
    /// - Parameter actionName: Title for the undo entry ("Undo Import Map"). Defaults to the
    ///   action's own title when omitted.
    public func sceneDidChange(actionName: String? = nil) {
        sceneDidChangeHandler(actionName)
    }
}

/// An action a plug-in contributes to the editor, invoked with the current scene.
///
/// This is the outbound counterpart to ``AtomicEditorPluginRegistrationContext/registerAssetLoader(_:)``:
/// loaders bring data in, actions let plug-in code run over what the user has edited.
@MainActor
public struct AtomicEditorPluginSceneAction {
    /// Stable identifier, unique within the contributing plug-in. Used for menu identity and logs.
    public let identifier: String

    /// Menu title shown to the user.
    public let title: String

    /// Runs the action. Thrown errors are surfaced by the editor rather than crashing it.
    public let perform: @MainActor (AtomicEditorPluginSceneActionContext) throws -> Void

    /// Creates a scene action.
    public init(
        identifier: String,
        title: String,
        perform: @escaping @MainActor (AtomicEditorPluginSceneActionContext) throws -> Void
    ) {
        self.identifier = identifier
        self.title = title
        self.perform = perform
    }
}

/// Registration surface handed to an ``AtomicEditorPlugin`` when it is loaded by the editor.
///
/// Keep this API intentionally small: plug-ins can extend asset loading today, while richer editor
/// document hooks can be added without changing the core scene/runtime model.
@MainActor
public final class AtomicEditorPluginRegistrationContext {
    private var assetLoaders: [any AssetLoader] = []
    private var packageImporters: [any AtomicAssetPackageImporter] = []
    private var sceneActions: [AtomicEditorPluginSceneAction] = []

    /// Creates an empty registration context.
    public init() {}

    /// Registers an asset loader contributed by the plug-in.
    public func registerAssetLoader(_ loader: any AssetLoader) {
        assetLoaders.append(loader)
    }

    /// Registers a package importer contributed by the plug-in.
    public func registerPackageImporter(_ importer: any AtomicAssetPackageImporter) {
        packageImporters.append(importer)
    }

    /// Asset loaders registered by the plug-in during ``AtomicEditorPlugin/register(into:)``.
    public var registeredAssetLoaders: [any AssetLoader] {
        assetLoaders
    }

    /// Package importers registered by the plug-in during ``AtomicEditorPlugin/register(into:)``.
    public var registeredPackageImporters: [any AtomicAssetPackageImporter] {
        packageImporters
    }

    /// Registers an action the editor offers over the currently open scene.
    public func registerSceneAction(_ action: AtomicEditorPluginSceneAction) {
        sceneActions.append(action)
    }

    /// Convenience overload building the action inline.
    public func registerSceneAction(
        identifier: String,
        title: String,
        perform: @escaping @MainActor (AtomicEditorPluginSceneActionContext) throws -> Void
    ) {
        registerSceneAction(
            AtomicEditorPluginSceneAction(identifier: identifier, title: title, perform: perform))
    }

    /// Scene actions registered by the plug-in during ``AtomicEditorPlugin/register(into:)``.
    public var registeredSceneActions: [AtomicEditorPluginSceneAction] {
        sceneActions
    }
}

/// Principal type implemented by an in-process Atomic editor plug-in bundle.
///
/// A plug-in bundle should set `NSPrincipalClass` to a public `NSObject` subclass that conforms to
/// this protocol. The editor instantiates it after `Bundle.load()` and invokes ``register(into:)``.
/// Plug-ins must link against the `AtomicBase` runtime supplied by the running editor and must not
/// embed their own `AtomicBase.framework` or `libAtomicBase.dylib` copy in the plug-in bundle.
/// Production plug-ins should resolve `AtomicBase` through the editor app's `@rpath`, not through
/// `-undefined dynamic_lookup`.
@MainActor
public protocol AtomicEditorPlugin: AnyObject {
    /// Creates the plug-in principal object after its bundle has been loaded.
    init()

    /// Static plug-in metadata exposed by the loaded principal object.
    var descriptor: AtomicEditorPluginDescriptor { get }

    /// Registers editor/runtime extensions contributed by the plug-in.
    func register(into context: AtomicEditorPluginRegistrationContext) throws
}
