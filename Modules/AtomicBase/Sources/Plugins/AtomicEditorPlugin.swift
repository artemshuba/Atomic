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

/// Registration surface handed to an ``AtomicEditorPlugin`` when it is loaded by the editor.
///
/// Keep this API intentionally small: plug-ins can extend asset loading today, while richer editor
/// document hooks can be added without changing the core scene/runtime model.
@MainActor
public final class AtomicEditorPluginRegistrationContext {
    private var assetLoaders: [any AssetLoader] = []
    private var packageImporters: [any AtomicAssetPackageImporter] = []

    /// Creates an empty registration context.
    public init() {}

    /// Registers an asset loader contributed by the plug-in.
    public func registerAssetLoader(_ loader: any AssetLoader) {
        assetLoaders.append(loader)
    }

    /// Registers a package importer (e.g. a `.pak` content importer) contributed by the plug-in.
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
