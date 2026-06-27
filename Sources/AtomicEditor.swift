//
//  AtomicEditor.swift
//  AtomicEditor
//
//  Created by Artem Shuba on 15/08/2025.
//

import SwiftUI
import OSLog

@main
struct AtomicEditor: App {
    var body: some SwiftUI.Scene {
        Window("Welcome", id: AtomicEditorWindowID.welcome) {
            AtomicEditorDocumentStartupWindow()
                .background(AtomicEditorLaunchProjectOpener())
        }
        .windowStyle(.hiddenTitleBar)
        .windowResizability(.contentSize)
        .defaultLaunchBehavior(.presented)
        .restorationBehavior(.disabled)

        DocumentGroup(allowCreating: true) { document in
            AtomicProjectDocumentWorkspace(document: document)
        } makeDocument: { configuration, context in
            try await AtomicProjectDocument(
                configuration: configuration,
                context: context
            )
        }
        .commands {
            AtomicEditorDocumentCommands()
        }
        // Seed a sensible initial size/position for new document windows. macOS then auto-restores each
        // document window's frame natively (state restoration is enabled for the DocumentGroup), so the
        // window remembers its size/position instead of opening at an arbitrary default.
        .defaultSize(width: 1280, height: 820)
        .defaultPosition(.center)
    }
}

enum AtomicEditorWindowID {
    static let welcome = "welcome"
    static let workspace = "workspace"
}

private struct AtomicEditorLaunchProjectOpener: View {
    @Environment(\.dismissWindow) private var dismissWindow
    @Environment(\.openDocument) private var openDocument
    @State private var didHandleLaunchProject = false

    var body: some View {
        Color.clear
            .frame(width: 0, height: 0)
            .task {
                await openLaunchProjectIfNeeded()
            }
    }

    @MainActor
    private func openLaunchProjectIfNeeded() async {
        guard !didHandleLaunchProject,
              let projectURL = Self.launchProjectURL() else {
            return
        }

        didHandleLaunchProject = true
        do {
            try await openDocument(at: projectURL)
            dismissWindow(id: AtomicEditorWindowID.welcome)
        } catch {
            AtomicEditorLog.logger("Launch").error("Failed to open launch project: \(String(describing: error), privacy: .public)")
        }
    }

    private static func launchProjectURL() -> URL? {
        let arguments = ProcessInfo.processInfo.arguments
        guard let argumentIndex = arguments.firstIndex(of: "--open-project") else {
            return nil
        }

        let valueIndex = arguments.index(after: argumentIndex)
        guard arguments.indices.contains(valueIndex) else {
            return nil
        }

        return URL(fileURLWithPath: arguments[valueIndex])
    }
}
