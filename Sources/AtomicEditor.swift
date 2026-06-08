//
//  AtomicEditor.swift
//  AtomicEditor
//
//  Created by Artem Shuba on 15/08/2025.
//

import SwiftUI

@main
struct AtomicEditor: App {
    @State private var appState = AtomicEditorAppState()

    var body: some SwiftUI.Scene {
        Window("Welcome", id: AtomicEditorWindowID.welcome) {
            AtomicEditorRootView(appState: appState)
        }
        .windowStyle(.hiddenTitleBar)
        .windowResizability(.contentSize)
        .defaultLaunchBehavior(.presented)

        WindowGroup("AtomicEditor", id: AtomicEditorWindowID.workspace) {
            AtomicEditorWorkspaceWindow(appState: appState)
        }
        .defaultLaunchBehavior(.suppressed)
        .commands {
            CommandGroup(replacing: .saveItem) {
                Button("Save") {
                    appState.saveActiveProjectReportingError()
                }
                .keyboardShortcut("s")
                .disabled(!appState.canSaveActiveProject)

                Divider()

                Button("Close Project") {
                    appState.closeActiveProjectReportingError()
                }
                .keyboardShortcut("w", modifiers: [.command, .shift])
                .disabled(!appState.canCloseActiveProject)
            }
        }
    }
}

enum AtomicEditorWindowID {
    static let welcome = "welcome"
    static let workspace = "workspace"
}
