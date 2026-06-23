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
        // The app restores the last project itself (welcome → openWindow(workspace)); without this,
        // macOS *also* restores the previous session's workspace window at launch, producing two
        // windows of the same project (one stale, without a running renderer).
        .restorationBehavior(.disabled)
        .commands {
            AtomicEditorCommands(appState: appState)
        }
    }
}

enum AtomicEditorWindowID {
    static let welcome = "welcome"
    static let workspace = "workspace"
}
