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

    /// `appState.init` restored the launch project synchronously; if one is active, open the workspace
    /// at launch and suppress the welcome window (no welcome flash, no second window). Otherwise the
    /// welcome window opens.
    private var opensWorkspaceAtLaunch: Bool {
        appState.projectSession != nil
    }

    var body: some SwiftUI.Scene {
        Window("Welcome", id: AtomicEditorWindowID.welcome) {
            AtomicEditorRootView(appState: appState)
        }
        .windowStyle(.hiddenTitleBar)
        .windowResizability(.contentSize)
        .defaultLaunchBehavior(opensWorkspaceAtLaunch ? .suppressed : .presented)

        WindowGroup("AtomicEditor", id: AtomicEditorWindowID.workspace) {
            AtomicEditorWorkspaceWindow(appState: appState)
        }
        .defaultLaunchBehavior(opensWorkspaceAtLaunch ? .presented : .suppressed)
        .commands {
            AtomicEditorCommands(appState: appState)
        }
    }
}

enum AtomicEditorWindowID {
    static let welcome = "welcome"
    static let workspace = "workspace"
}
