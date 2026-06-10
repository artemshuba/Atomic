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

            CommandMenu("Workspace") {
                Button("Toggle Scene Hierarchy") {
                    appState.workspaceCommandCenter.dispatch(.togglePanel(.sceneHierarchy))
                }
                .keyboardShortcut("1", modifiers: [.command, .option])
                .disabled(appState.projectSession == nil)

                Button("Toggle Inspector") {
                    appState.workspaceCommandCenter.dispatch(.togglePanel(.inspector))
                }
                .keyboardShortcut("i", modifiers: [.control, .command])
                .disabled(appState.projectSession == nil)

                Button("Toggle Renderer Stats") {
                    appState.workspaceCommandCenter.dispatch(.togglePanel(.rendererStats))
                }
                .keyboardShortcut("3", modifiers: [.command, .option])
                .disabled(appState.projectSession == nil)

                Divider()

                Menu("Create") {
                    Section("Primitives") {
                        Button("Cube") {
                            appState.workspaceCommandCenter.dispatch(.createSceneObject(.cube))
                        }

                        Button("Sphere") {
                            appState.workspaceCommandCenter.dispatch(.createSceneObject(.sphere))
                        }

                        Button("Plane") {
                            appState.workspaceCommandCenter.dispatch(.createSceneObject(.plane))
                        }
                    }

                    Section("Cameras") {
                        Button("Camera") {
                            appState.workspaceCommandCenter.dispatch(.createSceneObject(.camera))
                        }
                    }

                    Section("Lights") {
                        Button("Ambient Light") {
                            appState.workspaceCommandCenter.dispatch(.createSceneObject(.ambientLight))
                        }

                        Button("Directional Light") {
                            appState.workspaceCommandCenter.dispatch(.createSceneObject(.directionalLight))
                        }

                        Button("Point Light") {
                            appState.workspaceCommandCenter.dispatch(.createSceneObject(.pointLight))
                        }
                    }
                }
                .disabled(appState.projectSession == nil)

                Divider()

                Button("Duplicate Selected Object") {
                    appState.workspaceCommandCenter.dispatch(.duplicateSelection)
                }
                .keyboardShortcut("d")
                .disabled(appState.projectSession == nil)

                Button("Delete Selected Object") {
                    appState.workspaceCommandCenter.dispatch(.deleteSelection)
                }
                .keyboardShortcut(.delete, modifiers: [])
                .disabled(appState.projectSession == nil)
            }
        }
    }
}

enum AtomicEditorWindowID {
    static let welcome = "welcome"
    static let workspace = "workspace"
}
