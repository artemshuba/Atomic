//
//  AtomicEditor.swift
//  AtomicEditor
//
//  Created by Artem Shuba on 15/08/2025.
//

import SwiftUI

@main
struct AtomicEditor: App {
    var body: some SwiftUI.Scene {
        Window("Welcome", id: AtomicEditorWindowID.welcome) {
            AtomicEditorDocumentStartupWindow()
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
    }
}

enum AtomicEditorWindowID {
    static let welcome = "welcome"
    static let workspace = "workspace"
}
