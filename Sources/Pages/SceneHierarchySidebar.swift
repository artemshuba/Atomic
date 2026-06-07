import SwiftUI
import AtomicFoundation

struct SceneHierarchySidebar: View {
    let scene: AtomicFoundation.Scene
    let selectedNode: Node?
    let onSelectScene: () -> Void
    let onSelectNode: (Node) -> Void

    @State private var expandedNodeIDs: Set<ObjectIdentifier> = []

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Image(systemName: "square.stack.3d.up")
                    .foregroundStyle(.secondary)
                Text("Scene")
                    .font(.headline)
                Spacer()
            }

            ScrollView {
                VStack(alignment: .leading, spacing: 4) {
                    Button {
                        onSelectScene()
                    } label: {
                        hierarchyRow(
                            title: "Scene",
                            systemImage: "square.stack.3d.up",
                            isSelected: selectedNode == nil,
                            depth: 0
                        )
                    }
                    .buttonStyle(.plain)

                    ForEach(visibleChildren(of: scene.root), id: \.stableID) { node in
                        SceneHierarchyNodeView(
                            node: node,
                            selectedNode: selectedNode,
                            expandedNodeIDs: $expandedNodeIDs,
                            onSelectNode: onSelectNode,
                            depth: 1
                        )
                    }
                }
                .frame(maxWidth: .infinity, alignment: .topLeading)
            }
        }
        .padding(12)
        .frame(maxHeight: .infinity, alignment: .topLeading)
        .background(.regularMaterial)
        .clipShape(RoundedRectangle(cornerRadius: 8))
        .shadow(color: .black.opacity(0.18), radius: 16, x: 0, y: 8)
    }
}

private struct SceneHierarchyNodeView: View {
    let node: Node
    let selectedNode: Node?
    @Binding var expandedNodeIDs: Set<ObjectIdentifier>
    let onSelectNode: (Node) -> Void
    let depth: Int

    var body: some View {
        let children = visibleChildren(of: node)
        let nodeID = ObjectIdentifier(node)
        let isExpanded = expandedNodeIDs.contains(nodeID)

        VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 4) {
                if children.isEmpty {
                    Spacer()
                        .frame(width: 16)
                } else {
                    Button {
                        toggle(nodeID)
                    } label: {
                        Image(systemName: isExpanded ? "chevron.down" : "chevron.right")
                            .font(.caption)
                            .frame(width: 16, height: 18)
                    }
                    .buttonStyle(.plain)
                    .help(isExpanded ? "Collapse" : "Expand")
                }

                Button {
                    onSelectNode(node)
                    if !children.isEmpty {
                        expandedNodeIDs.insert(nodeID)
                    }
                } label: {
                    hierarchyRow(
                        title: node.name,
                        systemImage: iconName(for: node),
                        isSelected: selectedNode === node,
                        depth: depth,
                        reservesDisclosureSpace: false
                    )
                }
                .buttonStyle(.plain)
            }

            if isExpanded {
                ForEach(children, id: \.stableID) { child in
                    SceneHierarchyNodeView(
                        node: child,
                        selectedNode: selectedNode,
                        expandedNodeIDs: $expandedNodeIDs,
                        onSelectNode: onSelectNode,
                        depth: depth + 1
                    )
                }
            }
        }
        .onAppear {
            if !children.isEmpty {
                expandedNodeIDs.insert(nodeID)
            }
        }
    }

    private func toggle(_ nodeID: ObjectIdentifier) {
        if expandedNodeIDs.contains(nodeID) {
            expandedNodeIDs.remove(nodeID)
        } else {
            expandedNodeIDs.insert(nodeID)
        }
    }
}

private func hierarchyRow(
    title: String,
    systemImage: String,
    isSelected: Bool,
    depth: Int,
    reservesDisclosureSpace: Bool = true
) -> some View {
    HStack(spacing: 8) {
        if reservesDisclosureSpace {
            Spacer()
                .frame(width: 16)
        }

        Image(systemName: systemImage)
            .foregroundStyle(.secondary)
            .frame(width: 16)

        Text(title)
            .lineLimit(1)
            .truncationMode(.middle)

        Spacer(minLength: 0)
    }
    .font(.system(size: 13))
    .padding(.leading, CGFloat(depth) * 12)
    .padding(.horizontal, 8)
    .padding(.vertical, 5)
    .frame(maxWidth: .infinity, alignment: .leading)
    .background(isSelected ? Color.accentColor.opacity(0.18) : Color.clear)
    .clipShape(RoundedRectangle(cornerRadius: 6))
    .contentShape(Rectangle())
}

private func visibleChildren(of node: Node) -> [Node] {
    node.children.filter { child in
        if child.name == "Selection Bounds" || child.name == "Viewer Debug Grid" {
            return false
        }
        return true
    }
}

private func iconName(for node: Node) -> String {
    if node.getComponent(CameraComponent.self) != nil {
        return "camera"
    }
    if node.getComponent(LightComponent.self) != nil {
        return "lightbulb"
    }
    if node.getComponent(MeshComponent.self) != nil {
        return "cube"
    }
    return "folder"
}

private extension Node {
    var stableID: ObjectIdentifier {
        ObjectIdentifier(self)
    }
}
