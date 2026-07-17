//
//  RenderGraphInspectionSnapshot.swift
//  AtomicBase
//
//  Created by Artem Shuba on 17/07/2025.
//

import Foundation

/// A pure, closure-free read-only view of a compiled render graph, produced by
/// `RenderGraph.makeInspectionSnapshot(plan:)` right after compile and before execution. It carries
/// only inspectable data (names, order, culling, reads/writes, resource ownership/lifetime/aliasing,
/// dependency edges) — never the passes' `execute` closures or any GPU handle — so it is safe to
/// serialize. Formatted to `atomic.render-graph@1` JSON by ``RenderGraphInspector``.
public struct RenderGraphInspectionSnapshot: Sendable, Equatable {
    /// Whether a pass was scheduled or culled.
    public enum Disposition: String, Sendable, Equatable {
        case scheduled
        case culled
    }

    /// A declared pass and its scheduling outcome.
    public struct Pass: Sendable, Equatable {
        /// Pass name (stable id + label until typed ids exist).
        public var name: String
        /// Index in original declaration/add order.
        public var declarationIndex: Int
        /// Position in execution order, or `nil` if culled.
        public var executionIndex: Int?
        /// Scheduled or culled.
        public var disposition: Disposition
        /// Names of resources this pass reads.
        public var reads: [String]
        /// Names of resources this pass writes.
        public var writes: [String]
        /// Why a culled pass was dropped, when known (`nil` for scheduled passes).
        public var cullReason: String?

        /// Creates a pass view.
        public init(name: String, declarationIndex: Int, executionIndex: Int?, disposition: Disposition, reads: [String], writes: [String], cullReason: String?) {
            self.name = name
            self.declarationIndex = declarationIndex
            self.executionIndex = executionIndex
            self.disposition = disposition
            self.reads = reads
            self.writes = writes
            self.cullReason = cullReason
        }
    }

    /// A transient texture descriptor. `format`/`usage` are raw backend tokens; mip/sample/array are
    /// not yet modeled (memory accounting stays incomplete until they are).
    public struct Descriptor: Sendable, Equatable {
        public var width: Int
        public var height: Int
        public var format: UInt
        public var usage: UInt

        /// Creates a descriptor view.
        public init(width: Int, height: Int, format: UInt, usage: UInt) {
            self.width = width
            self.height = height
            self.format = format
            self.usage = usage
        }
    }

    /// A declared resource and its scheduling-derived lifetime/aliasing.
    public struct Resource: Sendable, Equatable {
        /// Resource name (stable id).
        public var name: String
        /// `"imported"` (externally owned) or `"transient"` (graph-owned).
        public var ownership: String
        /// Aliasable transient descriptor, if any.
        public var descriptor: Descriptor?
        /// First execution position that uses the resource, or `nil` if unused by any scheduled pass.
        public var firstExecutionIndex: Int?
        /// Last execution position that uses the resource.
        public var lastExecutionIndex: Int?
        /// Physical alias slot for a transient sharing memory with others, if assigned.
        public var aliasSlot: Int?

        /// Creates a resource view.
        public init(name: String, ownership: String, descriptor: Descriptor?, firstExecutionIndex: Int?, lastExecutionIndex: Int?, aliasSlot: Int?) {
            self.name = name
            self.ownership = ownership
            self.descriptor = descriptor
            self.firstExecutionIndex = firstExecutionIndex
            self.lastExecutionIndex = lastExecutionIndex
            self.aliasSlot = aliasSlot
        }
    }

    /// The dependency hazard an edge represents.
    public enum Hazard: String, Sendable, Equatable {
        /// A writer chained before a later writer of the same resource.
        case writeWrite
        /// A writer that a later pass reads.
        case writeRead
    }

    /// A dependency edge between two scheduled passes over one resource.
    public struct Edge: Sendable, Equatable {
        public var from: String
        public var to: String
        public var resource: String
        public var hazard: Hazard

        /// Creates an edge view.
        public init(from: String, to: String, resource: String, hazard: Hazard) {
            self.from = from
            self.to = to
            self.resource = resource
            self.hazard = hazard
        }
    }

    /// Passes in declaration order.
    public var passes: [Pass]
    /// Resources in declaration order.
    public var resources: [Resource]
    /// Dependency edges among scheduled passes.
    public var edges: [Edge]
    /// Number of physical transient slots the plan allocates.
    public var transientSlotCount: Int
    /// Typed feature activation/fallback decisions for this frame, if the capturer produced them.
    /// Empty when unavailable (the pure scheduling graph has no feature knowledge; a backend fills
    /// these in at capture time).
    public var featureDecisions: [RenderFeatureDecision]

    /// Creates a snapshot.
    public init(
        passes: [Pass],
        resources: [Resource],
        edges: [Edge],
        transientSlotCount: Int,
        featureDecisions: [RenderFeatureDecision] = []
    ) {
        self.passes = passes
        self.resources = resources
        self.edges = edges
        self.transientSlotCount = transientSlotCount
        self.featureDecisions = featureDecisions
    }
}

/// A typed record of whether a render feature was active this frame, and why not when disabled.
public struct RenderFeatureDecision: Sendable, Equatable {
    /// Reason a feature is in its state. Enabled features use ``enabled``.
    public enum Reason: String, Sendable, Equatable {
        case enabled
        case disabledBySettings
        case unsupportedCapability
        case missingInput
        case incompatibleMode
        case budgetExceeded
        case fallbackSelected
        case renderScaleBelowThreshold
        case internalFailure
    }

    /// Feature id (neutral engine name, e.g. `"temporalAntiAliasing"`, `"screenSpaceReflections"`).
    public var feature: String
    /// Whether the feature ran this frame.
    public var enabled: Bool
    /// Why it is in this state.
    public var reason: Reason

    /// Creates a feature decision.
    public init(feature: String, enabled: Bool, reason: Reason) {
        self.feature = feature
        self.enabled = enabled
        self.reason = reason
    }
}
