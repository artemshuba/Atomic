//
//  RenderFeatureDecisionEvaluator.swift
//  AtomicBase
//
//  Created by Artem Shuba on 17/07/2025.
//

import Foundation

/// The gate inputs a backend already computed for one frame, captured for read-only diagnostics. The
/// evaluator turns these into typed ``RenderFeatureDecision``s (why a feature is on/off), so the
/// wire contract carries reason codes instead of a guessed pass-name inference. Backend-neutral: the
/// Metal renderer fills this in from its own gate booleans at capture time.
public struct RenderFeatureGateInputs: Sendable, Equatable {
    // Temporal anti-aliasing conjuncts.
    public var taaRequested: Bool
    public var sceneColorActive: Bool
    public var velocityReady: Bool
    public var taaResolveReady: Bool
    public var shadedView: Bool
    public var taaActive: Bool
    // HDR ordering (depends on TAA; may fall back if the format-matched pipeline fails to build).
    public var hdrOrderingActive: Bool
    // Screen-space GI conjuncts (depends on the full TAA/HDR chain).
    public var ssgiEnabled: Bool
    public var ssgiReady: Bool
    public var ssgiActive: Bool
    // Screen-space reflections (settings-level).
    public var ssrEnabled: Bool

    public init(
        taaRequested: Bool,
        sceneColorActive: Bool,
        velocityReady: Bool,
        taaResolveReady: Bool,
        shadedView: Bool,
        taaActive: Bool,
        hdrOrderingActive: Bool,
        ssgiEnabled: Bool,
        ssgiReady: Bool,
        ssgiActive: Bool,
        ssrEnabled: Bool
    ) {
        self.taaRequested = taaRequested
        self.sceneColorActive = sceneColorActive
        self.velocityReady = velocityReady
        self.taaResolveReady = taaResolveReady
        self.shadedView = shadedView
        self.taaActive = taaActive
        self.hdrOrderingActive = hdrOrderingActive
        self.ssgiEnabled = ssgiEnabled
        self.ssgiReady = ssgiReady
        self.ssgiActive = ssgiActive
        self.ssrEnabled = ssrEnabled
    }
}

/// Turns captured gate inputs into typed feature decisions. Pure and GPU-free, so it is unit-tested
/// directly. Mirrors the renderer's gate logic; the renderer supplies the actual computed booleans,
/// so the *state* is authoritative and only the *reason* is derived from which conjunct failed.
public enum RenderFeatureDecisionEvaluator {
    public static func evaluate(_ inputs: RenderFeatureGateInputs) -> [RenderFeatureDecision] {
        [
            taaDecision(inputs),
            hdrOrderingDecision(inputs),
            ssgiDecision(inputs),
            ssrDecision(inputs),
        ]
    }

    private static func taaDecision(_ i: RenderFeatureGateInputs) -> RenderFeatureDecision {
        let reason: RenderFeatureDecision.Reason
        if i.taaActive {
            reason = .enabled
        } else if !i.taaRequested {
            reason = .disabledBySettings
        } else if !i.shadedView {
            reason = .incompatibleMode
        } else if !i.sceneColorActive {
            reason = .missingInput
        } else if !i.velocityReady || !i.taaResolveReady {
            reason = .unsupportedCapability
        } else {
            reason = .internalFailure
        }
        return RenderFeatureDecision(feature: "temporalAntiAliasing", enabled: i.taaActive, reason: reason)
    }

    private static func hdrOrderingDecision(_ i: RenderFeatureGateInputs) -> RenderFeatureDecision {
        let reason: RenderFeatureDecision.Reason
        if i.hdrOrderingActive {
            reason = .enabled
        } else if !i.taaActive {
            reason = .missingInput // HDR ordering runs only under active TAA
        } else {
            reason = .fallbackSelected // TAA active but the format-matched opaque pipeline failed to build
        }
        return RenderFeatureDecision(feature: "hdrSceneColorOrdering", enabled: i.hdrOrderingActive, reason: reason)
    }

    private static func ssgiDecision(_ i: RenderFeatureGateInputs) -> RenderFeatureDecision {
        let reason: RenderFeatureDecision.Reason
        if i.ssgiActive {
            reason = .enabled
        } else if !i.ssgiEnabled {
            reason = .disabledBySettings
        } else if !i.taaActive || !i.hdrOrderingActive {
            reason = .missingInput // requires the full TAA + HDR chain
        } else if !i.ssgiReady {
            reason = .unsupportedCapability
        } else {
            reason = .internalFailure
        }
        return RenderFeatureDecision(feature: "screenSpaceGlobalIllumination", enabled: i.ssgiActive, reason: reason)
    }

    private static func ssrDecision(_ i: RenderFeatureGateInputs) -> RenderFeatureDecision {
        RenderFeatureDecision(
            feature: "screenSpaceReflections",
            enabled: i.ssrEnabled,
            reason: i.ssrEnabled ? .enabled : .disabledBySettings
        )
    }
}
