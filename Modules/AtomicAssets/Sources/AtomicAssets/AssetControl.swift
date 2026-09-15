import Foundation

/// A numeric control bound to a writable property of an asset. An editor still receives the same
/// version-1 numeric metadata; registration and generation no longer use string dictionary lookups.
public struct AssetControl<Content: Asset> {
    let parameter: (Content) -> AssetParameter
    let apply: (inout Content, Float) throws -> Void

    /// A floating-point property, with its default read from the registered asset instance.
    public static func float(_ id: String, title: String, value: WritableKeyPath<Content, Float>,
                             range: ClosedRange<Float>, step: Float = 0.01) -> Self {
        Self(parameter: { AssetParameter(id, title: title, default: $0[keyPath: value], range: range, step: step) },
             apply: { $0[keyPath: value] = $1 })
    }

    /// An integer property. Fractional input rounds to the nearest integer, away from zero at ties.
    /// Ranges must fit -2^24...2^24 so every permitted integer is exact in the Float wire protocol.
    /// Invalid ranges/defaults fail evaluation, before the component body runs.
    public static func integer(_ id: String, title: String, value: WritableKeyPath<Content, Int>,
                               range: ClosedRange<Int>) -> Self {
        Self(parameter: {
            AssetParameter(id, title: title, default: Float($0[keyPath: value]),
                           range: Float(range.lowerBound)...Float(range.upperBound), step: 1)
        }, apply: { instance, input in
            guard range.lowerBound >= -16_777_216, range.upperBound <= 16_777_216,
                  let integer = Int(exactly: input.rounded()) else {
                throw AssetPreviewError.invalid("Integer control '\(id)' must fit -2^24...2^24")
            }
            instance[keyPath: value] = integer
        })
    }
}
