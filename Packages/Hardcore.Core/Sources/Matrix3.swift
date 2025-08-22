import Foundation

/// A 3x3 matrix for normal transformations.
public struct Matrix3 {
    public private(set) var columns: (Vector3, Vector3, Vector3)
    
    public init(_ col0: Vector3, _ col1: Vector3, _ col2: Vector3) {
        self.columns = (col0, col1, col2)
    }
}
