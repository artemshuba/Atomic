import simd

/// Looks for the shortest way around the obstacles between a source and the listener.
///
/// It pulls a string tight around the obstacles in several half-planes that meet in the straight line. The shortest
/// string gives the loss. The direction is a mean over all strings, so it does not jump when another side becomes the
/// shortest.
///
/// Each obstacle counts as convex: a string never passes through a hole in one mesh, but does between two meshes.
struct SoundPathFinder {
    /// A place in a half-plane: metres along the straight line, and metres away from it.
    private typealias Place = SIMD2<Float>

    /// Half-planes around the straight line. An edge between two of them is missed by less than 1% of its distance.
    private static let directionCount = 24
    /// A string that meets more obstacles than this counts as closed.
    private static let mostObstacles = 8
    /// Tolerance, as a share of the straight way.
    private static let tolerance: Float = 1e-4

    let obstacles: [SoundObstacle]

    func path(from source: SIMD3<Float>, to listener: SIMD3<Float>) -> SoundPath {
        let length = simd_distance(source, listener)
        let blockers = obstacles.indices.filter { obstacles[$0].hit(from: source, to: listener) != nil }
        guard length > 0, !blockers.isEmpty else { return .free }

        let along = (listener - source) / length
        let first = simd_normalize(simd_cross(along, abs(along.y) < 0.9 ? SIMD3(0, 1, 0) : SIMD3(1, 0, 0)))
        let second = simd_cross(along, first)
        var shortest = Float.infinity
        var arrival = SIMD3<Float>.zero
        for index in 0..<Self.directionCount {
            let angle = 2 * Float.pi * Float(index) / Float(Self.directionCount)
            let away = first * cos(angle) + second * sin(angle)
            guard let string = string(from: source, along: along, away: away, length: length, blockers: blockers)
            else { continue }

            let detour = max(0, zip(string, string.dropFirst()).reduce(-length) { $0 + simd_distance($1.0, $1.1) })
            shortest = min(shortest, detour)
            let last = string[string.count - 2] - listener
            // High notes tell the ears where a sound comes from.
            arrival += simd_normalize(last) * SoundLoss(detour: detour).high
        }

        let through = blockers.reduce(SoundLoss.none) { $0 * obstacles[$1].transmission }
        guard shortest.isFinite else { return .blocked(through: through, around: nil) }

        let direction = simd_length(arrival) > Self.tolerance ? simd_normalize(arrival) : -along
        return .blocked(through: through, around: SoundDetour(length: shortest, direction: direction))
    }

    /// The corners of the tight string in one half-plane, from the source to the listener. Nil if it cannot be pulled.
    private func string(
        from source: SIMD3<Float>, along: SIMD3<Float>, away: SIMD3<Float>, length: Float, blockers: [Int]
    ) -> [SIMD3<Float>]? {
        var met = blockers
        var places: [Place] = []
        var next = 0
        while met.count <= Self.mostObstacles {
            for index in met[next...] {
                guard addSection(
                    of: obstacles[index], from: source, along: along, away: away, length: length, to: &places)
                else { return nil }
            }
            next = met.count

            guard let hull = hull(places, length: length) else { return nil }

            let corners = hull.map { source + along * $0.x + away * $0.y }
            let others = obstacles.indices.filter { index in
                !met.contains(index) && zip(corners, corners.dropFirst()).contains { start, end in
                    obstacles[index].hit(from: start, to: end) != nil
                }
            }
            if others.isEmpty { return corners }

            met += others
        }

        return nil
    }

    /// Adds the places where the half-plane cuts the triangles of an obstacle. Returns false if the source or the
    /// listener is inside.
    private func addSection(
        of obstacle: SoundObstacle, from source: SIMD3<Float>, along: SIMD3<Float>, away: SIMD3<Float>, length: Float,
        to places: inout [Place]
    ) -> Bool {
        let normal = simd_cross(along, away), edge = length * Self.tolerance
        let level = simd_dot(source, normal)
        func cut(
            _ start: SIMD3<Float>, _ startSide: Float, _ end: SIMD3<Float>, _ endSide: Float
        ) -> Place? {
            guard (startSide < 0) != (endSide < 0) else { return nil }

            let offset = start + (end - start) * (startSide / (startSide - endSide)) - source
            return Place(simd_dot(offset, along), simd_dot(offset, away))
        }

        for (a, b, c) in obstacle.triangles {
            let sideA = simd_dot(a, normal) - level, sideB = simd_dot(b, normal) - level
            let sideC = simd_dot(c, normal) - level
            let cutAB = cut(a, sideA, b, sideB), cutBC = cut(b, sideB, c, sideC)
            // A plane that cuts a triangle cuts exactly two of its sides.
            guard let start = cutAB ?? cutBC, let end = cutAB == nil || cutBC == nil ? cut(c, sideC, a, sideA) : cutBC
            else { continue }

            // Keep the part on this side of the straight line, with the place where it crosses.
            if start.y >= 0 { places.append(start) }
            if end.y >= 0 { places.append(end) }
            guard (start.y < 0) != (end.y < 0) else { continue }

            let crossing = start.x + (end.x - start.x) * (start.y / (start.y - end.y))
            guard crossing >= -edge, crossing <= length + edge else { return false }

            places.append(Place(crossing, 0))
        }
        return true
    }

    /// Wraps the string around the places. Nil if it does not reach the listener.
    private func hull(_ places: [Place], length: Float) -> [Place]? {
        let end = Place(length, 0)
        var string = [Place.zero]
        while string.count <= places.count + 1 {
            let current = string[string.count - 1]
            var next = end
            for place in places where place != current {
                let ahead = next - current, candidate = place - current
                let turn = ahead.x * candidate.y - ahead.y * candidate.x
                let isFurther = turn == 0 && simd_length_squared(candidate) > simd_length_squared(ahead)
                if turn > 0 || isFurther && next != end { next = place }
            }
            string.append(next)
            if next == end { return string }
        }

        return nil
    }
}
