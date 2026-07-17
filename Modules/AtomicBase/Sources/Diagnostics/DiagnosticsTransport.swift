//
//  DiagnosticsTransport.swift
//  AtomicBase
//
//  Created by Artem Shuba on 17/07/2025.
//

import Foundation
#if canImport(Darwin)
import Darwin
#endif

/// A failure in the local diagnostics transport (socket setup, framing, token, or IO).
public struct DiagnosticsTransportError: Error, CustomStringConvertible, Equatable {
    public let message: String
    public var description: String { message }
    init(_ message: String) { self.message = message }
}

/// Length-prefixed framing over a connected socket: a 4-byte big-endian length, then that many bytes.
/// Bounds every frame so a malformed peer cannot force unbounded allocation.
enum DiagnosticsFraming {
    /// Largest single frame accepted (16 MiB), matching the design's capture ring budget.
    static let maxFrameBytes = 16 * 1024 * 1024

    static func writeFrame(_ fd: Int32, _ payload: Data) throws {
        guard payload.count <= maxFrameBytes else {
            throw DiagnosticsTransportError("frame too large (\(payload.count) bytes)")
        }
        var header = UInt32(payload.count).bigEndian
        try withUnsafeBytes(of: &header) { try writeFully(fd, Data($0)) }
        try writeFully(fd, payload)
    }

    static func readFrame(_ fd: Int32) throws -> Data {
        let header = try readFully(fd, count: 4)
        let length = header.withUnsafeBytes { Int(UInt32(bigEndian: $0.load(as: UInt32.self))) }
        guard length <= maxFrameBytes else {
            throw DiagnosticsTransportError("frame too large (\(length) bytes)")
        }
        return length == 0 ? Data() : try readFully(fd, count: length)
    }

    static func writeFully(_ fd: Int32, _ data: Data) throws {
        var offset = 0
        try data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            let base = raw.bindMemory(to: UInt8.self).baseAddress!
            while offset < data.count {
                let written = write(fd, base + offset, data.count - offset)
                if written > 0 { offset += written }
                else if written == -1 && errno == EINTR { continue }
                else { throw DiagnosticsTransportError("socket write failed (errno \(errno))") }
            }
        }
    }

    static func readFully(_ fd: Int32, count: Int) throws -> Data {
        var buffer = Data(count: count)
        var offset = 0
        try buffer.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) in
            let base = raw.bindMemory(to: UInt8.self).baseAddress!
            while offset < count {
                let read = recv(fd, base + offset, count - offset, 0)
                if read > 0 { offset += read }
                else if read == 0 { throw DiagnosticsTransportError("peer closed connection early") }
                else if read == -1 && errno == EINTR { continue }
                else { throw DiagnosticsTransportError("socket read failed (errno \(errno))") }
            }
        }
        return buffer
    }
}

private func makeUnixSockaddr(path: String) throws -> sockaddr_un {
    var address = sockaddr_un()
    address.sun_family = sa_family_t(AF_UNIX)
    let maxPath = MemoryLayout.size(ofValue: address.sun_path)
    guard path.utf8.count < maxPath else {
        throw DiagnosticsTransportError("socket path too long (\(path.utf8.count) >= \(maxPath))")
    }
    _ = withUnsafeMutablePointer(to: &address.sun_path) { pointer in
        path.withCString { cString in
            strncpy(UnsafeMutableRawPointer(pointer).assumingMemoryBound(to: CChar.self), cString, maxPath - 1)
        }
    }
    return address
}

/// A local, read-only diagnostics server on a Unix-domain socket (`0600`), disabled unless a host
/// explicitly starts it. Each connection presents a shared token frame, then a request frame; the
/// ``@MainActor`` handler produces the response frame. One connection is served at a time — diagnostics
/// are low-frequency and one-shot. The engine never opens a network port; this is host policy.
public final class DiagnosticsEndpoint: @unchecked Sendable {
    private let socketPath: String
    private let token: String
    private let handler: @MainActor (Data) async -> Data
    private var listenFD: Int32 = -1
    private let queue = DispatchQueue(label: "atomic.diagnostics.endpoint")
    private var isRunning = false

    /// Creates an endpoint. It does not listen until ``start()``.
    /// - Parameters:
    ///   - socketPath: Unix socket path (local filesystem, `0600`).
    ///   - token: Shared secret a client must present before its request is served.
    ///   - handler: Produces a response frame for a request frame, on the main actor.
    public init(socketPath: String, token: String, handler: @escaping @MainActor (Data) async -> Data) {
        self.socketPath = socketPath
        self.token = token
        self.handler = handler
    }

    /// Binds and listens, then serves connections on a background queue. Throws on bind/listen failure.
    public func start() throws {
        unlink(socketPath)
        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else { throw DiagnosticsTransportError("socket() failed (errno \(errno))") }

        var address = try makeUnixSockaddr(path: socketPath)
        let bound = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                bind(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        guard bound == 0 else {
            close(fd)
            throw DiagnosticsTransportError("bind() failed (errno \(errno))")
        }
        chmod(socketPath, S_IRUSR | S_IWUSR) // 0600: owner only
        guard listen(fd, 4) == 0 else {
            close(fd)
            unlink(socketPath)
            throw DiagnosticsTransportError("listen() failed (errno \(errno))")
        }

        listenFD = fd
        isRunning = true
        queue.async { [weak self] in self?.acceptLoop() }
    }

    /// Stops listening and removes the socket file. Idempotent.
    public func stop() {
        isRunning = false
        if listenFD >= 0 {
            close(listenFD)
            listenFD = -1
        }
        unlink(socketPath)
    }

    private func acceptLoop() {
        while isRunning {
            let clientFD = accept(listenFD, nil, nil)
            if clientFD < 0 {
                if errno == EINTR { continue }
                break // listener closed
            }
            serve(clientFD)
            close(clientFD)
        }
    }

    private func serve(_ fd: Int32) {
        do {
            // Read both frames the client always sends before responding, so a bad token cannot race
            // the client's request write into a broken pipe.
            let presented = try DiagnosticsFraming.readFrame(fd)
            let request = try DiagnosticsFraming.readFrame(fd)
            guard String(decoding: presented, as: UTF8.self) == token else {
                try? DiagnosticsFraming.writeFrame(fd, Data(#"{"error":"unauthorized"}"#.utf8))
                return
            }
            let response = runOnMainActor { await self.handler(request) }
            try DiagnosticsFraming.writeFrame(fd, response)
        } catch {
            try? DiagnosticsFraming.writeFrame(fd, Data(#"{"error":"transport"}"#.utf8))
        }
    }

    /// Runs an async main-actor unit of work to completion from this background queue. The main actor
    /// does the work; this background thread only waits — the main thread is never blocked.
    private func runOnMainActor(_ body: @escaping @MainActor () async -> Data) -> Data {
        let semaphore = DispatchSemaphore(value: 0)
        let box = ResultBox()
        Task { @MainActor in
            box.value = await body()
            semaphore.signal()
        }
        semaphore.wait()
        return box.value
    }

    private final class ResultBox: @unchecked Sendable {
        var value = Data()
    }
}

/// A client for a ``DiagnosticsEndpoint``: connects, presents the token, sends one request frame, and
/// returns the response frame. Synchronous and blocking — intended for a CLI, not a hot path.
public enum DiagnosticsClient {
    /// Sends `request` to the endpoint at `socketPath` with `token` and returns the response bytes.
    public static func send(request: Data, toSocketPath socketPath: String, token: String) throws -> Data {
        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else { throw DiagnosticsTransportError("socket() failed (errno \(errno))") }
        defer { close(fd) }

        var address = try makeUnixSockaddr(path: socketPath)
        let connected = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                connect(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        guard connected == 0 else {
            throw DiagnosticsTransportError("connect() failed (errno \(errno)) — is the endpoint running?")
        }

        try DiagnosticsFraming.writeFrame(fd, Data(token.utf8))
        try DiagnosticsFraming.writeFrame(fd, request)
        return try DiagnosticsFraming.readFrame(fd)
    }
}
