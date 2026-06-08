import Foundation
import Testing
@testable import AtomicEditor

@Suite("Recent Project Store")
struct RecentProjectStoreTests {
    @Test("Records most recent projects first and deduplicates by URL")
    func recordsMostRecentProjectsFirstAndDeduplicatesByURL() throws {
        let defaults = try makeDefaults()
        let firstDate = Date(timeIntervalSince1970: 1_800_000_000)
        let secondDate = Date(timeIntervalSince1970: 1_800_000_100)
        let firstProject = makeProject(name: "First")
        let secondProject = makeProject(name: "Second")
        let firstURL = URL(filePath: "/tmp/First.atomicproject")
        let secondURL = URL(filePath: "/tmp/Second.atomicproject")

        RecentProjectStore(userDefaults: defaults, now: { firstDate })
            .record(project: firstProject, at: firstURL)
        RecentProjectStore(userDefaults: defaults, now: { secondDate })
            .record(project: secondProject, at: secondURL)
        let entries = RecentProjectStore(userDefaults: defaults).load()

        #expect(entries.map(\.name) == ["Second", "First"])

        RecentProjectStore(userDefaults: defaults, now: { Date(timeIntervalSince1970: 1_800_000_200) })
            .record(project: firstProject, at: firstURL)
        let deduplicatedEntries = RecentProjectStore(userDefaults: defaults).load()

        #expect(deduplicatedEntries.map(\.name) == ["First", "Second"])
        #expect(deduplicatedEntries.count == 2)
    }

    @Test("Limits stored recent projects")
    func limitsStoredRecentProjects() throws {
        let defaults = try makeDefaults()
        let store = RecentProjectStore(userDefaults: defaults, now: { Date() }, limit: 2)

        store.record(project: makeProject(name: "One"), at: URL(filePath: "/tmp/One.atomicproject"))
        store.record(project: makeProject(name: "Two"), at: URL(filePath: "/tmp/Two.atomicproject"))
        store.record(project: makeProject(name: "Three"), at: URL(filePath: "/tmp/Three.atomicproject"))

        #expect(store.load().map(\.name) == ["Three", "Two"])
    }

    @Test("Removes missing recent project entries")
    func removesMissingRecentProjectEntries() throws {
        let defaults = try makeDefaults()
        let store = RecentProjectStore(userDefaults: defaults)
        let url = URL(filePath: "/tmp/Remove.atomicproject")

        store.record(project: makeProject(name: "Remove"), at: url)
        #expect(store.load().count == 1)

        store.remove(url: url)
        #expect(store.load().isEmpty)
    }

    @Test("Stores optional bookmark data for sandboxed recent projects")
    func storesOptionalBookmarkDataForSandboxedRecentProjects() throws {
        let defaults = try makeDefaults()
        let store = RecentProjectStore(userDefaults: defaults)
        let bookmarkData = Data([1, 2, 3, 4])

        store.record(
            project: makeProject(name: "Bookmarked"),
            at: URL(filePath: "/tmp/Bookmarked.atomicproject"),
            bookmarkData: bookmarkData
        )

        #expect(store.load().first?.bookmarkData == bookmarkData)
    }
}

private func makeDefaults() throws -> UserDefaults {
    let suiteName = "AtomicEditorTests.\(UUID().uuidString)"
    let defaults = try #require(UserDefaults(suiteName: suiteName))
    defaults.removePersistentDomain(forName: suiteName)
    return defaults
}

private func makeProject(name: String) -> AtomicEditorProject {
    AtomicEditorProject(
        metadata: AtomicEditorProject.Metadata(
            name: name,
            mainScenePath: AtomicEditorProject.Layout().defaultMainScenePath
        )
    )
}
