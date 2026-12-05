import CoreServices
import Foundation

/// FSEvents covers nested albums. Ignore analysis sidecars when deciding to reindex.
final class MusicFolderWatcher {
    private var stream: FSEventStreamRef?
    private let audioExtensions: Set<String> = ["mp3", "flac", "wav", "ogg", "aiff", "aif", "m4a", "aac", "alac"]
    private let filePath: String?
    private let changed: () -> Void

    init?(url: URL, changed: @escaping () -> Void) {
        let isFolder = (try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true
        let watched = isFolder ? url : url.deletingLastPathComponent()
        self.filePath = isFolder ? nil : url.standardizedFileURL.path
        self.changed = changed
        var context = FSEventStreamContext(version: 0, info: Unmanaged.passUnretained(self).toOpaque(),
                                           retain: nil, release: nil, copyDescription: nil)
        let flags = UInt32(kFSEventStreamCreateFlagFileEvents | kFSEventStreamCreateFlagUseCFTypes | kFSEventStreamCreateFlagWatchRoot)
        stream = FSEventStreamCreate(nil, { _, info, count, paths, flags, _ in
            guard let info else { return }
            let watcher = Unmanaged<MusicFolderWatcher>.fromOpaque(info).takeUnretainedValue()
            let names = Unmanaged<CFArray>.fromOpaque(paths).takeUnretainedValue() as? [String] ?? []
            for index in 0..<min(count, names.count) {
                if watcher.isMusicChange(path: names[index], flags: flags[index]) {
                    watcher.changed()
                    return
                }
            }
        }, &context, [watched.path] as CFArray, FSEventStreamEventId(kFSEventStreamEventIdSinceNow), 1, flags)
        guard let stream else { return nil }
        FSEventStreamSetDispatchQueue(stream, .main)
        if !FSEventStreamStart(stream) { return nil }
    }

    private func isMusicChange(path: String, flags: FSEventStreamEventFlags) -> Bool {
        let hierarchyChange = UInt32(kFSEventStreamEventFlagMustScanSubDirs | kFSEventStreamEventFlagRootChanged)
        if flags & hierarchyChange != 0 { return true }
        if let filePath { return URL(fileURLWithPath: path).standardizedFileURL.path == filePath }
        if flags & UInt32(kFSEventStreamEventFlagItemIsDir) != 0 {
            return flags & UInt32(kFSEventStreamEventFlagItemCreated | kFSEventStreamEventFlagItemRenamed | kFSEventStreamEventFlagItemRemoved) != 0
        }
        return audioExtensions.contains((path as NSString).pathExtension.lowercased())
    }

    deinit {
        if let stream {
            FSEventStreamStop(stream)
            FSEventStreamInvalidate(stream)
            FSEventStreamRelease(stream)
        }
    }
}
