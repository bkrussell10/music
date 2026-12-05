import AppIntents
import Foundation
import WidgetKit

struct MiSyncWidgetSnapshot: Codable, Equatable {
    let title: String
    let detail: String
    let isPlaying: Bool
    let isSyncing: Bool
    let isMuted: Bool
    let volume: Double

    static let idle = Self(title: "MiSync", detail: "Open your music library", isPlaying: false,
                           isSyncing: false, isMuted: false, volume: 1)
}

enum MiSyncWidgetCommand: String, AppEnum {
    case play, stop, sync, mute, quieter, louder, library

    static let typeDisplayRepresentation: TypeDisplayRepresentation = "Mixer action"
    static let caseDisplayRepresentations: [Self: DisplayRepresentation] = [
        .play: "Play", .stop: "Stop", .sync: "Sync", .mute: "Toggle mute",
        .quieter: "Volume down", .louder: "Volume up", .library: "Open library"
    ]
}

enum MiSyncWidgetBridge {
    static let kind = "MiSyncMixerWidget"
    static let requestName = Notification.Name("org.misync.MiSync.widget.request")

    static func replyName(_ id: UUID) -> Notification.Name {
        Notification.Name("org.misync.MiSync.widget.reply." + id.uuidString)
    }

#if !MISYNC_WIDGET
    @MainActor private static var current = MiSyncWidgetSnapshot.idle
    @MainActor private static var listener: NSObjectProtocol?
    @MainActor private static var handler: ((MiSyncWidgetCommand) -> Void)?
    @MainActor private static var pending: [MiSyncWidgetCommand] = []
    @MainActor private static var volumeReload: DispatchWorkItem?

    @MainActor static func install(_ action: @escaping (MiSyncWidgetCommand) -> Void) {
        handler = action
        if listener == nil {
            let center = DistributedNotificationCenter.default()
            listener = center.addObserver(forName: requestName, object: nil, queue: .main) { note in
                guard let token = note.object as? String, let id = UUID(uuidString: token) else { return }
                Task { @MainActor in
                    guard let data = try? JSONEncoder().encode(current),
                          let text = String(data: data, encoding: .utf8) else { return }
                    center.postNotificationName(replyName(id), object: text, userInfo: nil,
                                                deliverImmediately: true)
                }
            }
        }
        let queued = pending
        pending.removeAll()
        queued.forEach(action)
    }

    @MainActor static func dispatch(_ command: MiSyncWidgetCommand) {
        if let handler {
            handler(command)
        } else {
            pending.append(command)
        }
    }

    @MainActor static func publish(_ value: MiSyncWidgetSnapshot) {
        guard current != value else { return }
        let previous = current
        current = value
        volumeReload?.cancel()
        volumeReload = nil
        if previous.title == value.title && previous.detail == value.detail
            && previous.isPlaying == value.isPlaying && previous.isSyncing == value.isSyncing
            && previous.isMuted == value.isMuted {
            let reload = DispatchWorkItem { WidgetCenter.shared.reloadTimelines(ofKind: kind) }
            volumeReload = reload
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.25, execute: reload)
        } else {
            WidgetCenter.shared.reloadTimelines(ofKind: kind)
        }
    }
#endif
}

struct MiSyncMixerIntent: AudioPlaybackIntent {
    static let title: LocalizedStringResource = "Control MiSync"
    static let isDiscoverable = false
    static let openAppWhenRun = false

    @Parameter(title: "Action") var command: MiSyncWidgetCommand

    init() {}
    init(_ command: MiSyncWidgetCommand) { self.command = command }

    @MainActor func perform() async throws -> some IntentResult {
        // AudioPlaybackIntent executes inside the containing Mac app.
#if !MISYNC_WIDGET
        MiSyncWidgetBridge.dispatch(command)
#endif
        return .result()
    }
}
