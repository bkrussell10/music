import SwiftUI
import WidgetKit

private struct MixerEntry: TimelineEntry {
    let date: Date
    let state: MiSyncWidgetSnapshot
}

// The extension asks the running mixer for a status snapshot. It retains the
// last answer in its own sandbox, so this works without an iCloud or app group.
@MainActor private final class SnapshotRequest {
    private let id = UUID()
    private let center = DistributedNotificationCenter.default()
    private let cacheKey = "lastMixerSnapshot"
    private var observer: NSObjectProtocol?
    private let completion: (MiSyncWidgetSnapshot) -> Void

    init(completion: @escaping (MiSyncWidgetSnapshot) -> Void) {
        self.completion = completion
    }

    func start() {
        observer = center.addObserver(forName: MiSyncWidgetBridge.replyName(id),
                                      object: nil, queue: .main) { [weak self] note in
            guard let text = note.object as? String,
                  let data = text.data(using: .utf8),
                  let value = try? JSONDecoder().decode(MiSyncWidgetSnapshot.self, from: data) else { return }
            Task { @MainActor in self?.finish(value) }
        }
        center.postNotificationName(MiSyncWidgetBridge.requestName, object: id.uuidString,
                                    userInfo: nil, deliverImmediately: true)
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.8) { self.finish(nil) }
    }

    private func finish(_ value: MiSyncWidgetSnapshot?) {
        guard let observer else { return }
        center.removeObserver(observer)
        self.observer = nil
        if let value {
            if let data = try? JSONEncoder().encode(value) {
                UserDefaults.standard.set(data, forKey: cacheKey)
            }
            completion(value)
        } else if let data = UserDefaults.standard.data(forKey: cacheKey),
                  let last = try? JSONDecoder().decode(MiSyncWidgetSnapshot.self, from: data) {
            completion(.init(title: last.title, detail: "Open your music library", isPlaying: false,
                             isSyncing: false, isMuted: last.isMuted, volume: last.volume))
        } else {
            completion(.idle)
        }
    }
}

private struct MixerProvider: TimelineProvider {
    func placeholder(in context: Context) -> MixerEntry {
        MixerEntry(date: Date(), state: .idle)
    }

    func getSnapshot(in context: Context, completion: @escaping (MixerEntry) -> Void) {
        if context.isPreview { completion(placeholder(in: context)); return }
        Task { @MainActor in
            SnapshotRequest { state in completion(MixerEntry(date: Date(), state: state)) }.start()
        }
    }

    func getTimeline(in context: Context, completion: @escaping (Timeline<MixerEntry>) -> Void) {
        getSnapshot(in: context) { entry in
            completion(Timeline(entries: [entry], policy: .after(Date().addingTimeInterval(15 * 60))))
        }
    }
}

private struct MixerWidgetView: View {
    @Environment(\.widgetFamily) private var family
    let state: MiSyncWidgetSnapshot
    private let accent = Color(red: 0.40, green: 0.90, blue: 0.76)

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Label("MiSync", systemImage: "waveform")
                    .font(.caption.weight(.semibold)).foregroundStyle(accent)
                Spacer()
                if family != .systemSmall {
                    Link(destination: URL(string: "misync://library")!) {
                        Image(systemName: "music.note.list").accessibilityLabel("Open music library")
                    }
                }
            }
            Text(state.title).font(.headline).lineLimit(1)
            Text(state.detail).font(.caption).foregroundStyle(.secondary).lineLimit(1)
            Spacer(minLength: 1)
            HStack(spacing: 7) {
                let active = state.isPlaying || state.isSyncing
                control(active ? .stop : .play, active ? "stop.fill" : "play.fill", active ? "Stop" : "Play")
                control(.sync, "waveform.badge.mic", "Start microphone sync")
                control(.mute, state.isMuted ? "speaker.slash.fill" : "speaker.wave.2.fill",
                        state.isMuted ? "Unmute" : "Mute")
                if family != .systemSmall {
                    Spacer(minLength: 2)
                    control(.quieter, "minus", "Volume down")
                    Text(state.volume.formatted(.percent.precision(.fractionLength(0))))
                        .font(.caption.monospacedDigit())
                    control(.louder, "plus", "Volume up")
                }
            }
            .controlSize(.small)
        }
        .widgetURL(URL(string: "misync://library"))
        .containerBackground(for: .widget) {
            LinearGradient(colors: [Color(red: 0.07, green: 0.16, blue: 0.17),
                                    Color(red: 0.07, green: 0.09, blue: 0.14)],
                           startPoint: .topLeading, endPoint: .bottomTrailing)
        }
        .foregroundStyle(.white)
    }

    private func control(_ command: MiSyncWidgetCommand, _ symbol: String, _ label: String) -> some View {
        Button(intent: MiSyncMixerIntent(command)) {
            Image(systemName: symbol).frame(minWidth: 16, minHeight: 18)
        }
        .buttonStyle(.bordered).tint(accent).accessibilityLabel(label)
    }
}

@main struct MiSyncWidget: Widget {
    var body: some WidgetConfiguration {
        StaticConfiguration(kind: MiSyncWidgetBridge.kind, provider: MixerProvider()) { entry in
            MixerWidgetView(state: entry.state)
        }
        .configurationDisplayName("MiSync")
        .description("Play music, start room sync, and adjust the mixer.")
        .supportedFamilies([.systemSmall, .systemMedium])
    }
}
