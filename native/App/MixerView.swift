import SwiftUI

private func timeLabel(_ seconds: Double) -> String {
    let total = max(0, Int(seconds.rounded(.down)))
    return String(format: "%d:%02d", total / 60, total % 60)
}

private func trackTitle(_ filename: String) -> String {
    let title = (filename as NSString).deletingPathExtension
    return title.isEmpty ? filename : title
}

struct MixerView: View {
    @ObservedObject var model: MixerModel

    var body: some View {
        HSplitView {
            MixerLibrary(model: model)
                .frame(minWidth: 220, idealWidth: 270, maxWidth: 310)
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    transport
                    MixerRoomView(snapshot: model.snapshot)
                    MixerSyncStatus(snapshot: model.snapshot, canResync: model.connected && !model.snapshot.tracks.isEmpty) {
                        model.send("resync")
                    }
                    MixerWaveformView(model: model)
                    ViewThatFits(in: .horizontal) {
                        HStack(alignment: .top, spacing: 10) {
                            MixerSpeakerControls(model: model).frame(minWidth: 245, maxWidth: .infinity)
                            MixerMotionControls(model: model).frame(minWidth: 202, maxWidth: .infinity)
                        }
                        VStack(alignment: .leading, spacing: 10) {
                            MixerSpeakerControls(model: model)
                            MixerMotionControls(model: model)
                        }
                    }
                    if !model.notice.isEmpty {
                        Label(model.notice, systemImage: "info.circle")
                            .font(.callout)
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                            .textSelection(.enabled)
                    }
                }
                .padding(20)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(minWidth: 400, idealWidth: 610, maxWidth: .infinity)
        }
        .frame(minWidth: 660, minHeight: 480)
        .tint(Color(red: 0.11, green: 0.49, blue: 0.41))
    }

    private var selectedTrack: MixerTrack? {
        model.snapshot.tracks.first { $0.path == model.selectedPath }
    }

    private var transport: some View {
        let s = model.snapshot
        let playing = s.state.lowercased() == "playing"
        let name = playing ? s.track : selectedTrack?.name ?? ""
        return VStack(alignment: .leading, spacing: 9) {
            HStack(spacing: 6) {
                Circle()
                    .fill(playing ? Color.green : Color.secondary.opacity(0.65))
                    .frame(width: 7, height: 7)
                Text(model.connected ? s.state.capitalized : "Engine offline")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
            }
            Text(name.isEmpty ? "Choose a track" : trackTitle(name))
                .font(.system(size: 25, weight: .semibold))
                .lineLimit(2)
                .textSelection(.enabled)
            if playing {
                HStack(spacing: 9) {
                    Text(timeLabel(s.position))
                    ProgressView(value: min(max(0, s.position), max(1, s.duration)), total: max(1, s.duration))
                        .accessibilityLabel("Track progress")
                    Text(timeLabel(s.duration))
                }
                .font(.caption.monospacedDigit())
                .foregroundStyle(.secondary)
            }
            HStack(spacing: 7) {
                Button { model.playSelected() } label: { Label("Play", systemImage: "play.fill") }
                    .buttonStyle(.borderedProminent)
                    .help("Play the selected track")
                    .keyboardShortcut(.return, modifiers: .command)
                    .disabled(!model.connected || selectedTrack == nil)
                Button { model.send("stop") } label: { Label("Stop", systemImage: "stop.fill") }
                    .keyboardShortcut(".", modifiers: .command)
                    .disabled(!model.connected)
                Button { model.send("sync") } label: { Label("Sync to phone", systemImage: "waveform") }
                    .disabled(!model.connected || s.tracks.isEmpty)
                Button { model.send("repeat", ["value": !s.repeatTrack]) } label: {
                    Image(systemName: "repeat.1")
                }
                .buttonStyle(.bordered)
                .tint(s.repeatTrack ? .accentColor : .secondary)
                .accessibilityLabel(s.repeatTrack ? "Turn repeat track off" : "Turn repeat track on")
                .help("Repeat the current track during local playback")
                .disabled(!model.connected)
            }
        }
    }
}

private struct MixerWaveformView: View {
    @ObservedObject var model: MixerModel
    @State private var seconds = 15

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Audio timing").font(.callout.weight(.semibold))
                Spacer()
                Picker("Time range", selection: $seconds) {
                    ForEach([1, 5, 15, 25], id: \.self) { value in
                        Text("\(value) s").tag(value)
                    }
                }
                .fixedSize()
                .onChange(of: seconds) { _, value in model.send("waveform_range", ["value": value]) }
            }
            if let waveform = model.snapshot.waveform {
                Text(String(format: "Last %.1f seconds →", waveform.seconds))
                    .font(.caption).foregroundStyle(.secondary)
                trace("Played", samples: waveform.played, color: .blue)
                trace("Microphone", samples: waveform.mic, color: .orange)
                Text("Amplitude envelopes, scaled separately. The microphone hears the room; Mac playback excludes the tracking band during sync.")
                    .font(.caption).foregroundStyle(.secondary)
            } else {
                Text("Start phone sync to see the audio traces.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            detectorView
        }
    }

    private func trace(_ label: String, samples: [Double], color: Color) -> some View {
        HStack(spacing: 8) {
            Text(label).font(.caption).frame(width: 70, alignment: .leading)
            Canvas { context, size in
                let peak = max(samples.max() ?? 0, 0.0001)
                let middle = size.height / 2
                var path = Path()
                for (index, value) in samples.enumerated() {
                    let x = size.width * CGFloat(index) / CGFloat(max(1, samples.count - 1))
                    let height = middle * CGFloat(value / peak)
                    path.move(to: CGPoint(x: x, y: middle - height))
                    path.addLine(to: CGPoint(x: x, y: middle + height))
                }
                context.stroke(path, with: .color(color), lineWidth: 1)
            }
            .frame(height: 42)
            .background(Color.secondary.opacity(0.07), in: RoundedRectangle(cornerRadius: 4))
            .accessibilityLabel("\(label) amplitude over the selected time range")
        }
    }

    @ViewBuilder private var detectorView: some View {
        if let detector = model.snapshot.detector {
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("Sync detector").font(.callout.weight(.semibold))
                    Spacer()
                    if let quality = detector.quality {
                        Text(String(format: "Quality %.1f / minimum %.1f", quality, detector.minQuality))
                            .font(.caption.monospacedDigit())
                    }
                }
                Text("Correlation in the 2–2.8 kHz tracking band, over the last 2 seconds")
                    .font(.caption).foregroundStyle(.secondary)
                if let quality = detector.candidateQuality {
                    Text(String(format: "Checking alternate position: %.0f / 15 s, quality %.1f", detector.candidateSeconds, quality))
                        .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                } else {
                    Text("Searching for a stronger position within ±8 seconds")
                        .font(.caption).foregroundStyle(.secondary)
                }
                if let bands = detector.envelopeBands {
                    Text("Time-pattern agreement in four phone bands")
                        .font(.caption).foregroundStyle(.secondary)
                    HStack(spacing: 8) {
                        ForEach(Array(bands.enumerated()), id: \.offset) { index, value in
                            VStack(spacing: 2) {
                                Text(String(format: "%+.2f", value)).monospacedDigit()
                                Text("\(2000 + index * 200)–\(2200 + index * 200) Hz")
                                    .foregroundStyle(.secondary)
                            }
                            .font(.caption2)
                            .frame(maxWidth: .infinity)
                        }
                    }
                    Text("Tracking requires agreement in at least three bands. Values near 1 indicate similar changes over time.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                Canvas { context, size in
                    var line = Path()
                    for (index, value) in detector.correlation.enumerated() {
                        let point = CGPoint(x: size.width * CGFloat(index) / CGFloat(max(1, detector.correlation.count - 1)),
                                            y: size.height * (1 - CGFloat(value)))
                        if index == 0 { line.move(to: point) } else { line.addLine(to: point) }
                    }
                    var centre = Path()
                    centre.move(to: CGPoint(x: size.width / 2, y: 0))
                    centre.addLine(to: CGPoint(x: size.width / 2, y: size.height))
                    context.stroke(centre, with: .color(.secondary.opacity(0.4)), lineWidth: 1)
                    context.stroke(line, with: .color(.purple), lineWidth: 1.5)
                }
                .frame(height: 60)
                .background(Color.secondary.opacity(0.07), in: RoundedRectangle(cornerRadius: 4))
                HStack { Text("−30 ms"); Spacer(); Text("0"); Spacer(); Text("+30 ms") }
                    .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                Text("Frequency levels: microphone and reference, 200–3,800 Hz")
                    .font(.caption).foregroundStyle(.secondary)
                bands("Reference", samples: detector.referenceBands, color: .blue)
                bands("Microphone", samples: detector.micBands, color: .orange)
                Text("Band levels are scaled separately. The peak shows the detector’s best match; quality below the minimum makes tracking coast.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            .padding(.top, 8)
        } else {
            Text("Sync detector appears after the phone is matched.")
                .font(.caption).foregroundStyle(.secondary).padding(.top, 8)
        }
    }

    private func bands(_ label: String, samples: [Double], color: Color) -> some View {
        HStack(spacing: 8) {
            Text(label).font(.caption).frame(width: 70, alignment: .leading)
            Canvas { context, size in
                guard !samples.isEmpty else { return }
                let width = size.width / CGFloat(samples.count)
                for (index, value) in samples.enumerated() {
                    let height = size.height * CGFloat(min(1, max(0, value)))
                    let rect = CGRect(x: CGFloat(index) * width + 2, y: size.height - height,
                                      width: max(1, width - 4), height: height)
                    context.fill(Path(rect), with: .color(color))
                }
            }
            .frame(height: 42)
            .background(Color.secondary.opacity(0.07), in: RoundedRectangle(cornerRadius: 4))
            .accessibilityLabel("\(label) frequency band levels")
        }
    }
}

private struct MixerLibrary: View {
    @ObservedObject var model: MixerModel

    private var matches: [MixerTrack] {
        let query = model.search.trimmingCharacters(in: .whitespacesAndNewlines)
        return query.isEmpty ? model.snapshot.tracks : model.snapshot.tracks.filter {
            $0.name.localizedCaseInsensitiveContains(query) || $0.path.localizedCaseInsensitiveContains(query)
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    Text("Library").font(.title2.weight(.semibold))
                    Spacer()
                    if model.snapshot.indexing { ProgressView().controlSize(.small) }
                    Menu {
                        Button("Open file or folder…") { model.chooseLibrary() }
                        Button("Rescan library") { model.rescan() }
                            .disabled(model.libraryURL == nil || !model.connected || model.snapshot.indexing)
                        Button("Reveal selection in Finder") { model.revealSelected() }
                            .disabled(model.selectedPath == nil)
                    } label: {
                        Image(systemName: "ellipsis.circle")
                    }
                    .menuStyle(.borderlessButton)
                    .menuIndicator(.hidden)
                    .fixedSize()
                    .accessibilityLabel("Library actions")
                }
                Button { model.chooseLibrary() } label: {
                    Label("Open file or folder…", systemImage: "folder")
                }
                HStack(spacing: 6) {
                    Image(systemName: "magnifyingglass").foregroundStyle(.secondary)
                    TextField("Search tracks", text: $model.search)
                        .textFieldStyle(.plain)
                    if !model.search.isEmpty {
                        Button { model.search = "" } label: { Image(systemName: "xmark.circle.fill") }
                            .buttonStyle(.plain)
                            .foregroundStyle(.secondary)
                            .accessibilityLabel("Clear search")
                    }
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 6)
                .background(.quaternary.opacity(0.6), in: RoundedRectangle(cornerRadius: 6))
            }
            .padding(14)
            Divider()
            if matches.isEmpty {
                VStack(spacing: 7) {
                    Image(systemName: model.snapshot.indexing ? "waveform" : "music.note.list")
                        .font(.title2).foregroundStyle(.secondary)
                    Text(model.snapshot.indexing ? "Indexing music…" :
                         model.snapshot.tracks.isEmpty ? "Open your music to begin." : "No matching tracks.")
                        .font(.callout).foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                List(selection: $model.selectedPath) {
                    ForEach(matches, id: \.path) { track in
                        let file = URL(fileURLWithPath: track.path)
                        HStack(spacing: 8) {
                            Image(systemName: track.path == model.snapshot.trackPath && model.snapshot.state == "playing"
                                  ? "waveform" : "music.note")
                                .frame(width: 16)
                                .foregroundStyle(.secondary)
                            VStack(alignment: .leading, spacing: 2) {
                                Text(trackTitle(track.name)).lineLimit(1)
                                Text(file.deletingLastPathComponent().lastPathComponent).lineLimit(1)
                                    .font(.caption).foregroundStyle(.secondary)
                            }
                            Spacer(minLength: 3)
                            if track.duration > 0 {
                                Text(timeLabel(track.duration)).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                            }
                        }
                        .padding(.vertical, 3)
                        .tag(track.path)
                        .contentShape(Rectangle())
                        .onTapGesture(count: 2) {
                            model.selectedPath = track.path
                            model.playSelected()
                        }
                        .contextMenu {
                            Button("Play") {
                                model.selectedPath = track.path
                                model.playSelected()
                            }
                            Button("Reveal in Finder") {
                                model.selectedPath = track.path
                                model.revealSelected()
                            }
                        }
                        .help(track.path)
                    }
                }
                .listStyle(.inset)
            }
            Divider()
            HStack {
                Image(systemName: "folder").foregroundStyle(.secondary)
                Text(model.libraryURL?.lastPathComponent ?? "Library")
                    .lineLimit(1).help(model.libraryURL?.path ?? "")
                Spacer()
                Text("\(model.snapshot.tracks.count) \(model.snapshot.tracks.count == 1 ? "track" : "tracks")")
                    .monospacedDigit()
            }
            .font(.caption)
            .foregroundStyle(.secondary)
            .padding(.horizontal, 12)
            .padding(.vertical, 9)
        }
        .background(Color(nsColor: .controlBackgroundColor))
    }
}

private struct MixerSyncStatus: View {
    let snapshot: MixerSnapshot
    let canResync: Bool
    let resync: () -> Void

    private var stage: String {
        if !snapshot.syncStage.isEmpty { return snapshot.syncStage.capitalized }
        switch snapshot.state.lowercased() {
        case "listening", "matching", "acquiring", "calibrating": return snapshot.state.capitalized
        default: return "Idle"
        }
    }

    var body: some View {
        HStack(spacing: 9) {
            Image(systemName: "metronome")
            Text("Phone sync").font(.callout.weight(.semibold))
            Text(stage)
                .font(.callout)
                .foregroundStyle(.secondary)
            Spacer()
            if let error = snapshot.errorMs {
                GeometryReader { geometry in
                    let width = geometry.size.width
                    let offset = min(1, max(-1, error / 5))
                    ZStack(alignment: .leading) {
                        Capsule().fill(.secondary.opacity(0.19)).frame(height: 3)
                        Rectangle().fill(.secondary.opacity(0.65)).frame(width: 1, height: 10).offset(x: width / 2)
                        Circle().fill(abs(error) < 1 ? Color.green : Color.orange).frame(width: 7, height: 7)
                            .offset(x: 0.5 * (width - 7) * (1 + offset))
                    }
                    .frame(maxHeight: .infinity)
                }
                .frame(minWidth: 24, idealWidth: 80, maxWidth: 90, minHeight: 12)
                .accessibilityHidden(true)
                Text(String(format: "%+.1f ms", error)).font(.caption.monospacedDigit())
            }
            Button(action: resync) { Image(systemName: "arrow.triangle.2.circlepath") }
                .accessibilityLabel("Resync to phone")
                .help("Listen for the phone again")
                .disabled(!canResync)
        }
        .help("Phone timing error. The centre of the scale is zero, with 5 ms on each side.")
    }
}
