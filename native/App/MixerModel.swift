import AppKit
import AVFoundation
import Combine
import Foundation
import UniformTypeIdentifiers

struct MixerTrack: Decodable, Hashable {
    let path: String
    let name: String
    let duration: Double
}

struct MixerDevice: Decodable, Hashable {
    let id: Int
    let name: String
    let inputs: Int
    let outputs: Int
}

struct MixerOutput: Decodable, Hashable {
    let name: String
    var volume: Double
    var muted: Bool
}

struct MixerWaveform: Decodable {
    let played: [Double]
    let mic: [Double]
    let seconds: Double
}

struct MixerDetector: Decodable {
    let correlation: [Double]
    let micBands: [Double]
    let referenceBands: [Double]
    let quality: Double?
    let minQuality: Double
    let candidateSeconds: Double
    let candidateQuality: Double?
    let envelopeBands: [Double]?
}

struct MixerSnapshot {
    var tracks: [MixerTrack] = []
    var devices: [MixerDevice] = []
    var outputs: [MixerOutput] = []
    var state = "Starting"
    var track = "", trackPath = "", syncStage = "", libraryPath = "", layerName = ""
    var position = 0.0, duration = 0.0, volume = 1.0, motionDepth = 0.0, motionPeriod = 45.0
    var layerLevel = 1.0, pan = 0.0, phase = 0.0
    var errorMs: Double?
    var waveform: MixerWaveform?
    var detector: MixerDetector?
    var muted = false, layerEnabled = false, layerReady = false, indexing = false
    var repeatTrack = false
    var speakerLevels: [Double] = []

    mutating func update(_ data: MixerUpdate) {
        if let tracks = data.tracks { self.tracks = tracks }
        if let devices = data.devices { self.devices = devices }
        if let outputs = data.outputs { self.outputs = outputs }
        state = data.state ?? state
        track = data.track ?? track
        trackPath = data.trackPath ?? trackPath
        syncStage = data.syncStage ?? syncStage
        errorMs = data.errorMs
        waveform = data.waveform
        detector = data.detector
        position = data.position ?? position
        duration = data.duration ?? duration
        volume = data.volume ?? volume
        muted = data.muted ?? muted
        repeatTrack = data.repeatTrack ?? repeatTrack
        motionDepth = data.motionDepth ?? motionDepth
        motionPeriod = data.motionPeriod ?? motionPeriod
        layerLevel = data.layerLevel ?? layerLevel
        layerEnabled = data.layerEnabled ?? layerEnabled
        layerReady = data.layerReady ?? layerReady
        layerName = data.layerName ?? layerName
        pan = data.pan ?? pan
        phase = data.phase ?? phase
        speakerLevels = data.speakerLevels ?? speakerLevels
        libraryPath = data.libraryPath ?? libraryPath
        indexing = data.indexing ?? indexing
    }
}

struct MixerUpdate: Decodable {
    var tracks: [MixerTrack]?
    var devices: [MixerDevice]?
    var outputs: [MixerOutput]?
    var state, track, trackPath, syncStage, libraryPath, suggestedLibrary, layerName: String?
    var position, duration, errorMs, volume, motionDepth, motionPeriod, layerLevel, pan, phase: Double?
    var muted, layerEnabled, layerReady, indexing, repeatTrack: Bool?
    var speakerLevels: [Double]?
    var waveform: MixerWaveform?
    var detector: MixerDetector?
}

private struct BridgeEvent: Decodable {
    let event: String
    let state: MixerUpdate?
    let message: String?
    let path: String?
    let requestID: String?
    let cancelled: Bool?
    let ok: Bool?
    let count: Int?
}

@MainActor
final class MixerModel: ObservableObject {
    static let shared = MixerModel()

    @Published var snapshot = MixerSnapshot()
    @Published var selectedPath: String? {
        didSet {
            guard selectedPath != oldValue else { return }
            if let selectedPath { preferences.set(selectedPath, forKey: "selectedTrack") }
            if connected { publishWidget() }
        }
    }
    @Published var libraryURL: URL?
    @Published var notice = ""
    @Published var search = ""
    @Published var connected = false
    var showWindow: (() -> Void)?

    private let preferences = UserDefaults.standard
    private var process: Process?
    private var input: FileHandle?
    private let writer = DispatchQueue(label: "org.misync.engine.write")
    private var scopedURL: URL?
    private var watcher: MusicFolderWatcher?
    private var pendingScan: DispatchWorkItem?
    private var needsScan = false
    private var started = false
    private var stopping = false
    private var diagnostic = ""
    private var startupActions: [(String, [String: Any])] = []
    private var widgetActions: [MiSyncWidgetCommand] = []
    private var waitingTransport: String?
    private var waitingForLoad = false
    private var loadID: String?
    private var permissionPending: String?

    func start() {
        guard !started else { return }
        started = true
        MiSyncWidgetBridge.install { [weak self] in self?.widgetAction($0) }
        startEngine()
    }

    private func widgetAction(_ command: MiSyncWidgetCommand) {
        if command == .library { openLibraryWindow(); return }
        guard connected else { widgetActions.append(command); return }
        switch command {
        case .play: playSelected()
        case .stop: send("stop")
        case .sync: send("sync")
        case .mute: send("mute", ["value": !snapshot.muted])
        case .quieter: send("volume", ["value": max(0, snapshot.volume - 0.05)])
        case .louder: send("volume", ["value": min(1, snapshot.volume + 0.05)])
        case .library: break
        }
    }

    func openLibraryWindow() {
        NSApp.activate(ignoringOtherApps: true)
        showWindow?()
        NSApp.windows.first(where: { $0.canBecomeMain && $0.isVisible })?.makeKeyAndOrderFront(nil)
    }

    private func startEngine() {
        let bundle = Bundle.main
        guard let root = bundle.object(forInfoDictionaryKey: "MiSyncProjectRoot") as? String,
              let python = bundle.object(forInfoDictionaryKey: "MiSyncPythonPath") as? String,
              FileManager.default.isExecutableFile(atPath: python) else {
            engineFailed("MiSync could not find its Python environment. Run the Mac build script again from the project folder.")
            return
        }
        let base = URL(fileURLWithPath: root, isDirectory: true)
        let child = Process()
        child.executableURL = URL(fileURLWithPath: python)
        child.arguments = ["-u", "-B", base.appendingPathComponent("misync.py").path, "--gui-bridge"]
        child.currentDirectoryURL = base
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("MiSync")
        let cache = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0].appendingPathComponent("MiSync")
        do {
            for directory in [support, cache] {
                try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            }
        } catch {
            engineFailed(error.localizedDescription)
            return
        }
        var env = ProcessInfo.processInfo.environment
        env["MISYNC_SETTINGS_PATH"] = support.appendingPathComponent("settings.yaml").path
        env["MISYNC_CACHE_DIR"] = cache.path
        env["PATH"] = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
        child.environment = env
        let commands = Pipe(), events = Pipe(), errors = Pipe()
        child.standardInput = commands
        child.standardOutput = events
        child.standardError = errors
        self.process = child
        self.input = commands.fileHandleForWriting
        _ = fcntl(commands.fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1)
        child.terminationHandler = { [weak self] finished in
            DispatchQueue.main.async {
                guard let self, !self.stopping, self.process === finished else { return }
                let detail = self.diagnostic.isEmpty ? "Reopen MiSync to restart it." : self.diagnostic
                self.engineFailed("Audio engine stopped (exit \(finished.terminationStatus)). \(detail)")
            }
        }
        do {
            try child.run()
        } catch {
            engineFailed("Audio engine could not start. \(error.localizedDescription)")
            return
        }
        Self.lines(from: events.fileHandleForReading) { [weak self] line in
            do {
                let event = try JSONDecoder().decode(BridgeEvent.self, from: line)
                DispatchQueue.main.async { self?.receive(event) }
            } catch {
                DispatchQueue.main.async { self?.notice = "The audio engine sent an unreadable update. \(error.localizedDescription)" }
            }
        }
        Self.lines(from: errors.fileHandleForReading) { [weak self] line in
            guard let text = String(data: line, encoding: .utf8), !text.isEmpty else { return }
            DispatchQueue.main.async { self?.diagnostic = String(text.suffix(400)) }
        }
    }

    nonisolated private static func lines(from handle: FileHandle, consume: @escaping (Data) -> Void) {
        DispatchQueue.global(qos: .userInitiated).async {
            var buffer = Data()
            while true {
                let chunk = handle.availableData
                if chunk.isEmpty { break }
                buffer.append(chunk)
                while let end = buffer.firstIndex(of: 10) {
                    if end > buffer.startIndex { consume(Data(buffer[..<end])) }
                    buffer.removeSubrange(...end)
                }
            }
            if !buffer.isEmpty { consume(buffer) }
        }
    }

    private func engineFailed(_ message: String) {
        connected = false
        notice = message
        snapshot.state = "Engine unavailable"
        publishWidget()
    }

    private func receive(_ event: BridgeEvent) {
        guard !stopping else { return }
        if let message = event.message, event.event == "log" || event.event == "error" {
            notice = message
        }
        if event.event == "library", event.requestID == loadID, event.path == libraryURL?.path {
            loadID = nil
            waitingForLoad = false
            let action = waitingTransport
            waitingTransport = nil
            if event.cancelled == true { return }
            if event.ok == true && (event.count ?? 0) > 0 {
                notice = ""
                if let action {
                    if action == "play" { playSelected() } else { send(action) }
                }
            } else {
                notice = event.message ?? "No supported tracks were found in this location."
            }
            return
        }
        guard let state = event.state else { return }
        let wasConnected = connected
        var next = snapshot
        next.update(state)
        snapshot = next
        connected = true
        if !wasConnected {
            if libraryURL == nil { restoreLibrary(suggestion: state.suggestedLibrary) }
            else { rescan() }
            let actions = startupActions
            startupActions.removeAll()
            for (action, data) in actions { send(action, data) }
            let commands = widgetActions
            widgetActions.removeAll()
            for command in commands { widgetAction(command) }
        }
        if let tracks = state.tracks, !tracks.contains(where: { $0.path == selectedPath }) {
            let saved = preferences.string(forKey: "selectedTrack")
            selectedPath = tracks.first(where: { $0.path == saved })?.path ?? tracks.first?.path
        }
        if needsScan && safeToRescan {
            needsScan = false
            rescan()
        }
        publishWidget()
    }

    private var safeToRescan: Bool {
        connected && !snapshot.indexing && ["idle","stopped","ready","no audio"].contains(snapshot.state.lowercased())
    }

    func chooseLibrary() {
        let panel = NSOpenPanel()
        panel.title = "Choose music"
        panel.prompt = "Open"
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = ["mp3","flac","wav","ogg","aiff","aif","m4a","aac","alac"].compactMap { UTType(filenameExtension: $0) }
        panel.directoryURL = libraryURL.map { $0.hasDirectoryPath ? $0 : $0.deletingLastPathComponent() }
            ?? FileManager.default.urls(for: .musicDirectory, in: .userDomainMask).first
        if panel.runModal() == .OK, let url = panel.url { useLibrary(url, remember: true) }
    }

    private func restoreLibrary(suggestion: String?) {
        var stale = false
        if let data = preferences.data(forKey: "libraryBookmark") {
            for options: URL.BookmarkResolutionOptions in [[.withSecurityScope,.withoutUI], [.withoutUI]] {
                if let url = try? URL(resolvingBookmarkData: data, options: options, relativeTo: nil, bookmarkDataIsStale: &stale),
                   FileManager.default.fileExists(atPath: url.path) {
                    useLibrary(url, remember: stale)
                    return
                }
            }
        }
        let previous = preferences.string(forKey: "libraryPath")
        if let path = previous ?? suggestion, !path.isEmpty {
            let url = URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
            if FileManager.default.fileExists(atPath: url.path) { useLibrary(url, remember: true) }
            else if previous != nil { notice = "The saved music location is unavailable. Reconnect the drive or choose music." }
        }
    }

    private func useLibrary(_ url: URL, remember: Bool) {
        watcher = nil
        pendingScan?.cancel()
        needsScan = false
        scopedURL?.stopAccessingSecurityScopedResource()
        scopedURL = url.startAccessingSecurityScopedResource() ? url : nil
        libraryURL = url
        if remember {
            preferences.set(url.path, forKey: "libraryPath")
            let bookmark = (try? url.bookmarkData(options: [.withSecurityScope,.securityScopeAllowOnlyReadAccess], includingResourceValuesForKeys: nil, relativeTo: nil))
                ?? (try? url.bookmarkData(options: [], includingResourceValuesForKeys: nil, relativeTo: nil))
            preferences.set(bookmark, forKey: "libraryBookmark")
        }
        watcher = MusicFolderWatcher(url: url) { [weak self] in self?.filesChanged() }
        search = ""
        if connected { rescan() }
    }

    private func filesChanged() {
        pendingScan?.cancel()
        let job = DispatchWorkItem { [weak self] in
            guard let self else { return }
            if self.safeToRescan { self.rescan() } else { self.needsScan = true }
        }
        pendingScan = job
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5, execute: job)
    }

    func rescan() {
        guard let url = libraryURL else { chooseLibrary(); return }
        waitingForLoad = true
        let id = UUID().uuidString
        loadID = id
        send("load", ["path": url.path, "requestID": id])
    }

    func revealSelected() {
        guard let path = selectedPath else { return }
        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)])
    }

    func playSelected() {
        send("play", selectedPath.map { ["path": $0] } ?? [:])
    }

    func send(_ action: String, _ payload: [String: Any] = [:]) {
        guard connected else {
            if process?.isRunning == true || !started { startupActions.append((action,payload)) }
            return
        }
        if action == "stop" { waitingForLoad = false; waitingTransport = nil; permissionPending = nil }
        if ["play","sync","resync"].contains(action) {
            if waitingForLoad || snapshot.indexing { waitingTransport = action; return }
            if snapshot.tracks.isEmpty || libraryURL?.path != snapshot.libraryPath {
                notice = "Choose a music file or folder first."
                openLibraryWindow()
                return
            }
        }
        if ["sync","resync","calibrate"].contains(action) {
            switch AVCaptureDevice.authorizationStatus(for: .audio) {
            case .notDetermined:
                permissionPending = action
                AVCaptureDevice.requestAccess(for: .audio) { [weak self] granted in
                    DispatchQueue.main.async {
                        guard let self, self.permissionPending == action else { return }
                        self.permissionPending = nil
                        if granted { self.send(action, payload) } else { self.microphoneDenied() }
                    }
                }
                return
            case .authorized: break
            default: microphoneDenied(); return
            }
        }
        if let value = payload["value"] as? Double, action == "volume" { snapshot.volume = value }
        if let value = payload["value"] as? Bool, action == "mute" { snapshot.muted = value }
        write(action, payload)
    }

    private func microphoneDenied() {
        notice = "Allow MiSync to use the microphone in System Settings → Privacy & Security → Microphone to sync with a phone."
        openLibraryWindow()
    }

    private func write(_ action: String, _ payload: [String: Any]) {
        var command = payload
        command["action"] = action
        guard let handle = input, var data = try? JSONSerialization.data(withJSONObject: command) else { return }
        data.append(10)
        let bytes = data
        writer.async { [weak self] in
            do { try handle.write(contentsOf: bytes) }
            catch { DispatchQueue.main.async { self?.notice = "The audio engine connection closed." } }
        }
    }

    private func publishWidget() {
        let state = snapshot.state.lowercased()
        let syncing = !snapshot.syncStage.isEmpty || ["listening","matching","acquiring","syncing"].contains(state)
        let title = snapshot.track.isEmpty ? (snapshot.tracks.first(where: { $0.path == selectedPath })?.name ?? "MiSync") : snapshot.track
        let detail = snapshot.syncStage.isEmpty ? snapshot.state.capitalized : snapshot.syncStage
        MiSyncWidgetBridge.publish(MiSyncWidgetSnapshot(title: title, detail: detail, isPlaying: state == "playing",
                                                       isSyncing: syncing, isMuted: snapshot.muted, volume: snapshot.volume))
    }

    func close() {
        stopping = true
        watcher = nil
        pendingScan?.cancel()
        scopedURL?.stopAccessingSecurityScopedResource()
        MiSyncWidgetBridge.publish(MiSyncWidgetSnapshot(title: "MiSync", detail: "Ready", isPlaying: false,
                                                       isSyncing: false, isMuted: snapshot.muted, volume: snapshot.volume))
        if let handle = input { writer.sync { try? handle.close() } }
        input = nil
        if process?.isRunning == true { process?.terminate() }
    }
}
