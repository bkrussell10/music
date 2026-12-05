import AppKit
import SwiftUI

@main
struct MiSyncApp: App {
    @NSApplicationDelegateAdaptor(MiSyncDelegate.self) private var delegate
    @StateObject private var model = MixerModel.shared
    @Environment(\.openWindow) private var openWindow

    var body: some Scene {
        Window("MiSync", id: "library") {
            MixerView(model: model)
                .onAppear {
                    model.showWindow = { openWindow(id: "library") }
                    model.start()
                }
        }
        .defaultSize(width: 960, height: 660)
        .commands {
            CommandGroup(after: .newItem) {
                Button("Choose Music…", action: model.chooseLibrary)
                    .keyboardShortcut("o")
                Button("Rescan Music", action: model.rescan)
                    .disabled(model.libraryURL == nil).keyboardShortcut("r")
            }
        }
        MenuBarExtra("MiSync", systemImage: "waveform") {
            Text(model.snapshot.track.isEmpty ? "MiSync" : model.snapshot.track)
            Text(model.snapshot.syncStage.isEmpty ? model.snapshot.state.capitalized : model.snapshot.syncStage)
            Divider()
            Button("Open Mixer") {
                openWindow(id: "library")
                NSApp.activate(ignoringOtherApps: true)
            }
            Button("Play Selected Track", action: model.playSelected)
                .disabled(model.snapshot.tracks.isEmpty)
            Button("Sync with Phone") { model.send("sync") }.disabled(model.snapshot.tracks.isEmpty)
            Button("Stop") { model.send("stop") }
            Divider()
            Button(model.snapshot.muted ? "Unmute MiSync" : "Mute MiSync") {
                model.send("mute", ["value": !model.snapshot.muted])
            }
            Button("Quit MiSync") { NSApp.terminate(nil) }
        }
    }
}

@MainActor
final class MiSyncDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        MixerModel.shared.start()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { false }

    func application(_ application: NSApplication, open urls: [URL]) {
        let model = MixerModel.shared
        model.start()
        for url in urls where url.scheme == "misync" {
            switch url.host {
            case "play": model.playSelected()
            case "stop": model.send("stop")
            case "sync": model.send("sync")
            default: model.openLibraryWindow()
            }
        }
    }

    func applicationWillTerminate(_ notification: Notification) { MixerModel.shared.close() }
}
