import SwiftUI

struct MixerFader: View {
    let title: String
    let value: Double
    let range: ClosedRange<Double>
    var format: (Double) -> String = { "\(Int(($0 * 100).rounded()))%" }
    let update: (Double) -> Void
    @State private var draft: Double?
    @State private var dragging = false
    @State private var sentAt = Date.distantPast

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack {
                Text(title)
                Spacer()
                Text(format(draft ?? value)).monospacedDigit().foregroundStyle(.secondary)
            }
            .font(.callout)
            Slider(value: Binding(get: { min(range.upperBound, max(range.lowerBound, draft ?? value)) },
                                  set: change), in: range, onEditingChanged: { editing in
                dragging = editing
                if !editing, let last = draft {
                    update(last)
                    draft = nil
                }
            })
            .accessibilityLabel(title)
            .accessibilityValue(format(draft ?? value))
        }
    }

    private func change(_ newValue: Double) {
        if dragging { draft = newValue }
        let now = Date()
        if !dragging || now.timeIntervalSince(sentAt) > 0.075 {
            update(newValue)
            sentAt = now
        }
    }
}

struct MixerMute: View {
    let target: String
    let muted: Bool
    let toggle: () -> Void

    var body: some View {
        Button(action: toggle) {
            Image(systemName: muted ? "speaker.slash.fill" : "speaker.wave.2.fill")
                .foregroundStyle(muted ? Color.orange : Color.secondary)
                .frame(width: 20)
        }
        .help((muted ? "Unmute " : "Mute ") + target)
        .accessibilityLabel((muted ? "Unmute " : "Mute ") + target)
    }
}

struct MixerDevicePicker: View {
    @ObservedObject var model: MixerModel
    @Environment(\.dismiss) private var dismiss
    @State private var selected = [Int]()
    @State private var changed = false

    private var devices: [MixerDevice] { model.snapshot.devices.filter { $0.outputs > 0 } }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Output devices").font(.headline)
            if devices.isEmpty {
                Text("No output devices available.").foregroundStyle(.secondary)
            } else {
                ScrollView {
                    VStack(alignment: .leading, spacing: 10) {
                        ForEach(devices, id: \.id) { device in
                            Toggle(device.name, isOn: Binding(get: { selected.contains(device.id) }, set: { on in
                                changed = true
                                if on && !selected.contains(device.id) { selected.append(device.id) }
                                if !on { selected.removeAll { $0 == device.id } }
                            }))
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(2)
                }
                .frame(height: min(230, CGFloat(devices.count) * 30))
            }
            Divider()
            HStack {
                Button("Cancel") { dismiss() }
                Spacer()
                Button("Apply") {
                    model.send("outputs", ["ids": selected])
                    dismiss()
                }
                .buttonStyle(.borderedProminent)
                .disabled(selected.isEmpty)
            }
        }
        .padding(16)
        .frame(width: 300)
        .onAppear {
            selectCurrentOutputs(in: devices)
            model.send("refresh")
        }
        .onChange(of: devices) { previous, current in
            if changed {
                selected = selected.compactMap { id in
                    guard let existing = previous.first(where: { $0.id == id }) else { return nil }
                    return (current.first { $0.id == id && $0.name == existing.name }
                        ?? current.first { $0.name == existing.name })?.id
                }
            } else {
                selectCurrentOutputs(in: current)
            }
        }
    }

    private func selectCurrentOutputs(in devices: [MixerDevice]) {
        selected = model.snapshot.outputs.compactMap { output in
            devices.first { $0.name == output.name }?.id
        }
    }
}

struct MixerSpeakerControls: View {
    @ObservedObject var model: MixerModel
    @State private var choosing = false

    var body: some View {
        GroupBox {
            VStack(alignment: .leading, spacing: 12) {
                HStack {
                    Text("Speakers").font(.headline)
                    Spacer()
                    Button("Choose…") { choosing = true }
                        .popover(isPresented: $choosing) { MixerDevicePicker(model: model) }
                }
                HStack(alignment: .bottom, spacing: 9) {
                    MixerFader(title: "Master volume", value: model.snapshot.volume, range: 0...1) {
                        model.send("volume", ["value": $0])
                    }
                    MixerMute(target: "master", muted: model.snapshot.muted) {
                        model.send("mute", ["value": !model.snapshot.muted])
                    }
                }
                if !model.snapshot.outputs.isEmpty { Divider() }
                ForEach(Array(model.snapshot.outputs.enumerated()), id: \.offset) { index, output in
                    HStack(alignment: .bottom, spacing: 9) {
                        MixerFader(title: "\(index + 1). \(output.name)", value: output.volume, range: 0...1) {
                            model.send("speaker", ["name": output.name, "volume": $0])
                        }
                        MixerMute(target: output.name, muted: output.muted) {
                            model.send("speaker", ["name": output.name, "muted": !output.muted])
                        }
                    }
                }
                Button("Calibrate speakers") { model.send("calibrate") }
                    .help("Play calibration tones and measure the delay for each speaker.")
            }
            .padding(7)
        }
        .disabled(!model.connected)
    }
}

struct MixerMotionControls: View {
    @ObservedObject var model: MixerModel

    var body: some View {
        GroupBox {
            VStack(alignment: .leading, spacing: 12) {
                Text("Room motion").font(.headline)
                Toggle("Add shaker", isOn: Binding(get: { model.snapshot.layerEnabled },
                                                  set: { model.send("shaker", ["value": $0]) }))
                    .toggleStyle(.switch)
                    .controlSize(.small)
                    .help("Play a shaker layer with the music.")
                MixerFader(title: "Added layer volume", value: model.snapshot.layerLevel, range: 0...1) {
                    model.send("layers", ["value": $0])
                }
                Divider()
                MixerFader(title: "Motion depth", value: model.snapshot.motionDepth, range: 0...1) {
                    model.send("motion", ["depth": $0])
                }
                .help("At zero the added sound stays centred. The original track keeps its stereo position.")
                MixerFader(title: "Cycle", value: model.snapshot.motionPeriod, range: 10...180,
                           format: { "\(Int($0.rounded())) s" }) {
                    model.send("motion", ["period": $0])
                }
                .help("Time for one movement cycle.")
            }
            .padding(7)
        }
        .disabled(!model.connected)
    }
}
