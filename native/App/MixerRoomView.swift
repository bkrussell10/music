import SwiftUI

/// Positions show the selected output order. The halos show the layer mix sent by the engine.
struct MixerRoomView: View {
    let snapshot: MixerSnapshot

    private let ink = Color(red: 0.06, green: 0.12, blue: 0.14)
    private let accent = Color(red: 0.47, green: 0.92, blue: 0.80)

    private var hasStereoPair: Bool {
        guard snapshot.outputs.count == 1 else { return false }
        let name = snapshot.outputs[0].name
        return (snapshot.devices.first { $0.name == name && $0.outputs > 0 }?.outputs ?? 1) >= 2
    }

    private var playingLayer: Bool {
        snapshot.state.lowercased() == "playing" && snapshot.layerEnabled && snapshot.layerReady &&
        snapshot.layerLevel > 0 && !snapshot.muted && snapshot.volume > 0 &&
        snapshot.speakerLevels.contains { $0 > 0 }
    }

    private var layerStatus: String {
        if snapshot.state.lowercased() == "playing" && snapshot.layerEnabled && !snapshot.layerReady {
            return "Preparing shaker…"
        }
        return playingLayer ? "Added layer" : "Added layer idle"
    }

    private var arrangement: String {
        switch snapshot.outputs.count {
        case 0: return "No output selected"
        case 1: return hasStereoPair ? "Stereo output" : "Mono output"
        default: return "\(snapshot.outputs.count) outputs · clockwise from left"
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Label("Room mix", systemImage: "speaker.wave.2")
                    .font(.headline)
                Spacer()
                Text(arrangement)
                    .font(.caption)
                    .foregroundStyle(.white.opacity(0.73))
            }
            .padding(.horizontal, 15)
            .padding(.top, 12)

            Canvas { context, size in
                drawField(in: context, size: size)
            }
            .accessibilityHidden(true)
            .frame(height: 128)

            HStack(spacing: 6) {
                Circle().fill(playingLayer ? accent : .white.opacity(0.4)).frame(width: 7, height: 7)
                Text(layerStatus)
                Spacer()
                if playingLayer, snapshot.outputs.count > 1 || hasStereoPair {
                    Text(horizontalPosition)
                        .monospacedDigit()
                }
            }
            .font(.caption)
            .foregroundStyle(.white.opacity(0.83))
            .padding(.horizontal, 15)
            .padding(.bottom, 11)
        }
        .foregroundStyle(.white)
        .background(ink)
        .clipShape(RoundedRectangle(cornerRadius: 12))
        .help("The dot shows the position of the added layer. Speaker rings show its mix level at each output.")
        .accessibilityElement(children: .combine)
    }

    private var horizontalPosition: String {
        let amount = min(100, Int(abs(snapshot.pan) * 100))
        return amount <= 1 ? "Centre" : "\(amount)% \(snapshot.pan < 0 ? "left" : "right")"
    }

    private func drawField(in context: GraphicsContext, size: CGSize) {
        let centre = CGPoint(x: size.width / 2, y: size.height / 2)
        let rx = max(0, size.width / 2 - 39)
        let ry = max(0, size.height / 2 - 16)
        func point(_ x: Double, _ y: Double) -> CGPoint {
            CGPoint(x: centre.x + x * rx, y: centre.y + y * ry)
        }
        for factor in [0.33, 0.67, 1.0] {
            let frame = CGRect(x: centre.x - rx * factor, y: centre.y - ry * factor,
                               width: 2 * rx * factor, height: 2 * ry * factor)
            context.stroke(Path(ellipseIn: frame), with: .color(.white.opacity(0.10)), lineWidth: 1)
        }
        var axes = Path()
        axes.move(to: point(-1.05, 0))
        axes.addLine(to: point(1.05, 0))
        axes.move(to: point(0, -1.08))
        axes.addLine(to: point(0, 1.08))
        context.stroke(axes, with: .color(.white.opacity(0.14)), style: StrokeStyle(lineWidth: 1, dash: [2, 5]))

        let count = snapshot.outputs.count
        guard count > 0 else { return }
        let pan = max(-1, min(1, snapshot.pan))
        if hasStereoPair {
            let gain = snapshot.speakerLevels.first ?? 0
            drawOutput("L", at: point(-1, 0), level: gain * sqrt((1 - pan) / 2), context: context)
            drawOutput("R", at: point(1, 0), level: gain * sqrt((1 + pan) / 2), context: context)
        } else {
            for i in 0..<count {
                let angle = (2 * Double.pi * Double(i)) / Double(count)
                let location = count == 1 ? centre : point(-cos(angle), -sin(angle))
                let gain = snapshot.speakerLevels.indices.contains(i) ? snapshot.speakerLevels[i] : 0
                drawOutput(String(i + 1), at: location, level: gain, context: context)
            }
        }
        guard playingLayer && (hasStereoPair || count > 1) else { return }
        let y = count > 2 ? -sin(snapshot.phase) * snapshot.motionDepth : 0
        let source = point(pan, y)
        let marker = Path(ellipseIn: circle(at: source, radius: 4.5))
        context.fill(marker, with: .color(accent))
        context.stroke(Path(ellipseIn: circle(at: source, radius: 7)), with: .color(accent.opacity(0.55)), lineWidth: 1)
    }

    private func drawOutput(_ label: String, at location: CGPoint, level: Double, context: GraphicsContext) {
        let gain = playingLayer ? max(0, min(1, level)) : 0
        if gain > 0 {
            context.fill(Path(ellipseIn: circle(at: location, radius: 12 + 11 * gain)),
                         with: .color(accent.opacity(0.12 + 0.18 * gain)))
        }
        let node = Path(ellipseIn: circle(at: location, radius: 11))
        context.fill(node, with: .color(ink))
        context.stroke(node, with: .color(gain > 0 ? accent : .white.opacity(0.55)), lineWidth: 1.5)
        context.draw(Text(label).font(.system(size: 10, weight: .semibold, design: .rounded))
                        .foregroundStyle(.white), at: location)
    }

    private func circle(at p: CGPoint, radius: Double) -> CGRect {
        CGRect(x: p.x - radius, y: p.y - radius, width: radius * 2, height: radius * 2)
    }
}
