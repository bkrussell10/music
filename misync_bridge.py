"""JSON-lines interface between the macOS app and the MiSync audio engine."""
import json
import math
import os
import queue
import sys
import threading
from pathlib import Path


def bounded(value, low=0.0, high=1.0):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Enter a finite number.")
    return min(high, max(low, value))


def scan_library(engine, path, cancel):
    import soundfile

    source = Path(path)
    if source.is_dir():
        def access_error(error):
            if error.filename == path:
                raise error
        files = (Path(root, name) for root, _, names in os.walk(source, onerror=access_error)
                 for name in names if Path(name).suffix.lower() in engine.EXTS)
    elif source.is_file() and source.suffix.lower() in engine.EXTS:
        files = [source]
    else:
        raise ValueError(f"Choose a music folder or supported audio file. Cannot read {path}.")
    entries = []
    for file in files:
        if cancel.is_set():
            return []
        try:
            with engine._decode_lock, engine._quiet_stderr():
                duration = float(soundfile.info(file).duration)
        except Exception:
            # afconvert can decode additional formats when the user presses Play.
            duration = 0.0
        entries.append(dict(path=str(file), name=file.name, dur=max(0.0, duration),
                            ref=None, lo=None, audio=None, layer=None, beats=None, analysis=None,
                            F=None, W=None, e2=None))
    return sorted(entries, key=lambda e: (e["name"].casefold(), e["path"]))


class Bridge:
    def __init__(self, engine, args, output):
        self.engine = engine
        self.app = engine.App(args)
        self.output = output
        self.write_lock = threading.Lock()
        self.events = queue.Queue()
        self.closed = threading.Event()
        self.cancel = threading.Event()
        self.rendering = set()
        self.devices = []
        self.default_output = None
        self.selected_ids = []
        self.library_path = ""
        self.pending_load = None
        self.suggested_library = self.app.music or ""
        self.active_entry = None
        self.busy = ""
        self.track_revision = self.device_revision = 0
        self.sent_tracks = self.sent_devices = -1
        self.previous_state = None
        self.saved_mix = self.app.gui_mixer
        self.volume = bounded(self.saved_mix.get("volume", 1))
        self.muted = bool(self.saved_mix.get("muted", False))
        self.depth = bounded(self.saved_mix.get("depth", 0.16))
        self.period = bounded(self.saved_mix.get("period", 45), 10, 180)
        self.enabled = bool(self.saved_mix.get("shaker", False))
        self.repeat_track = bool(self.saved_mix.get("repeat_track", False))
        self.waveform_seconds = 15.0
        self.app.layer_level = bounded(self.saved_mix.get("level", self.app.layer_level))
        self.speakers = dict(self.saved_mix.get("speakers", {}))
        self.app.attach_layers = self.attach_layers

    def send(self, event, **fields):
        if self.closed.is_set():
            return
        with self.write_lock:
            try:
                print(json.dumps(dict(event=event, **fields), ensure_ascii=True, allow_nan=False),
                      file=self.output, flush=True)
            except (BrokenPipeError, OSError):
                self.closed.set()

    def log(self, message):
        self.send("log", message=str(message))

    def discover(self):
        try:
            import sounddevice as sd
            devices = [dict(id=d["index"], name=d["name"], inputs=d["max_input_channels"],
                            outputs=d["max_output_channels"]) for d in sd.query_devices()]
            self.events.put(("devices", devices, int(sd.default.device[1])))
        except Exception as error:
            self.events.put(("log", f"Audio devices are unavailable. You can still browse music. {error}"))

    def save(self):
        self.saved_mix.update(volume=self.volume, muted=self.muted, depth=self.depth,
                              period=self.period, shaker=self.enabled, level=self.app.layer_level,
                              repeat_track=self.repeat_track,
                              speakers=self.speakers)
        self.app.save()

    def selected_names(self):
        by_id = {d["id"]: d["name"] for d in self.devices}
        return [by_id[i] for i in self.selected_ids if i in by_id]

    def apply_mix(self):
        outs = self.app.outs
        for i, output in enumerate(outs):
            speaker = self.speakers.get(output["name"], {})
            mute = self.muted or speaker.get("muted", False)
            gain = 0.0 if mute else self.volume * speaker.get("volume", 1.0)
            player = output["player"]
            player.mix = (gain, self.depth, self.period, i, len(outs))
            player.layer_gain = self.app.layer_level if self.enabled else 0.0

    def attach_layers(self):
        app = self.app
        buf = app.outs[0]["player"].buf if app.outs else None
        ent = next((e for e in app.lib if buf is not None and e["audio"] is buf), None)
        if ent is not None:
            self.active_entry = ent
            if self.enabled and ent["layer"] is None:
                self.events.put(("render", ent))
        for output in app.outs:
            output["player"].layer = ent["layer"] if ent is not None else None
        self.apply_mix()

    def render_shaker(self, ent):
        if ent is not self.active_entry or not self.enabled or ent["layer"] is not None:
            return
        key = id(ent)
        if key in self.rendering or ent["audio"] is None:
            return
        self.rendering.add(key)
        audio, reference = ent["audio"], ent["lo"]

        def work():
            try:
                lo = reference if reference is not None else self.engine.mono_lo(audio, self.engine.FS)
                cached = self.engine.analysis_load(ent["path"]) or {}
                facts = cached.get("facts") or self.engine.music_facts(lo)
                beats = self.engine.beat_grid(lo, facts["beat_s"])
                layer = self.engine.render_layers(len(audio), beats, facts["key"],
                                                  ["shaker"], self.app.levels)
                self.events.put(("layer", ent, layer))
            except Exception as error:
                self.events.put(("layer-error", ent, str(error)))
        threading.Thread(target=work, daemon=True).start()

    def stop_audio(self):
        # A worker can be decoding a long file. It must exit before another
        # transport reuses its output objects or cancellation event.
        app = self.app
        if app.worker and app.worker.is_alive():
            app.stop.set()
            app.worker.join()
        app.close()
        app.outs.clear()
        app.state, app.trk, app.info = "idle", {}, {}
        self.active_entry = None

    def cancel_job(self):
        self.cancel.set()
        self.cancel = threading.Event()
        self.busy = ""
        if self.pending_load is not None and not self.closed.is_set():
            self.finish_library([], message="Library scan cancelled.", cancelled=True)

    def finish_library(self, entries, message=None, cancelled=False):
        path, request_id = self.pending_load
        self.pending_load = None
        self.busy = ""
        ok = message is None
        if ok:
            self.library_path = self.app.music = path
        elif not cancelled or path != self.library_path:
            self.library_path = ""
        if ok or not self.library_path:
            self.app.lib = entries
            self.track_revision += 1
        # One thread publishes the tracks before acknowledging the matching request.
        self.publish()
        fields = dict(path=path, ok=ok, count=len(entries))
        if request_id is not None:
            fields["requestID"] = request_id
        if message is not None:
            fields["message"] = message
        if cancelled:
            fields["cancelled"] = True
        self.send("library", **fields)
        if ok:
            self.save()
            if not entries:
                self.log("No supported audio files in this folder.")

    def prepare(self, action, path="", offset=0.0, request_id=None):
        self.cancel_job()
        if action == "load":
            path = os.path.abspath(os.path.expanduser(path)) if isinstance(path, str) and path else ""
            self.pending_load = (path, request_id)
        self.stop_audio()
        if action == "load" and not path:
            self.finish_library([], message="Choose a music file or folder.")
            return
        token = self.cancel
        entries = list(self.app.lib)
        if action != "load" and not entries:
            raise ValueError("Choose a music file or folder first.")
        self.busy = {"load": "indexing", "sync": "preparing sync", "play": "preparing playback"}[action]

        def work():
            try:
                if action == "load":
                    result = scan_library(self.engine, path, token)
                elif action == "play":
                    ent = next((e for e in entries if e["path"] == path), None) if path else entries[0]
                    if ent is None:
                        raise ValueError("This track is no longer in the selected library.")
                    result = dict(ent)
                    self.engine.ensure(result, audio=True, reference=False)
                else:
                    result = []
                    for ent in entries:
                        if token.is_set():
                            return
                        if ent["F"] is not None:
                            result.append(ent)
                            continue
                        try:
                            indexed = self.engine.make_entry(ent["path"], keep_audio=False)
                            result.append(dict(ent, **{k: indexed[k] for k in ("F", "W", "e2", "dur")}))
                        except Exception as error:
                            self.log(f"Skipped {ent['name']} for phone sync. {error}")
                    if not result:
                        raise ValueError("No tracks could be indexed for phone sync.")
                self.events.put(("ready", token, action, path, result, offset))
            except Exception as error:
                self.events.put(("failed", token, str(error)))
        threading.Thread(target=work, daemon=True).start()

    def open_audio(self, microphone):
        app = self.app
        if self.selected_ids:
            app.out_devs = list(self.selected_ids)
        if not app.open_audio(microphone=microphone, calibrate_on_open=False):
            self.log(app.last or "Audio could not start.")
            return False
        self.apply_mix()
        return True

    def ready(self, action, path, result, offset):
        app = self.app
        self.busy = ""
        if action == "load":
            self.finish_library(result)
            return
        if action == "sync":
            # Keep unreadable catalog entries browsable. Only match against entries with a fingerprint.
            indexed = {e["path"]: e for e in result}
            app.lib = [indexed.get(e["path"], e) for e in app.lib]
            self.track_revision += 1
            if not self.open_audio(microphone=True):
                return
            app.mode = "sync"
            app.stop.clear()
            app.resync.clear()
            target = self.engine.sync_loop
            args = (app.eng, lambda: result, app.cfg, app.stop, app.resync, app.report)
        else:
            ent = result
            for i, old in enumerate(app.lib):
                if old["path"] == ent["path"]:
                    app.lib[i] = ent
                    if old["dur"] != ent["dur"]:
                        self.track_revision += 1
                else:
                    # Keep fingerprints for matching. Load playback buffers on demand.
                    old.update(audio=None, lo=None, ref=None, layer=None)
            if not self.open_audio(microphone=False):
                return
            app.mode = "play"
            app.stop.clear()
            target = self.engine.play_loop
            args = (app.eng, ent, app.cfg, app.stop, app.report, offset)

        def transport():
            try:
                target(*args)
                while action == "play" and self.repeat_track and not app.stop.is_set():
                    target(app.eng, ent, app.cfg, app.stop, app.report, 0.0)
            except Exception as error:
                for output in list(app.outs):
                    output["player"].stop()
                app.report("idle", None)
                self.log(f"Playback stopped. {error}")
        app.worker = threading.Thread(target=transport, daemon=True)
        app.worker.start()

    def command(self, msg):
        action = msg.get("action")
        app = self.app
        if action in ("load", "play", "sync"):
            self.prepare(action, msg.get("path") or "", request_id=msg.get("requestID"))
        elif action == "resync":
            if app.mode == "sync" and app.worker and app.worker.is_alive():
                app.resync.set()
            else:
                self.prepare("sync")
        elif action == "stop":
            self.cancel_job()
            self.stop_audio()
        elif action == "repeat":
            self.repeat_track = bool(msg["value"])
            self.save()
        elif action == "waveform_range":
            self.waveform_seconds = bounded(msg["value"], 1, 25)
        elif action == "calibrate":
            self.cancel_job()
            self.stop_audio()
            if self.open_audio(microphone=True):
                token = self.cancel
                def calibrate():
                    try:
                        app.run_calibration(runs=3, stop=app.stop)
                    except Exception as error:
                        self.log(f"Calibration stopped. {error}")
                    finally:
                        self.events.put(("calibrated", token))
                app.mode = "calibrate"
                app.stop.clear()
                app.worker = threading.Thread(target=calibrate, daemon=True)
                app.worker.start()
        elif action == "outputs":
            ids = list(dict.fromkeys(int(i) for i in msg["ids"]))
            available = {d["id"] for d in self.devices if d["outputs"] > 0}
            if not ids or not set(ids) <= available:
                raise ValueError("Select one or more connected output devices.")
            if self.selected_ids == ids:
                return
            position = app.eng.player.position() if app.eng else None
            current = self.active_entry
            was_running = app.worker and app.worker.is_alive()
            mode = app.mode
            self.selected_ids = app.out_devs = ids
            app.saved_outs = self.selected_names()
            if was_running and mode in ("play", "sync"):
                self.prepare(mode, current["path"] if current else "", max(0, position or 0))
            else:
                self.stop_audio()
            self.save()
        elif action in ("volume", "mute", "motion", "speaker", "shaker", "layers"):
            if action == "volume":
                self.volume = bounded(msg["value"])
            elif action == "mute":
                self.muted = bool(msg["value"])
            elif action == "motion":
                self.depth = bounded(msg.get("depth", self.depth))
                self.period = bounded(msg.get("period", self.period), 10, 180)
            elif action == "speaker":
                name = msg["name"]
                if name not in self.selected_names():
                    raise ValueError("Select the speaker before adjusting its volume.")
                speaker = dict(self.speakers.get(name, {}))
                if "volume" in msg:
                    speaker["volume"] = bounded(msg["volume"])
                if "muted" in msg:
                    speaker["muted"] = bool(msg["muted"])
                self.speakers = {**self.speakers, name: speaker}
            elif action == "shaker":
                self.enabled = bool(msg["value"])
                if self.enabled and self.active_entry:
                    self.render_shaker(self.active_entry)
            elif action == "layers":
                app.layer_level = bounded(msg["value"])
            self.apply_mix()
            self.save()
        elif action == "refresh":
            threading.Thread(target=self.discover, daemon=True).start()
        else:
            raise ValueError(f"Unknown command: {action}")

    def snapshot(self):
        app = self.app
        ent = self.active_entry if app.state == "playing" else None
        pos = float(app.eng.player.position() or 0) if ent and app.eng else 0.0
        duration = ent["dur"] if ent else 0
        pos = max(0.0, min(pos, duration))
        names = self.selected_names() or [o["name"] for o in app.outs]
        layer_ready = bool(ent and ent["layer"] is not None and app.outs
                           and app.outs[0]["player"].layer is ent["layer"])
        audible_layer = self.enabled and layer_ready
        phase = 2 * math.pi * ((pos / self.period) % 1)
        depth = self.depth if audible_layer else 0.0
        pan = depth * (math.sin(phase) if len(names) < 2 else -math.cos(phase))
        if len(self.selected_ids) == 1 and any(d["id"] == self.selected_ids[0] and d["outputs"] == 1
                                               for d in self.devices):
            pan = 0.0
        outputs, levels = [], []
        for i, name in enumerate(names):
            settings = self.speakers.get(name, {})
            volume, mute = settings.get("volume", 1.0), settings.get("muted", False)
            outputs.append(dict(name=name, volume=volume, muted=mute))
            weight = 1.0
            if len(names) > 1:
                weight = math.sqrt((1 + depth * math.cos(phase - 2 * math.pi * i / len(names))) / 2)
            levels.append(weight * self.volume * volume * app.layer_level
                          if audible_layer and not (self.muted or mute) else 0.0)
        tracking = app.trk if ent and app.mode == "sync" else {}
        stage = tracking.get("stage") or ("PULL-IN" if ent and app.info.get("tracking") else
                                          "ACQUIRE" if app.state in ("listening", "matching") else "")
        waveform = app.eng.waveform(self.waveform_seconds) if app.eng and app.streams and app.mode == "sync" else None
        detector = None
        if tracking.get("correlation") is not None:
            detector = dict(correlation=tracking["correlation"].tolist(),
                            micBands=tracking["mic"].tolist(), referenceBands=tracking["file"].tolist(),
                            quality=tracking.get("q"), minQuality=app.cfg["min_q"],
                            candidateSeconds=tracking.get("candidate_seconds", 0),
                            candidateQuality=tracking.get("candidate_q"),
                            envelopeBands=tracking.get("envelope_bands"))
        return dict(state=self.busy or app.state, track=ent["name"] if ent else "",
                    trackPath=ent["path"] if ent else "", position=pos, duration=duration,
                    libraryPath=self.library_path, suggestedLibrary=self.suggested_library,
                    indexing=self.busy == "indexing", outputs=outputs, syncStage=stage,
                    errorMs=tracking.get("e_ms"), waveform=waveform, detector=detector, repeatTrack=self.repeat_track, muted=self.muted, volume=self.volume,
                    motionDepth=self.depth, motionPeriod=self.period, layerEnabled=self.enabled,
                    layerReady=layer_ready,
                    layerLevel=app.layer_level, layerName="Shaker", pan=pan, phase=phase, speakerLevels=levels)

    def publish(self):
        state = self.snapshot()
        tracks_version, devices_version = self.track_revision, self.device_revision
        tracks_changed = self.sent_tracks != tracks_version
        devices_changed = self.sent_devices != devices_version
        if not (tracks_changed or devices_changed or state != self.previous_state):
            return
        self.previous_state = state.copy()
        if tracks_changed:
            state["tracks"] = [dict(path=e["path"], name=e["name"], duration=e["dur"]) for e in self.app.lib]
            self.sent_tracks = tracks_version
        if devices_changed:
            state["devices"] = self.devices
            self.sent_devices = devices_version
        self.send("state", state=state)

    def handle_event(self, event):
        kind, *args = event
        if kind == "command":
            self.command(args[0])
        elif kind == "devices":
            self.devices, self.default_output = args
            self.device_revision += 1
            by_name = {d["name"]: d["id"] for d in self.devices if d["outputs"]}
            self.selected_ids = list(dict.fromkeys(by_name[n] for n in self.app.saved_outs if n in by_name))
            if not self.selected_ids and self.default_output in by_name.values():
                self.selected_ids = [self.default_output]
        elif kind == "ready" and args[0] is self.cancel:
            self.ready(*args[1:])
        elif kind == "calibrated" and args[0] is self.cancel:
            self.stop_audio()
        elif kind == "failed" and args[0] is self.cancel:
            self.busy = ""
            if self.pending_load is not None:
                self.finish_library([], message=args[1])
            else:
                self.log(args[1])
        elif kind == "render":
            self.render_shaker(args[0])
        elif kind in ("layer", "layer-error"):
            ent, result = args
            self.rendering.discard(id(ent))
            if kind == "layer-error" and ent is self.active_entry:
                self.log(f"Could not build the shaker. {result}")
            elif ent is self.active_entry:
                ent["layer"] = result
                self.attach_layers()
        elif kind == "log":
            self.log(args[0])

    def run(self):
        def read_commands():
            for line in sys.stdin:
                try:
                    self.events.put(("command", json.loads(line)))
                except ValueError as err:
                    self.events.put(("log", f"Invalid command. {err}"))
            self.events.put(("quit",))

        self.publish()
        threading.Thread(target=self.discover, daemon=True).start()
        threading.Thread(target=read_commands, daemon=True).start()
        try:
            while not self.closed.is_set():
                try:
                    event = self.events.get(timeout=0.20)
                except queue.Empty:
                    self.publish()
                    continue
                if event[0] == "quit":
                    break
                try:
                    self.handle_event(event)
                except Exception as err:
                    self.busy = ""
                    if (event[0] == "command" and isinstance(event[1], dict)
                            and event[1].get("action") == "load" and self.pending_load):
                        self.finish_library([], message=str(err))
                    else:
                        self.log(err)
                self.publish()
        finally:
            self.closed.set()
            self.cancel_job()
            self.stop_audio()


def serve(engine, args):
    output = sys.stdout
    sys.stdout = sys.stderr                   # Keep CLI diagnostics out of the protocol.
    try:
        settings = Path(os.environ.get("MISYNC_SETTINGS_PATH") or
                        Path.home() / "Library/Application Support/MiSync/settings.yaml")
        cache = Path(os.environ.get("MISYNC_CACHE_DIR") or Path.home() / "Library/Caches/MiSync")
        settings.parent.mkdir(parents=True, exist_ok=True)
        cache.mkdir(parents=True, exist_ok=True)
        engine.SETTINGS_FILE = str(settings)
        os.environ["MISYNC_CACHE_DIR"] = str(cache)
        Bridge(engine, args, output).run()
    finally:
        sys.stdout = output
