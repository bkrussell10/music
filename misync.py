#!/usr/bin/env python3
"""
misync - play a local music file on a Mac in synchronisation with a phone.

Three phases:
  1 ACQUIRE  The microphone records a snippet. A coarse match (band-energy
             fingerprint, PCA-whitened, saved beside the music file) and a fine
             match (whitened waveform correlation) find the track position.
  2 PULL-IN  The Mac starts to play at that position. The Mac does not play
             the pilot band (2.0-2.8 kHz), thus in that band the microphone
             hears the phone only. The loop measures the phone timing error
             and removes it.
  3 LOCK     A proportional-integral loop keeps the error at zero while the
             phone clock drifts or the phone moves.

Install:  python3 -m pip install numpy scipy sounddevice soundfile prompt_toolkit pyyaml
Run:      misync                      (interactive session, status at the bottom)
          misync ~/Music/my_folder    (same, and load this file or folder)
Settings: settings.yaml (same folder as this file).
Analysis: at /load, misync measures tempo and key, the Ollama model lfm3-audio listens to
          5 clips, and the Ollama model ornith names genre, instruments and layers to add.
          The result is saved as <music>.misync.yaml and shown in the status.
Commands: type /help in the session.
One-shot: misync --selftest | --calibrate | --list-devices

Timing model (all times on the audio stream clock, seconds)
  t_a   = ADC time of the first sample of the microphone snippet
  p     = track position of that sample
  e_cal = round-trip latency error of one speaker (from calibration)
  t0    = DAC time at which track position 0 must be played
  t0    = t_a - p - e_cal + trim
"""
import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from math import gcd

import numpy as np
from scipy import signal

FS = 48000            # stream sample rate, Hz
FS_LO = 8000          # sample rate for matching, Hz
BLOCK = 1024          # stream block size, frames

# Fine match: whitened waveform correlation.
BAND = (1000, 3800)   # Hz. Measured: below 1 kHz, sustained tones give
                      # correlation peaks every few ms at 95 % of the maximum.
W_NPER = 512          # whitening frame, samples at FS_LO (64 ms)
MIN_SCORE = 8.0       # correlation peak / correlation RMS
MIN_UNIQUE = 1.3      # peak / second peak, necessary if the coarse match disagrees
AGREE = 0.030         # coarse and fine positions agree within this, s
MAX_LISTEN = 12.0     # longest snippet when a short snippet is ambiguous, s

# Coarse match: band-energy fingerprint, PCA-whitened.
FP_BANDS = 24         # measured with a phone: 24 bands + PCA 7/7 correct, no PCA 4/7
FP_NPER, FP_HOP = 256, 80          # 32 ms frame, 10 ms hop at FS_LO
FP_EDGES = np.geomspace(200, 3800, FP_BANDS + 1)
FP_VERSION = 1
FP_SUFFIX = ".misync.npz"

# Tracking loop. The Mac speakers do not play the pilot band (NOTCH).
PILOT = (2000, 2800)  # Hz
NOTCH_SOS = signal.cheby2(8, 50, [PILOT[0] - 100, PILOT[1] + 100], btype="bandstop", fs=FS, output="sos")
TRK_WIN = 2.0         # detector window, s
TRK_UPD = 1.0         # update interval, s
TRK_SEARCH = 0.030    # detector search range, +/- s
TRK_STEP = 0.003      # error larger than this: step the playback, s
TRK_LOCK = 0.0003     # error smaller than this for 3 updates: LOCK, s
TRK_LOST = 8.0        # coast time before LOST, s
TRK_MAX_PPM = 500.0   # limit of the rate command
KP, KI = 0.2, 0.01    # default loop gains, 1/s and 1/s^2
MIN_Q = 25.0          # detector quality. Measured: 46-69 at the true position, 3-17 at a wrong one
ALT_SEARCH = 8.0      # background search on each side of the current position, s
ALT_CONFIRM = 15.0    # consecutive seconds of a stronger, consistent candidate

LEGACY_SETTINGS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings.yaml")
SETTINGS_FILE = os.environ.get("MISYNC_SETTINGS_PATH") or LEGACY_SETTINGS_FILE
OLD_CAL_FILE = os.path.expanduser("~/.micsync.json")
EXTS = {".mp3", ".flac", ".wav", ".ogg", ".aiff", ".aif", ".m4a", ".aac", ".alac"}
BARS = " ▁▂▃▄▅▆▇█"


# ------------------------------------------------------------ fine matching --
def whiten(x):
    """Spectral whitening: each frequency in BAND gets equal weight.

    Loud sustained tones and drums then do not dominate the correlation.
    Measured with a phone: side peaks drop from 0.95 to 0.25 of the maximum.
    """
    out = np.zeros(len(x), np.float32)
    chunk, margin = 1 << 20, 4 * W_NPER
    f = np.fft.rfftfreq(W_NPER, 1 / FS_LO)
    mask = ((f >= BAND[0]) & (f <= BAND[1])).astype(np.float32)[:, None]
    for a in range(0, len(x), chunk):
        s0, s1 = max(0, a - margin), min(len(x), a + chunk + margin)
        if s1 - s0 < W_NPER:
            break
        _, _, z = signal.stft(x[s0:s1], fs=FS_LO, nperseg=W_NPER, noverlap=W_NPER * 3 // 4)
        mag = np.abs(z)
        z = z / (mag + 1e-3 * mag.mean() + 1e-20) * mask
        _, y = signal.istft(z, fs=FS_LO, nperseg=W_NPER, noverlap=W_NPER * 3 // 4)
        n = min(chunk, len(x) - a)
        seg = y[a - s0: a - s0 + n]
        out[a: a + len(seg)] = seg
    return out


def mono_lo(x, fs):
    """Mono copy at FS_LO."""
    if x.ndim == 2:
        x = x.mean(axis=1)
    g = gcd(FS_LO, int(fs))
    return signal.resample_poly(x, FS_LO // g, int(fs) // g).astype(np.float32)


def to_lo(x, fs):
    """Mono, FS_LO, whitened copy of a signal."""
    return whiten(mono_lo(x, fs))


def locate(snip, ref):
    """Find snip in ref (both whitened). Return (position_s, score, uniqueness) or None."""
    n = len(snip)
    if len(ref) <= n:
        return None
    c = np.abs(signal.correlate(ref, snip, mode="valid", method="fft"))
    cs = np.concatenate(([0.0], np.cumsum(ref.astype(np.float64) ** 2)))
    local = np.sqrt(cs[n:] - cs[:-n])
    local = np.maximum(local, 0.1 * np.median(local) + 1e-12)
    c = c / local
    i = int(np.argmax(c))
    # First arrival: a reflection is late, thus it matches an earlier position.
    # Look up to 30 ms later for the last local peak >= 60 % of the maximum.
    hi = min(len(c) - 1, i + int(0.03 * FS_LO))
    late = np.nonzero(c[i: hi + 1] >= 0.6 * c[i])[0]
    j = i + int(late[-1])
    while j > i and c[j - 1] >= c[j]:
        j -= 1
    i = j
    peak = c[i]
    guard = int(0.05 * FS_LO)
    rest = c.copy()
    rest[max(0, i - guard): i + guard + 1] = 0.0
    score = peak / (np.sqrt(np.mean(c ** 2)) + 1e-12)
    unique = peak / (rest.max() + 1e-12)
    return i / FS_LO, float(score), float(unique)


# ---------------------------------------------------------- coarse matching --
def band_feats(x8):
    """Log energy in FP_BANDS bands, 100 frames/s, slow changes removed."""
    f, _, z = signal.stft(x8, fs=FS_LO, nperseg=FP_NPER, noverlap=FP_NPER - FP_HOP,
                          boundary=None, padded=False)
    p = np.abs(z) ** 2
    b = np.stack([p[(f >= a) & (f < c)].sum(axis=0) for a, c in zip(FP_EDGES[:-1], FP_EDGES[1:])])
    e = np.log(b + 1e-6 * b.mean() + 1e-30)
    k = np.ones(50) / 50                                # 0.5 s moving average
    return e - np.stack([np.convolve(r, k, mode="same") for r in e])


def make_fingerprint(x8):
    """Return (F, W). W is the PCA whitening matrix, F = W @ band_feats.

    PCA removes what is common to all bands (the drums), so the changing
    theme decides the match.
    """
    f = band_feats(x8)
    w, v = np.linalg.eigh(np.cov(f))
    wm = (v / np.sqrt(w + 1e-9)).T
    return (wm @ f).astype(np.float32), wm


def coarse_locate(s, ent):
    """Find the PCA features s in one library entry. Return (pos_s, similarity, uniqueness)."""
    f = ent["F"]
    n = s.shape[1]
    if f.shape[1] <= n:
        return None
    c = np.zeros(f.shape[1] - n + 1)
    for b in range(f.shape[0]):
        c += signal.correlate(f[b], s[b], mode="valid", method="fft")
    e2 = ent["e2"]
    c = c / (np.sqrt(e2[n:] - e2[:-n]) + 1e-9) / (np.linalg.norm(s) + 1e-9)
    i = int(np.argmax(c))
    rest = c.copy()
    rest[max(0, i - 20): i + 21] = -1.0
    return i * FP_HOP / FS_LO, float(c[i]), float(c[i] / max(rest.max(), 1e-9))


# ------------------------------------------------------------------ engine --
class Player:
    """Time-anchored playback of one buffer on one output device."""

    def __init__(self, fs=FS):
        self.fs = fs
        self.now = 0.0
        self.buf = None
        self.t0 = 0.0
        self.pos = None
        self.gain = 0.0
        self.err = 0.0
        self.slips = 0                  # net samples skipped (+) or repeated (-)
        self.played = 0
        self.anchors = 0
        self.reanchor = False
        self.rate = 0.0                 # d(t0)/dt from the tracking loop, s/s
        self.last_dac = None
        self.notch = False
        self.zi = None
        self.layer = None               # extra instruments, mono, same timeline as buf
        self.layer_gain = 1.0
        # The GUI sets this tuple atomically: volume, depth, period, output index, count.
        self.mix = None
        self.previous_volume = 1.0
        self.previous_layer_gains = None
        self.lock = threading.Lock()
        self.done = threading.Event()

    def render(self, outdata, frames, dac_time):
        self.now = dac_time
        outdata.fill(0)
        buf = self.buf
        if buf is None:
            self.pos = None
            self.last_dac = None
            self.previous_layer_gains = None
            if self.mix is not None:
                self.previous_volume = self.mix[0]
            return
        with self.lock:
            if self.last_dac is not None:
                self.t0 += self.rate * (dac_time - self.last_dac)
            self.last_dac = dac_time
            want = (dac_time - self.t0) * self.fs
        if self.pos is None or self.reanchor or abs(self.pos - want) > 0.010 * self.fs:
            self.pos = int(round(want))      # start, trim change, step or dropout
            self.gain = 0.0
            self.err = 0.0
            self.slips = self.played = 0
            self.anchors += 1
            self.reanchor = False
            self.zi = None
        else:
            # Follow the target position (device clock error + rate command).
            # Slip one sample in a block when the mean error is more than 2 samples.
            self.err += 0.05 * ((self.pos - want) - self.err)
            if self.err > 2.0:
                self.pos -= 1
                self.err -= 1
                self.slips -= 1
            elif self.err < -2.0:
                self.pos += 1
                self.err += 1
                self.slips += 1
        a, b = self.pos, self.pos + frames
        self.pos = b
        self.played += frames
        if b <= 0:
            return
        if a >= len(buf):
            self.buf = None
            self.done.set()
            return
        s0, s1 = max(a, 0), min(b, len(buf))
        chunk = buf[s0:s1]
        layer = self.layer
        mix = self.mix
        if layer is not None and s1 <= len(layer):
            layer_gains = self.layer_gain
            if mix is not None:
                _, depth, period, index, count = mix
                phase = 2 * np.pi * s1 / (self.fs * period)
                if count == 1 and outdata.shape[1] >= 2:
                    pan = depth * np.sin(phase)
                    weights = np.sqrt([1.0 - pan, 1.0 + pan])
                elif count > 1:
                    weights = np.sqrt(1.0 + depth * np.cos(phase - 2 * np.pi * index / count))
                else:
                    weights = 1.0
                target = np.broadcast_to(self.layer_gain * weights, (chunk.shape[1],))
                previous = self.previous_layer_gains
                if previous is None:
                    previous = np.zeros_like(target)
                layer_gains = np.linspace(previous, target, len(chunk), dtype=np.float32)
                self.previous_layer_gains = target
            chunk = np.clip(chunk + layer_gains * layer[s0:s1, None], -1.0, 1.0)
        else:
            self.previous_layer_gains = None
        if self.notch:                       # remove the pilot band
            if self.zi is None:
                self.zi = np.zeros((NOTCH_SOS.shape[0], 2, chunk.shape[1]))
            chunk, self.zi = signal.sosfilt(NOTCH_SOS, chunk, axis=0, zi=self.zi)
        ramp = np.minimum(1.0, self.gain + np.arange(1, len(chunk) + 1) / (0.05 * self.fs))
        self.gain = float(ramp[-1])          # 50 ms fade-in
        if mix is not None:
            volume = mix[0]
            if volume != self.previous_volume:
                ramp *= np.linspace(self.previous_volume, volume, len(chunk))
            elif volume != 1.0:
                ramp *= volume
            self.previous_volume = volume
            if outdata.shape[1] == 1 and chunk.shape[1] > 1:
                chunk = chunk.mean(axis=1, keepdims=True)
        ch = min(outdata.shape[1], chunk.shape[1])
        outdata[s0 - a: s1 - a, :ch] = (chunk * ramp[:, None])[:, :ch]

    def play(self, buf, t0, notch=False):
        self.buf = None
        self.done.clear()
        self.t0 = t0
        self.rate = 0.0
        self.last_dac = None
        self.notch = notch
        self.pos = None
        self.anchors = 0
        self.buf = buf

    def stop(self):
        self.buf = None

    def shift(self, delta_s):
        """Move the playback later (positive) or earlier, immediately."""
        with self.lock:
            self.t0 += delta_s
        self.reanchor = True

    def position(self):
        return (self.now - self.t0) if self.buf is not None else None

    def stats(self):
        """Sample clock follower: position error (ms), rate (ppm), restarts."""
        return dict(err_ms=self.err / self.fs * 1000,
                    ppm=1e6 * self.slips / max(self.played, 1),
                    restarts=max(0, self.anchors - 1))


class Engine:
    """Microphone ring buffer, plus the Player of the primary speaker."""

    def __init__(self, fs=FS):
        self.fs = fs
        self.ring = np.zeros(fs * 30, np.float32)
        self.output_ring = np.zeros(fs * 30, np.float32)
        self.wave_anchor = None
        self.n_in = 0
        self.adc_anchor = (0.0, 0)
        self.level = 0.0                # microphone RMS, smoothed
        self.xruns = 0                  # stream warnings (overflow, underflow)
        self.player = Player(fs)

    def callback(self, indata, outdata, frames, adc_time, dac_time):
        self.adc_anchor = (adc_time, self.n_in)
        idx = (self.n_in + np.arange(frames)) % len(self.ring)
        self.ring[idx] = indata[:, 0]
        self.level += 0.2 * (float(np.sqrt(np.mean(indata[:, 0] ** 2))) - self.level)
        self.n_in += frames
        self.player.render(outdata, frames, dac_time)
        self.output_ring[idx] = outdata[:, 0]
        self.wave_anchor = (adc_time, dac_time, self.n_in - frames, self.n_in)

    def waveform(self, seconds=15.0, bins=600):
        """RMS envelopes for the same ADC and DAC time interval."""
        anchor = self.wave_anchor
        if anchor is None:
            return None
        adc, dac, start, end = anchor
        offset = round((adc - dac) * self.fs)
        input_end = min(end, end - offset)
        available = min(input_end, input_end + offset, len(self.ring) - self.fs)
        count = min(int(seconds * self.fs), available)
        bins = min(bins, count // max(1, self.fs // 200))
        if bins < 2:
            return None
        count = count // bins * bins
        input_start = input_end - count
        output_start = input_start + offset
        if min(input_start, output_start) < 0 or max(end - input_start, end - output_start) >= len(self.ring):
            return None
        indices = np.arange(count)
        mic = self.ring[(input_start + indices) % len(self.ring)].copy()
        played = self.output_ring[(output_start + indices) % len(self.output_ring)].copy()
        def envelope(samples):
            return np.sqrt(np.mean(samples.reshape(bins, -1) ** 2, axis=1)).tolist()
        return dict(played=envelope(played), mic=envelope(mic), seconds=count / self.fs)

    def _slice(self, start, n):
        t_anchor, f_anchor = self.adc_anchor
        idx = (start + np.arange(n)) % len(self.ring)
        return self.ring[idx].copy(), t_anchor + (start - f_anchor) / self.fs

    def grab(self, seconds, stop=None, timeout=None):
        """Record new samples. Return (samples, ADC time of the first sample)."""
        n = int(seconds * self.fs)
        start = self.n_in
        deadline = None if timeout is None else time.monotonic() + timeout
        while self.n_in < start + n:
            if (stop is not None and stop.is_set()) or (deadline is not None and time.monotonic() > deadline):
                return None, None
            time.sleep(0.01)
        return self._slice(start, n)

    def latest(self, seconds):
        """The most recent samples. Return (samples, ADC time of the first sample)."""
        n = min(int(seconds * self.fs), len(self.ring) - self.fs)
        start = self.n_in - n
        if start < 0:
            return None, None
        return self._slice(start, n)


def measure_round_trip(eng, player=None, stop=None):
    """Play chirps on one speaker, record them. Return (latency error e in s, score).

    Duration 2.4 s. Valid for a latency error from -0.2 s to +0.9 s.
    """
    player = player or eng.player
    t = np.arange(int(0.25 * eng.fs)) / eng.fs
    chirp = signal.chirp(t, 500, t[-1], 6000) * np.hanning(len(t)) * 0.5
    seq = np.zeros(int(1.2 * eng.fs), np.float32)
    for start in (0.0, 0.35, 0.85):                   # irregular spacing
        k = int(start * eng.fs)
        seq[k: k + len(chirp)] += chirp
    time.sleep(0.1)
    t0 = player.now + 0.3
    player.play(np.stack([seq, seq], axis=1), t0)
    rec, t_rec = eng.grab(2.4, stop, timeout=5.0)
    player.stop()
    if rec is None:
        return 0.0, 0.0
    c = np.abs(signal.correlate(rec, seq, mode="valid", method="fft"))
    i = int(np.argmax(c))
    score = c[i] / (np.sqrt(np.mean(c ** 2)) + 1e-12)
    return t_rec + i / eng.fs - t0, float(score)


def calibrate(eng, player=None, runs=3, stop=None):
    """Measure the round-trip error. Return the median (s), or None."""
    vals = []
    for _ in range(runs):
        if stop is not None and stop.is_set():
            return None
        e, score = measure_round_trip(eng, player, stop)
        if stop is not None and stop.is_set():
            return None
        print(f"  round-trip error {e * 1000:+7.2f} ms   score {score:.1f}")
        if score >= 10:
            vals.append(e)
    if not vals:
        print("  The microphone did not hear the chirps. Increase the speaker volume.")
        return None
    return float(np.median(vals))


# ------------------------------------------------------------------- files --
class _quiet_stderr:
    """Hide decoder warnings (for example the mpg123 'Xing stream size' message)."""

    def __enter__(self):
        try:
            sys.stderr.flush()
            self.saved = os.dup(2)
            self.null = os.open(os.devnull, os.O_WRONLY)
            os.dup2(self.null, 2)
        except Exception:
            self.saved = None

    def __exit__(self, *a):
        if self.saved is not None:
            os.dup2(self.saved, 2)
            os.close(self.saved)
            os.close(self.null)


_decode_lock = threading.Lock()               # stderr redirection is process-wide


def read_audio(path):
    import soundfile as sf
    try:
        with _decode_lock, _quiet_stderr():
            return sf.read(path, dtype="float32", always_2d=True)
    except Exception:
        # libsndfile cannot read AAC/ALAC. macOS afconvert can.
        with tempfile.TemporaryDirectory() as d:
            wav = os.path.join(d, "a.wav")
            subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16", path, wav],
                           check=True, capture_output=True)
            return sf.read(wav, dtype="float32", always_2d=True)


def to_play(x, fs):
    """Stereo float32 at FS for playback."""
    if fs != FS:
        g = gcd(FS, int(fs))
        x = signal.resample_poly(x, FS // g, int(fs) // g, axis=0).astype(np.float32)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    return np.ascontiguousarray(x[:, :2])


def cache_path(path, suffix):
    folder = os.environ.get("MISYNC_CACHE_DIR")
    if not folder:
        return path + suffix
    key = hashlib.sha256(os.fsencode(os.path.realpath(path))).hexdigest()
    return os.path.join(folder, key + suffix)


def _read_cache_paths(path, suffix):
    return dict.fromkeys([cache_path(path, suffix), path + suffix])


def _fp_load(path):
    """Read the saved fingerprint of a music file. None if absent or stale."""
    for candidate in _read_cache_paths(path, FP_SUFFIX):
        try:
            st = os.stat(path)
            with np.load(candidate) as z:
                if (int(z["version"]) == FP_VERSION and int(z["size"]) == st.st_size
                        and int(z["mtime_ns"]) == st.st_mtime_ns):
                    return z["F"].astype(np.float32), z["W"], float(z["dur"])
        except Exception:
            pass
    return None


def _fp_save(path, f, w, dur):
    try:
        st = os.stat(path)
        target = cache_path(path, FP_SUFFIX)
        with tempfile.NamedTemporaryFile(dir=os.path.dirname(target) or ".", suffix=".npz",
                                         delete=False) as tmp:
            try:
                np.savez_compressed(tmp, F=f.astype(np.float16), W=w, dur=dur,
                                    version=FP_VERSION, size=st.st_size, mtime_ns=st.st_mtime_ns)
                tmp.close()
                os.replace(tmp.name, target)
            finally:
                if os.path.exists(tmp.name):
                    os.unlink(tmp.name)
        return True
    except Exception:
        return False


def make_entry(path, x=None, fs=None, keep_audio=True, name=None):
    """Library entry. path=None with x given makes an entry in memory only (tests)."""
    ent = dict(path=path, name=name or os.path.basename(path or "track"), analysis=None, layer=None, beats=None,
               F=None, W=None, e2=None, lo=None, ref=None, audio=None, dur=0.0, note="")
    cached = _fp_load(path) if path else None
    if cached and x is None and not keep_audio:
        ent["F"], ent["W"], ent["dur"] = cached
        ent["note"] = "fingerprint from file"
    else:
        if x is None:
            x, fs = read_audio(path)
        ent["dur"] = len(x) / fs
        ent["lo"] = mono_lo(x, fs)
        ent["ref"] = whiten(ent["lo"])
        if cached:
            ent["F"], ent["W"], _ = cached
            ent["note"] = "fingerprint from file"
        else:
            ent["F"], ent["W"] = make_fingerprint(ent["lo"])
            if path:
                ent["note"] = "fingerprint saved" if _fp_save(path, ent["F"], ent["W"], ent["dur"]) \
                    else "fingerprint not saved (folder is read-only)"
        if keep_audio:
            ent["audio"] = to_play(x, fs)
    ent["e2"] = np.concatenate(([0.0], np.cumsum((ent["F"].astype(np.float64) ** 2).sum(axis=0))))
    return ent


def ensure(ent, audio=False, reference=True):
    """Decode the file if the fine reference or the playback audio is missing."""
    if (not reference or ent["ref"] is not None) and (ent["audio"] is not None or not audio):
        return
    x, fs = read_audio(ent["path"])
    if reference and ent["ref"] is None:
        ent["lo"] = mono_lo(x, fs)
        ent["ref"] = whiten(ent["lo"])
    if audio:
        ent["audio"] = to_play(x, fs)
        ent["dur"] = len(x) / fs


def load_library(path):
    path = os.path.expanduser(path)
    if os.path.isdir(path):
        files = sorted(os.path.join(r, f) for r, _, fs_ in os.walk(path) for f in fs_
                       if os.path.splitext(f)[1].lower() in EXTS)
    else:
        files = [path]
    lib = []
    for k, f in enumerate(files, 1):
        try:
            ent = make_entry(f, keep_audio=len(files) <= 3)
            lib.append(ent)
            print(f"  indexed {k}/{len(files)}: {ent['name']}  {_mmss(ent['dur'])}  ({ent['note']})")
        except Exception as err:
            print(f"  skipped {os.path.basename(f)}: {err}")
    if not lib:
        raise ValueError("No readable audio files found.")
    return lib


# ---------------------------------------------------------------- phase 1 --
def acquire(snip, fs, lib):
    """Coarse + fine match of a microphone snippet. Return a result dict or None."""
    x8 = mono_lo(snip, fs)
    raw = band_feats(x8)
    best = None
    for ent in lib:
        r = coarse_locate((ent["W"] @ raw).astype(np.float32), ent)
        if r and (best is None or r[1] > best[1][1]):
            best = (ent, r)
    if best is None:
        return None
    ent, (pos_c, sim, uniq_c) = best
    ensure(ent)
    r = locate(whiten(x8), ent["ref"])
    if r is None:
        return None
    pos_f, score, uniq_f = r
    agree = abs(pos_f - pos_c) < AGREE
    ok = score >= MIN_SCORE and (agree or uniq_f >= MIN_UNIQUE)
    return dict(ok=ok, ent=ent, pos=pos_f, pos_c=pos_c, sim=sim, uniq_c=uniq_c,
                score=score, unique=uniq_f, agree=agree)


# ----------------------------------------------------------- phases 2 and 3 --
def pilot_detect(x8, seg):
    """Phase detector. x8 = microphone, seg = track at the expected position (same length).

    Whitened cross-correlation (GCC-PHAT) in the pilot band.
    Return (d, quality, envelope): d = samples by which the phone is ahead of
    the expected position, quality = peak / median, envelope over the search range.
    """
    n = len(x8)
    win = np.hanning(n)
    xf, rf = np.fft.rfft(x8 * win), np.fft.rfft(seg * win)
    f = np.fft.rfftfreq(n, 1 / FS_LO)
    g = rf * np.conj(xf)
    g = g / (np.abs(g) + 1e-3 * np.abs(g).mean() + 1e-30)
    g[(f < PILOT[0]) | (f > PILOT[1])] = 0
    full = np.zeros(n, complex)
    full[:len(g)] = 2 * g                               # analytic signal -> envelope
    env_all = np.abs(np.fft.ifft(full))
    s = int(TRK_SEARCH * FS_LO)
    env = env_all[np.arange(-s, s + 1) % n]
    j = int(np.argmax(env))
    frac = 0.0
    if 0 < j < len(env) - 1:                            # parabolic interpolation
        a, b, c = env[j - 1], env[j], env[j + 1]
        if a - 2 * b + c < 0:
            frac = 0.5 * (a - c) / (a - 2 * b + c)
    return j + frac - s, float(env[j] / (np.median(env_all) + 1e-30)), env


def _bands8(x8):
    """Level in 8 bands, 200-3800 Hz, as 0..1 (30 dB range) for the display."""
    p = np.abs(np.fft.rfft(x8 * np.hanning(len(x8)))) ** 2
    f = np.fft.rfftfreq(len(x8), 1 / FS_LO)
    ed = np.geomspace(200, 3800, 9)
    db = 10 * np.log10(np.array([p[(f >= a) & (f < b)].sum() for a, b in zip(ed[:-1], ed[1:])]) + 1e-30)
    return np.clip((db - db.max() + 30) / 30, 0, 1)


def pilot_envelope_similarity(mic, reference, shift=0):
    """Compare time-varying energy in four parts of the protected tracking band."""
    shift = int(round(shift))
    if shift > 0:
        mic, reference = mic[:-shift], reference[shift:]
    elif shift < 0:
        mic, reference = mic[-shift:], reference[:shift]
    if len(mic) < FS_LO:
        return None
    f, _, a = signal.stft(mic, fs=FS_LO, nperseg=512, noverlap=384, boundary=None)
    _, _, b = signal.stft(reference, fs=FS_LO, nperseg=512, noverlap=384, boundary=None)
    edges = np.linspace(PILOT[0], PILOT[1], 5)
    scores = []
    for low, high in zip(edges[:-1], edges[1:]):
        band = (f >= low) & (f < high)
        x = np.log(np.sum(abs(a[band]) ** 2, axis=0) + 1e-12)
        y = np.log(np.sum(abs(b[band]) ** 2, axis=0) + 1e-12)
        x, y = x - x.mean(), y - y.mean()
        norm = np.linalg.norm(x) * np.linalg.norm(y)
        scores.append(float(np.dot(x, y) / norm) if norm > 1e-12 else 0.0)
    return scores


def envelope_match(scores):
    """Require agreement across the tracking band, not only a timing peak."""
    return scores is not None and sum(s >= 0.15 for s in scores) >= 3 and np.mean(scores) >= 0.25


def alternative_match(x8, lo, expected, min_q):
    """Find a stronger position in the phone-only band near the current position."""
    n = len(x8)
    centre = int(round(expected * FS_LO))
    radius = int(ALT_SEARCH * FS_LO)
    first = max(0, centre - radius)
    last = min(len(lo) - n, centre + radius)
    if last <= first or centre < 0 or centre + n > len(lo):
        return None
    sos = signal.butter(3, PILOT, btype="bandpass", fs=FS_LO, output="sos")
    mic = signal.sosfiltfilt(sos, x8)
    ref = signal.sosfiltfilt(sos, lo[first:last + n])
    corr = signal.correlate(ref, mic, mode="valid", method="fft")
    envelope = np.abs(signal.hilbert(corr))
    energy = np.concatenate(([0.0], np.cumsum(ref.astype(np.float64) ** 2)))
    envelope /= np.sqrt(np.maximum(energy[n:] - energy[:-n], 1e-20))
    guard = int(0.1 * FS_LO)
    near = centre - first
    envelope[max(0, near - guard):min(len(envelope), near + guard + 1)] = 0
    candidate = first + int(np.argmax(envelope))
    _, current_q, _ = pilot_detect(x8, lo[centre:centre + n])
    d, candidate_q, _ = pilot_detect(x8, lo[candidate:candidate + n])
    # The candidate segment must also have a strong, unambiguous pilot peak.
    if candidate_q < min_q or candidate_q <= current_q * 1.1:
        return None
    if not envelope_match(pilot_envelope_similarity(x8, lo[candidate:candidate + n], d)):
        return None
    return (candidate + d) / FS_LO, current_q, candidate_q


class Tracker:
    """Phase and frequency lock of the Mac playback to the phone.

    Detector: pilot_detect on the last TRK_WIN seconds of the microphone.
      e  = phone time - Mac target time (s). Positive = the phone is later.
    Loop filter (PI) and actuator (rate of the playback anchor t0):
      I += Ki * e * dt
      u  = Kp * e + I          d(t0)/dt = u     (Mac speed = -u)
    Closed loop: natural frequency sqrt(Ki), damping Kp / (2 sqrt(Ki)).
    """

    def __init__(self, eng, outs, lo, cfg):
        self.eng, self.outs, self.lo, self.cfg = eng, outs, lo, cfg
        self.I = 0.0
        self.n_last = eng.n_in
        self.coast = 0.0
        self.good = self.updates = self.steps = 0
        self.was_locked = False
        self.big = []                   # large errors seen after LOCK
        self.stage = "PULL-IN"
        self.alt_thread = None
        self.alt_result = None
        self.alt_anchor = None
        self.alt_since = None
        self.alt_seen = None
        self.alt_quality = None

    def due(self):
        return self.eng.n_in - self.n_last >= TRK_UPD * self.eng.fs

    def update(self):
        eng, cfg, o = self.eng, self.cfg, self.outs[0]
        pl = o["player"]
        dt = (eng.n_in - self.n_last) / eng.fs
        self.n_last = eng.n_in
        self.updates += 1
        x, t_w = eng.latest(TRK_WIN)
        e = q = None
        envelope_scores = None
        delay = 0.0
        view = {}
        if x is not None:
            x8 = signal.resample_poly(x, 1, eng.fs // FS_LO)
            n = len(x8)
            t_c = t_w + TRK_WIN / 2                     # window centre
            delay = pl.now - t_c
            with pl.lock:
                t0, rate = pl.t0, pl.rate
            # Anchor of the Mac target at the window centre, at the microphone.
            t_a = t0 - rate * delay + o["e"] - (cfg["trim_ms"] + o["trim"]) / 1000
            exact = (t_w - t_a) * FS_LO
            i0 = int(round(exact))
            if i0 >= 0 and i0 + n <= len(self.lo):
                seg = self.lo[i0: i0 + n]
                d, q, env = pilot_detect(x8, seg)
                envelope_scores = pilot_envelope_similarity(x8, seg, d)
                e = -(d - (exact - i0)) / FS_LO
                mid = len(env) // 2
                view = dict(env=env[mid - 40: mid + 41: 2] / (env.max() + 1e-30),   # +/- 5 ms
                            correlation=env[::2] / (env.max() + 1e-30),
                            mic=_bands8(x8), file=_bands8(seg), envelope_bands=envelope_scores)
                if self.alt_thread is not None and not self.alt_thread.is_alive():
                    result = self.alt_result
                    self.alt_thread = None
                    self.alt_result = None
                    if result is None:
                        self.alt_anchor = self.alt_since = self.alt_seen = self.alt_quality = None
                    else:
                        candidate_anchor, observed, quality = result
                        if (self.alt_anchor is None or abs(candidate_anchor - self.alt_anchor) > 0.05
                                or observed - self.alt_seen > 2.5):
                            self.alt_since = observed
                        self.alt_anchor, self.alt_seen, self.alt_quality = candidate_anchor, observed, quality
                        if observed - self.alt_since >= ALT_CONFIRM:
                            correction = candidate_anchor - pl.t0
                            for output in self.outs:
                                output["player"].shift(correction)
                            self.steps += 1
                            self.alt_anchor = self.alt_since = self.alt_seen = self.alt_quality = None
                            self.big = []
                            self.good = 0
                            self.stage = "PULL-IN"
                            return dict(stage=self.stage, e_ms=None, q=None, p_ppm=0.0,
                                        i_ppm=-self.I * 1e6, f_ppm=-self.I * 1e6, delay=delay,
                                        coast=0.0, updates=self.updates, steps=self.steps, kp=cfg["kp"], ki=cfg["ki"], **view)
                if self.alt_thread is None:
                    def find_alternative(samples=x8.copy(), expected=exact / FS_LO, timestamp=t_w,
                                         adjustment=rate * delay - o["e"] + (cfg["trim_ms"] + o["trim"]) / 1000):
                        try:
                            match = alternative_match(samples, self.lo, expected, cfg["min_q"])
                            if match:
                                position, _, quality = match
                                self.alt_result = (timestamp - position + adjustment, timestamp, quality)
                        except Exception:
                            self.alt_result = None
                    self.alt_thread = threading.Thread(target=find_alternative, daemon=True)
                    self.alt_thread.start()
        kp, ki, lim = cfg["kp"], cfg["ki"], TRK_MAX_PPM * 1e-6
        P = 0.0
        if e is None or q < cfg["min_q"] or not envelope_match(envelope_scores):
            self.coast += dt                            # hold the frequency, no phase term
            self.good = 0
            checking = self.alt_seen is not None and t_w is not None and t_w - self.alt_seen < 2.5
            self.stage = "LOST" if self.coast > TRK_LOST and not checking else "COAST"
        elif abs(e) > TRK_STEP and self.was_locked:
            # After lock, require a consistent large shift for 15 seconds.
            self.big.append((eng.n_in / eng.fs, e))
            self.good = 0
            self.stage = "HOLD"
            if max(v for _, v in self.big) - min(v for _, v in self.big) >= 0.001:
                self.big = self.big[-1:]
            if self.big[-1][0] - self.big[0][0] >= ALT_CONFIRM:
                for p_ in self.outs:
                    p_["player"].shift(float(np.mean([v for _, v in self.big])))
                self.steps += 1
                self.big = []
                self.stage = "PULL-IN"
        elif abs(e) > TRK_STEP:
            for p_ in self.outs:                        # large error at the start: step, do not slew
                p_["player"].shift(e)
            self.steps += 1
            self.coast, self.good, self.stage = 0.0, 0, "PULL-IN"
        else:
            self.coast = 0.0
            self.big = []
            self.I = float(np.clip(self.I + ki * e * dt, -lim, lim))
            P = kp * e
            self.good = self.good + 1 if abs(e) < TRK_LOCK else 0
            self.stage = "LOCK" if self.good >= 3 else "PULL-IN"
            self.was_locked = self.was_locked or self.stage == "LOCK"
        u = float(np.clip(P + self.I, -lim, lim))
        for p_ in self.outs:
            p_["player"].rate = u
        return dict(stage=self.stage, e_ms=None if e is None else e * 1000, q=q,
                    p_ppm=-P * 1e6, i_ppm=-self.I * 1e6, f_ppm=-u * 1e6, delay=delay,
                    coast=self.coast, updates=self.updates, steps=self.steps,
                    candidate_seconds=0.0 if self.alt_since is None else self.alt_seen - self.alt_since,
                    candidate_q=self.alt_quality, kp=kp, ki=ki, **view)


def sync_loop(eng, get_lib, cfg, stop, resync, report):
    """ACQUIRE -> PULL-IN -> LOCK, until stop is set.

    cfg keys: trim_ms, listen (s), track, kp, ki, min_q, outs. Each item of
    outs is a speaker: a dict with player, e (round-trip error, s) and trim (ms).
    report(state, info) gets the status.
    """
    fails, n_clean, recal = 0, eng.n_in, False   # n_clean: first sample with no Mac playback in it
    while not stop.is_set():
        report("listening", None)
        snip, t_a = eng.grab(cfg["listen"], stop)
        if snip is None:
            break
        t_proc = time.time()
        if np.sqrt(np.mean(snip ** 2)) < 1e-4:
            report("silence", None)
            fails = 0
            continue
        # After a failure, use a longer snippet (repetitive music is ambiguous).
        want = min(cfg["listen"] * (1 + fails), MAX_LISTEN, (eng.n_in - n_clean) / eng.fs)
        if want > cfg["listen"] + 0.5:
            snip, t_a = eng.latest(want)
        report("matching", dict(window=len(snip) / eng.fs))
        r = acquire(snip, eng.fs, get_lib())
        if r is None or not r["ok"]:
            report("no match", r)
            fails += 1
            continue
        fails = 0
        ent = r["ent"]
        ensure(ent, audio=True)
        tracking = bool(cfg.get("track", True))
        outs = list(cfg["outs"])
        for o in outs:
            o["player"].play(ent["audio"], t_a - r["pos"] - o["e"] + (cfg["trim_ms"] + o["trim"]) / 1000,
                             notch=tracking)
        trk = Tracker(eng, outs, ent["lo"], cfg) if tracking else None
        report("playing", dict(name=ent["name"], length=ent["dur"], proc=time.time() - t_proc,
                               tracking=tracking, **{k: r[k] for k in
                                                     ("pos", "pos_c", "sim", "uniq_c", "score", "unique", "agree")}))
        while not (outs[0]["player"].done.is_set() or stop.is_set() or resync.is_set()):
            time.sleep(0.02)
            if trk is not None and trk.due():
                st = trk.update()
                report("track", st)
                if st["stage"] == "LOST":           # phone paused, stopped or changed
                    report("lost", None)
                    break
                if st["stage"] == "JUMP":
                    report("jump", st)
                    recal = True
                    break
        resync.clear()
        for o in outs:
            o["player"].stop()
        time.sleep(0.3)                             # let the Mac sound decay
        if recal and cfg.get("recal") and not stop.is_set():
            cfg["recal"]()
        recal = False
        n_clean = eng.n_in
    for o in cfg["outs"]:
        o["player"].stop()
    report("idle", None)


def play_loop(eng, ent, cfg, stop, report, start_at=0.0):
    """Play one track from the start on all speakers. No phone is necessary."""
    ensure(ent, audio=True, reference=False)
    outs = list(cfg["outs"])
    # Core Audio can return from start() before it gives us the first DAC timestamp.
    deadline = time.monotonic() + 3.0
    while eng.player.now == 0.0:
        if stop.wait(0.01):
            return
        if time.monotonic() >= deadline:
            raise RuntimeError("The output device did not start its audio clock.")
    # All speakers must be heard at the same time at the microphone.
    t_start = eng.player.now + 0.3 + max(0.0, max(o["e"] for o in outs))
    for o in outs:
        o["player"].play(ent["audio"], t_start - o["e"] + (cfg["trim_ms"] + o["trim"]) / 1000 - start_at)
    report("playing", dict(name=ent["name"], pos=start_at, length=ent["dur"], tracking=False))
    while not (outs[0]["player"].done.is_set() or stop.is_set()):
        time.sleep(0.05)
    for o in outs:
        o["player"].stop()
    report("idle", None)


# ------------------------------------------------------------ music analysis --
OLLAMA = "http://localhost:11434"
AUDIO_MODEL, TEXT_MODEL = "lfm3-audio", "ornith"
AN_SUFFIX, AN_VERSION = ".misync.yaml", 2
NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_KS = {"major": [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
       "minor": [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]}
Q_GENRE = ("Listen to this music clip. Name the genre, the mood and the tempo feel. "
           "Answer in one short line.")
Q_INSTR = "List every instrument or sound source you can hear in this music clip, separated by commas."


def _ollama(path, body, timeout):
    import urllib.request
    req = urllib.request.Request(OLLAMA + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def music_facts(lo):
    """Tempo, key and spectral balance by signal processing (5 minutes from the middle)."""
    a = max(0, len(lo) // 2 - 150 * FS_LO)
    x = lo[a: a + 300 * FS_LO]
    # Tempo: autocorrelation of the spectral flux, 100 frames/s.
    _, _, z = signal.stft(x, fs=FS_LO, nperseg=256, noverlap=176, boundary=None, padded=False)
    mag = np.log1p(50 * np.abs(z) / (np.abs(z).mean() + 1e-12))
    flux = np.maximum(np.diff(mag, axis=1), 0).sum(axis=0)
    flux -= flux.mean()
    ac = signal.correlate(flux, flux, mode="full", method="fft")[len(flux) - 1:]
    lags = np.arange(25, min(151, len(ac)))                 # 240 to 40 beats/minute
    prior = np.exp(-0.5 * (np.log2(60 / (lags * 0.01) / 120) / 0.7) ** 2)
    k = int(lags[np.argmax(ac[lags] * prior)])
    beat = k * 0.01
    if 16 * k + 9 < len(ac):                                # refine on 16 beats
        j = 16 * k - 8 + int(np.argmax(ac[16 * k - 8: 16 * k + 9]))
        beat = j * 0.01 / 16
    # Key: pitch-class energy against the Krumhansl key profiles.
    f, _, z = signal.stft(x, fs=FS_LO, nperseg=4096, noverlap=2048, boundary=None, padded=False)
    p = (np.abs(z) ** 2).sum(axis=1)
    sel = (f >= 65) & (f <= 2000)
    pc = np.round(12 * np.log2(f[sel] / 261.626)).astype(int) % 12
    chroma = np.bincount(pc, weights=np.sqrt(p[sel]), minlength=12)
    scores = sorted(((float(np.corrcoef(np.roll(prof, t), chroma)[0, 1]), f"{NOTES[t]} {mode}")
                     for mode, prof in _KS.items() for t in range(12)), reverse=True)
    band = lambda lo_f, hi_f: float(p[(f >= lo_f) & (f < hi_f)].sum())
    tot = band(60, 4000) + 1e-30
    return dict(tempo_bpm=round(60 / beat, 1), beat_s=round(beat, 4), key=scores[0][1],
                key_alternative=scores[1][1], key_margin=round(scores[0][0] - scores[1][0], 3),
                balance_pct=dict(low_60_250=round(100 * band(60, 250) / tot),
                                 mid_250_1000=round(100 * band(250, 1000) / tot),
                                 high_1000_4000=round(100 * band(1000, 4000) / tot)))


def listen_clips(audio, n_clips=5, seconds=20):
    """Send clips of the file to the audio model. Return a list of dict(at_s, heard)."""
    import base64
    import io
    import soundfile as sf
    out = []
    dur = len(audio) / FS
    for frac in np.linspace(0.1, 0.9, n_clips):
        at = max(0.0, min(frac * dur, dur - seconds))
        seg = audio[int(at * FS): int((at + seconds) * FS)].mean(axis=1)
        y = signal.resample_poly(seg, 1, 3)                # 16 kHz
        buf = io.BytesIO()
        sf.write(buf, (0.8 * y / (np.abs(y).max() + 1e-9)).astype(np.float32), 16000, format="WAV", subtype="PCM_16")
        b64 = base64.b64encode(buf.getvalue()).decode()
        heard = []
        for q in (Q_GENRE, Q_INSTR):
            r = _ollama("/v1/chat/completions", {
                "model": AUDIO_MODEL, "temperature": 0.2,
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": q},
                    {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}}]}]}, 120)
            if r.get("usage", {}).get("prompt_tokens", 0) < 100:
                raise RuntimeError("the audio model did not receive the audio")
            heard.append(" ".join(r["choices"][0]["message"]["content"].split())[:300])
        out.append(dict(at_s=round(float(at)), genre_mood=heard[0], instruments=heard[1]))
    return out


def producer_plan(name, facts, clips):
    """Ask the text model for genre, instruments and extra layers. Return a dict."""
    prompt = (
        f"Track: {name}\n"
        f"Measured: tempo {facts['tempo_bpm']} BPM, key {facts['key']} (alternative {facts['key_alternative']}), "
        f"energy low/mid/high {facts['balance_pct']}\n"
        "An audio model listened to clips of the track:\n"
        + "\n".join(f"- at {c['at_s']} s: {c['genre_mood']} | instruments: {c['instruments']}" for c in clips)
        + "\n\nThe audio model is small and makes errors. Use the majority of the clips.\n"
        "Return one JSON object with these keys:\n"
        '  "genre": string, "subgenre": string, "mood": string,\n'
        '  "instruments": array of 3 to 6 strings (what the track already contains),\n'
        '  "add": array of 3 to 5 objects {"name": string, "role": string, "why": string}\n'
        "The add list is extra instruments to play together with the track, to help the listener to stay in a "
        "state of focus (flow). Choose only from this list, and use the exact name: "
        + ", ".join(f"{k} ({v[0]})" for k, v in INSTRUMENTS.items())
        + ". Do not choose an instrument that the track already contains. Give a reason from the measured "
        "data or from what the audio model heard. Keep each string shorter than 80 characters.")
    r = _ollama("/api/chat", {"model": TEXT_MODEL, "stream": False, "think": False, "format": "json",
                              "options": {"temperature": 0.3},
                              "messages": [{"role": "system", "content": "You are a music producer. Answer with one JSON object only."},
                                           {"role": "user", "content": prompt}]}, 300)
    text = r["message"]["content"]
    d = json.loads(text[text.index("{"): text.rindex("}") + 1])
    s = lambda v: " ".join(str(v).split())[:80]
    return dict(genre=s(d.get("genre", "")), subgenre=s(d.get("subgenre", "")), mood=s(d.get("mood", "")),
                instruments=[s(i) for i in list(d.get("instruments", []))[:6]],
                add=[dict(name=s(a.get("name", "")).lower(), role=s(a.get("role", "")), why=s(a.get("why", "")))
                     for a in list(d.get("add", []))[:5]
                     if isinstance(a, dict) and s(a.get("name", "")).lower() in INSTRUMENTS])


def analysis_load(path):
    for candidate in _read_cache_paths(path, AN_SUFFIX):
        try:
            import yaml
            st = os.stat(path)
            with open(candidate) as f:
                d = yaml.safe_load(f)
            if (d["version"] == AN_VERSION and d["size"] == st.st_size and d["mtime_ns"] == st.st_mtime_ns
                    and not d.get("notes")):          # an incomplete analysis is run again
                return d
        except Exception:
            pass
    return None


def analyse(ent, force=False, say=print):
    """Analyse one track (signal processing + audio model + text model). Saved beside the music file."""
    if ent["path"] and not force:
        d = analysis_load(ent["path"])
        if d:
            return d
    ensure(ent, audio=True)
    d = dict(file=ent["name"], version=AN_VERSION, analysed=time.strftime("%Y-%m-%d %H:%M"),
             duration_s=round(ent["dur"], 1), facts=music_facts(ent["lo"]),
             models=dict(audio=AUDIO_MODEL, text=TEXT_MODEL), listening=[], notes=[],
             genre="", subgenre="", mood="", instruments=[], add=[])
    try:
        d["listening"] = listen_clips(ent["audio"])
    except Exception as err:
        d["notes"].append(f"audio model {AUDIO_MODEL} failed: {str(err)[:120]}")
    if d["listening"]:
        try:
            d.update(producer_plan(ent["name"], d["facts"], d["listening"]))
        except Exception as err:
            d["notes"].append(f"text model {TEXT_MODEL} failed: {str(err)[:120]}")
    if ent["path"]:
        try:
            import yaml
            st = os.stat(ent["path"])
            d["size"], d["mtime_ns"] = st.st_size, st.st_mtime_ns
            with open(cache_path(ent["path"], AN_SUFFIX), "w") as f:
                f.write("# misync music analysis. Tempo and key are measured. Genre, instruments and the\n"
                        "# add list are the opinion of two local models and can be wrong.\n")
                yaml.safe_dump(d, f, sort_keys=False, allow_unicode=True, width=120)
        except Exception as err:
            d["notes"].append(f"analysis file not saved: {str(err)[:80]}")
    return d


def analysis_line(d):
    """One status line for an analysis."""
    f = d["facts"]
    head = " / ".join(x for x in (d["genre"], d["subgenre"]) if x) or "genre not known"
    parts = [f"♪ {head}", f"{f['tempo_bpm']:.0f} BPM", f["key"]]
    if d["mood"]:
        parts.append(d["mood"])
    line = " · ".join(parts)
    if d["instruments"]:
        line += " | has: " + ", ".join(d["instruments"])
    if d["add"]:
        line += " | suggested: " + ", ".join(a["name"] for a in d["add"])
    return line


# ------------------------------------------------------------ extra layers --
INSTRUMENTS = {   # name: (description, default level)
    "trumpet": ("trumpets, one slow phrase in each 8 bars", 0.4),
    "sax":     ("alto sax, one slow phrase in each 8 bars", 0.45),
    "horn":    ("french horns, one long low phrase in each 8 bars", 0.45),
    "flute":   ("flute, one high phrase in each 8 bars", 0.4),
    "strings": ("string ensemble, sustained chord", 0.4),
    "guitar":  ("acoustic guitar, two quiet notes in each second bar", 0.5),
    "claves":  ("wood sticks, two soft hits in each 4 bars", 0.4),
    "snare":   ("soft snare on beat 4", 0.35),
    "shaker":  ("quiet shaker on each half beat", 0.35),
    "pad":     ("soft sustained chord (synthesised)", 0.5),
    "sub":     ("low drone on the key note (synthesised)", 0.5),
    "arp":     ("quiet arpeggio, last 4 bars of each 16 (synthesised)", 0.4),
    "vinyl":   ("record crackle and hiss (synthesised)", 0.4),
    "monks":   ("distant male choir, long notes (synthesised, no choir recording on this Mac)", 0.6),
}
# Recorded samples that GarageBand and Logic install on the Mac. If a file is not
# there, the instrument is synthesised.
_GB = "/Library/Application Support/GarageBand/Instrument Library/Sampler/Sampler Files"
_LG = "/Library/Application Support/Logic"
SAMPLES = {   # name: (file pattern, kind). notes = one file for each note, sliced = one file with many notes
    "trumpet": (_GB + "/Trumpets/Trumpets_nA_sus_mf/*.wav", "notes"),
    "sax":     (_GB + "/Alto Sax/*", "notes"),
    "horn":    (_GB + "/French Horns/French Horns_nA_sus_mf/*.wav", "notes"),
    "flute":   (_GB + "/Flute Solo/Flute_LV_na_sus_mf/*.wav", "notes"),
    "strings": (_GB + "/String Ensemble/*n7a*.wav", "notes"),
    "guitar":  (_LG + "/EXS Factory Samples/07 Guitars/02 Acoustic Guitars/Acoustic Guitar_consolidated.caf", "sliced"),
    "snare":   (_LG + "/Ultrabeat Samples/Drum Machine Designer/Deep Tech GB/Snare_1_DeepTech_GB.aif", "shot"),
    "shaker":  (_LG + "/Ultrabeat Samples/Drum Machine Designer/Deep Tech GB/Shaker_1_DeepTech_GB.aif", "shot"),
    "claves":  (_LG + "/Ultrabeat Samples/Drum Machine Designer/Crate Digger GB/Clave_CrateDigger_GB.aif", "shot"),
}
_bank = {}                # name -> list of (midi note, mono float32 at FS), or None if there are no samples


def _f0(y, fs, lowest=45.0):
    """Pitch of a recorded note, Hz (autocorrelation of 0.5 s after the attack)."""
    a = int(0.35 * fs)
    x = y[a: a + int(0.5 * fs)] if len(y) > a + int(0.3 * fs) else y
    x = x - x.mean()
    ac = signal.correlate(x, x, mode="full", method="fft")[len(x) - 1:]
    lo, hi = int(fs / 2000), min(int(fs / lowest), len(ac) - 2)
    seg = ac[lo:hi]
    pk, _ = signal.find_peaks(seg, height=0.8 * seg.max())
    k = lo + (int(pk[0]) if len(pk) else int(np.argmax(seg)))
    a_, b_, c_ = ac[k - 1], ac[k], ac[k + 1]
    return fs / (k + (0.5 * (a_ - c_) / (a_ - 2 * b_ + c_) if a_ - 2 * b_ + c_ < 0 else 0.0))


def _trim(y, fs):
    """Remove the silence before the attack, so that the note starts on the beat."""
    k = np.nonzero(np.abs(y) > 0.03 * np.abs(y).max())[0]
    return y[max(0, int(k[0]) - int(0.003 * fs)):] if len(k) else y


def sample_bank(instr):
    """Load the recorded samples of one instrument. Return a list of (midi, samples) or None."""
    if instr in _bank:
        return _bank[instr]
    bank = None
    if instr in SAMPLES:
        import glob
        import soundfile as sf
        pattern, kind = SAMPLES[instr]
        files = sorted(glob.glob(pattern))
        try:
            notes = []
            for p in files:
                y, fs = sf.read(p, dtype="float32", always_2d=True)
                y = y.mean(axis=1)
                if kind == "sliced":                         # find each recorded note in one long file
                    hop = fs // 100
                    env = np.sqrt(np.maximum(signal.fftconvolve(y ** 2, np.ones(hop) / hop, mode="same")[::hop], 0))
                    db = 20 * np.log10(env + 1e-6)
                    on = np.nonzero((db[1:] - db[:-1] > 12) & (db[1:] > -35))[0]
                    on = on[np.insert(np.diff(on) > 20, 0, True)]
                    for i, o in enumerate(on):
                        end = min(on[i + 1] - 5 if i + 1 < len(on) else len(db), o + 600)
                        seg = y[max(0, o * hop - int(0.015 * fs)): end * hop]
                        if len(seg) > fs and np.abs(seg).max() > 0.3:
                            notes.append((seg, fs, 75.0))
                else:
                    notes.append((y, fs, 45.0))
            out = {}
            for y, fs, lowest in notes:
                y = _trim(y, fs)
                g = gcd(FS, fs)
                y = signal.resample_poly(y, FS // g, fs // g).astype(np.float32) if fs != FS else y
                midi = 0.0 if kind == "shot" else 69 + 12 * np.log2(_f0(y, FS, lowest) / 440)
                if kind == "shot" or 28 <= midi <= 100:
                    out.setdefault(int(round(midi)), (float(midi), y / (np.abs(y).max() + 1e-9)))   # first = softest
            bank = [out[k] for k in sorted(out)] or None
        except Exception:
            bank = None
    _bank[instr] = bank
    return bank


def _sample_note(instr, freq, dur, fs=FS):
    """One note from the recorded samples (nearest sample, shifted to the pitch). None if no samples."""
    bank = sample_bank(instr)
    if not bank:
        return None
    if SAMPLES[instr][1] == "shot":
        return bank[0][1]
    midi = 69 + 12 * np.log2(freq / 440)
    lo, hi = bank[0][0] - 2, bank[-1][0] + 2
    while midi < lo:                                         # stay in the range of the instrument
        midi += 12
    while midi > hi:
        midi -= 12
    m_s, y = min(bank, key=lambda b: abs(b[0] - midi))
    ratio = 2 ** ((midi - m_s) / 12)
    n = int(min(dur * fs, (len(y) - 2) / ratio))
    out = np.interp(np.arange(n) * ratio, np.arange(len(y)), y)
    release = 0.5 if instr in ("strings", "horn") else 0.25
    return out * _env(n, 0.03 if instr in ("strings", "horn", "flute") else 0.004, release)


LAYER_SCALE = 0.11        # full-scale level of one instrument at level 1.0 (the track is near 1.0)
_ONSET_BIAS = 0.011       # s, measured delay of the onset detector (see selftest)


def beat_grid(lo, beat_s):
    """Beat times of a track. Return (times_s, index, period_s). index % 4 == 0 is beat 1 of a bar."""
    hop = 40
    fr = FS_LO / hop                                     # 200 frames/s
    f, _, z = signal.stft(lo, fs=FS_LO, nperseg=256, noverlap=256 - hop, boundary=None, padded=False)
    mag = np.log1p(50 * np.abs(z) / (np.abs(z).mean() + 1e-12)).astype(np.float32)
    d = np.maximum(np.diff(mag, axis=1), 0)
    flux, hi, low = d.sum(axis=0), d[f >= 1500].sum(axis=0), mag[f < 200, 1:].sum(axis=0)
    t = (np.arange(len(flux)) + 1) / fr - _ONSET_BIAS + 256 / FS_LO
    # Period: the value that gives the sharpest phase histogram over the track.
    best = (0.0, beat_s)
    for p in beat_s * (1 + np.linspace(-0.004, 0.004, 201)):
        nb = int(round(p * fr))
        h = np.bincount(((t % p) / p * nb).astype(int) % nb, weights=flux, minlength=nb)
        if h.max() / h.mean() > best[0]:
            best = (h.max() / h.mean(), p)
    p = best[1]
    nb = int(round(p * fr))
    # Phase in 32 s windows (16 s step), followed from window to window.
    times, prev = [], None
    step, dur = 16.0, len(lo) / FS_LO
    for a in np.arange(0, dur, step):
        sel = (t >= a - 8) & (t < a + step + 8)
        h = np.bincount(((t[sel] % p) / p * nb).astype(int) % nb, weights=flux[sel], minlength=nb)
        h = np.convolve(np.concatenate((h[-2:], h, h[:2])), np.ones(3) / 3, mode="same")[2:-2]
        phi = (int(np.argmax(h)) + 0.5) / nb * p
        if prev is not None:
            phi += p * round((prev - phi) / p)           # continuous phase
        prev = phi
        n0 = int(np.ceil((a - phi) / p))
        k = np.arange(n0, n0 + int(step / p) + 2)
        bt = phi + k * p
        times.extend(bt[(bt >= a) & (bt < min(a + step, dur))])
    times = np.array(times)
    idx = np.round((times - times[0]) / p).astype(int)
    # Bar phase: the track's own snare or clap (high-band onsets) is on beats 2 and 4.
    def at(env, tt):
        return env[np.clip(np.round((tt + _ONSET_BIAS - 256 / FS_LO) * fr).astype(int), 0, len(env) - 1)]
    odd = at(hi, times[idx % 2 == 1]).mean() > at(hi, times[idx % 2 == 0]).mean()
    off = 0 if odd else 1                                # shift so that odd index = beats 2 and 4
    cand = [(at(low, times[(idx + off + s) % 4 == 0]).mean(), s) for s in (0, 2)]
    return times, idx + off + max(cand)[1], float(p)


def _env(n, attack, release, fs=FS):
    e = np.ones(n)
    a, r = min(int(attack * fs), n // 2), min(int(release * fs), n // 2)
    if a:
        e[:a] = np.linspace(0, 1, a)
    if r:
        e[-r:] *= np.linspace(1, 0, r)
    return e


_note_cache = {}


def _note(instr, freq, dur, fs=FS):
    """One note of one instrument, mono float32."""
    key = (instr, round(freq, 1), round(dur, 3))
    if key in _note_cache:
        return _note_cache[key]
    rng = np.random.default_rng(abs(hash(key)) % (1 << 32))
    recorded = _sample_note(instr, freq, dur) if instr in SAMPLES else None
    if recorded is None and instr in ("horn", "flute", "strings"):       # no samples: nearest synthesised sound
        return _note({"horn": "trumpet", "flute": "arp", "strings": "pad"}[instr], freq, dur)
    n = int(dur * fs)
    t = np.arange(n) / fs
    if recorded is not None:
        y = recorded
    elif instr == "trumpet":                               # FM brass: brightness follows the envelope
        e = _env(n, 0.09, 0.25) * (0.75 + 0.25 * np.sin(np.pi * np.minimum(t / dur, 1)))    # swell
        vib = 1 + 0.003 * np.sin(2 * np.pi * 5.2 * t) * np.clip((t - 0.4) / 0.5, 0, 1)
        ph = 2 * np.pi * freq * np.cumsum(vib) / fs
        y = e * np.sin(ph + (0.4 + 1.6 * e) * np.sin(ph))                                   # low index = muted
    elif instr == "sax":                                 # reed harmonics through two formants + breath
        e = _env(n, 0.12, 0.3)
        vib = 1 + 0.004 * np.sin(2 * np.pi * 5 * t) * np.clip((t - 0.2) / 0.3, 0, 1)
        ph = 2 * np.pi * freq * np.cumsum(vib) / fs
        y = np.zeros(n)
        for h in range(1, 19):
            fh = freq * h
            if fh > 7000:
                break
            g = (1 / h ** 0.9) * (0.25 + np.exp(-0.5 * ((fh - 650) / 300) ** 2) + 0.6 * np.exp(-0.5 * ((fh - 1750) / 450) ** 2))
            y += g * np.sin(h * ph + rng.uniform(0, 6.28))
        breath = signal.sosfilt(signal.butter(2, [800, 5000], btype="band", fs=fs, output="sos"), rng.standard_normal(n))
        y = e * (y + 0.05 * breath * np.abs(y).max())
    elif instr == "guitar":                              # plucked string: partials with faster decay when higher
        y = np.zeros(n)
        for h in range(1, 15):
            if freq * h > 6000:
                break
            y += np.sin(np.pi * h * 0.2) / h * np.exp(-t * (6 + 5 * h)) * np.sin(2 * np.pi * freq * h * t)
        y *= _env(n, 0.002, 0.01)
    elif instr == "arp":
        y = _env(n, 0.005, 0.05) * np.exp(-t * 7) * (np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(4 * np.pi * freq * t))
    elif instr == "pad":
        y = sum(np.sin(2 * np.pi * freq * dt * t + rng.uniform(0, 6.28)) + 0.3 * np.sin(4 * np.pi * freq * dt * t)
                for dt in (0.996, 1.0, 1.004)) * _env(n, 0.8, 1.0)
    elif instr == "sub":
        y = np.sin(2 * np.pi * freq * t) * (0.85 + 0.15 * np.sin(2 * np.pi * 0.25 * t)) * _env(n, 0.5, 0.5)
    elif instr == "monks":                               # 5 male voices, vowel formants, 2.5 s reverberation
        y = np.zeros(n)
        for _ in range(5):
            det = 2 ** (rng.uniform(-8, 8) / 1200)
            vib = 1 + 0.004 * np.sin(2 * np.pi * rng.uniform(4.5, 5.5) * t + rng.uniform(0, 6.28))
            ph = 2 * np.pi * freq * det * np.cumsum(vib) / fs
            for h in range(1, 40):
                fh = freq * h
                if fh > 3800:
                    break
                g = (1 / h ** 1.2) * (0.05 + np.exp(-0.5 * ((fh - 520) / 110) ** 2) + 0.5 * np.exp(-0.5 * ((fh - 950) / 130) ** 2)
                                     + 0.25 * np.exp(-0.5 * ((fh - 3000) / 250) ** 2))
                y += g * np.sin(h * ph + rng.uniform(0, 6.28))
        y *= _env(n, 0.35, 0.5)
        tr = np.arange(int(2.5 * fs)) / fs
        ir = signal.sosfilt(signal.butter(2, 3500, btype="low", fs=fs, output="sos"), rng.standard_normal(len(tr))) * np.exp(-tr / 0.55)
        wet = signal.fftconvolve(y, ir)
        y = np.concatenate((y, np.zeros(len(ir) - 1))) / (np.abs(y).max() + 1e-9) + 1.2 * wet / (np.abs(wet).max() + 1e-9)
    elif instr == "claves":                              # outside the 2.0-2.8 kHz pilot band
        y = (np.sin(2 * np.pi * 1250 * t) + 0.5 * np.sin(2 * np.pi * 3300 * t)) * np.exp(-t * 45) * _env(n, 0.001, 0.005)
    elif instr == "snare":
        noise = signal.sosfilt(signal.butter(2, [900, 9000], btype="band", fs=fs, output="sos"), rng.standard_normal(n))
        y = 0.25 * np.sin(2 * np.pi * 185 * t) * np.exp(-t * 30) + noise * np.exp(-t * 16)
        y *= _env(n, 0.012, 0.02)                           # slow attack = brush
    elif instr == "shaker":
        noise = signal.sosfilt(signal.butter(2, 5000, btype="high", fs=fs, output="sos"), rng.standard_normal(n))
        y = noise * np.sin(np.pi * np.minimum(t / dur, 1)) ** 2
    else:
        y = np.zeros(n)
    if instr in ("trumpet", "sax", "horn", "flute", "strings", "guitar", "arp", "claves", "snare"):
        if recorded is None and instr in ("trumpet", "sax", "arp", "guitar"):     # dark tone for synthesised notes
            y = signal.sosfilt(signal.butter(2, 1800 if instr != "guitar" else 2500, btype="low", fs=fs, output="sos"), y)
        tr = np.arange(int(1.6 * fs)) / fs                   # room: the instrument sounds distant
        ir = signal.sosfilt(signal.butter(2, 3000, btype="low", fs=fs, output="sos"), rng.standard_normal(len(tr))) * np.exp(-tr / 0.35)
        wet = signal.fftconvolve(y, ir)
        y = np.concatenate((y, np.zeros(len(ir) - 1))) / (np.abs(y).max() + 1e-9) + (0.45 if recorded is not None else 0.9) * wet / (np.abs(wet).max() + 1e-9)
    y = (y / (np.abs(y).max() + 1e-9)).astype(np.float32)
    if len(_note_cache) < 400:
        _note_cache[key] = y
    return y


def _scale(key):
    """Five safe notes (pentatonic) of a key as semitones above C, and the root."""
    name, mode = key.split()
    root = NOTES.index(name)
    steps = [0, 3, 5, 7, 10] if mode == "minor" else [0, 2, 4, 7, 9]
    return root, steps


def render_layers(n_samples, beats, key, selection, levels, fs=FS):
    """Mix the selected instruments on the beat grid of the track. Return mono float32."""
    times, idx, period = beats
    out = np.zeros(n_samples, np.float32)
    root, steps = _scale(key)

    def hz(degree, octave):                              # scale degree -> frequency
        semis = root + steps[degree % 5] + 12 * (degree // 5)
        return 261.626 * 2 ** (semis / 12 + octave - 4)

    def put(instr, t0, freq, beats_long, vel=1.0):
        y = _note(instr, freq, max(0.03, beats_long * period))
        a = int(t0 * fs)
        if 0 <= a < n_samples:
            b = min(n_samples, a + len(y))
            out[a:b] += lvl * vel * y[: b - a]

    # Slow phrases on chord notes (degrees of the 5-note scale: 0 root, 1 third, 3 fifth, 4 seventh).
    # Each entry: (start beat, degree, length in beats). A phrase covers 2 bars.
    phrases = [[(0, 3, 3.0), (4, 1, 2.0), (6.5, 0, 3.5)], [(1, 0, 2.5), (4, 1, 3.0), (7.5, 3, 3.0)],
               [(0, 4, 2.0), (2.5, 3, 4.0), (7, 1, 3.0)], [(2, 1, 4.0), (6, 0, 4.0)], [(0, 0, 6.0), (6.5, 3, 3.0)]]
    for instr in selection:
        lvl = LAYER_SCALE * levels.get(instr, INSTRUMENTS[instr][1])
        if instr == "vinyl":
            rng = np.random.default_rng(7)
            hiss = signal.sosfilt(signal.butter(1, 3000, btype="high", fs=fs, output="sos"), rng.standard_normal(n_samples))
            clicks = np.zeros(n_samples)
            k = rng.integers(0, n_samples, n_samples // (fs // 3))
            clicks[k] = rng.uniform(-1, 1, len(k))
            out += (lvl * (0.03 * hiss + 0.5 * np.convolve(clicks, np.hanning(24), mode="same"))).astype(np.float32)
            continue
        human = np.random.default_rng(abs(hash(instr)) % (1 << 32))
        for t0, i in zip(times, idx):
            bar, beat = i // 4, i % 4
            rng = np.random.default_rng((abs(hash(instr)) + bar // 8) % (1 << 32))
            at = lambda b_: t0 + b_ * period + human.normal(0, 0.004)     # small timing variation
            v = human.uniform(0.7, 1.0)                                    # small level variation
            if instr == "snare" and beat == 3:
                put(instr, at(0), 0, 0.5, v)
            elif instr == "claves" and (bar % 4, beat) in ((1, 2), (3, 3)):
                put(instr, at(0.5 if bar % 4 == 3 else 0), 0, 0.25, v)
            elif instr == "shaker":
                put(instr, at(0), 0, 0.12, 0.45 * v)
                put(instr, at(0.5), 0, 0.12, 0.9 * v)
            elif instr == "guitar" and bar % 2 == 1 and beat == 2:
                put(instr, at(0.5), hz((0, 1, 3)[bar // 2 % 3], 3), 3.0, 0.9 * v)
                put(instr, at(1.5), hz((3, 0, 1)[bar // 2 % 3], 3), 4.0, 0.7 * v)
            elif instr == "arp" and bar % 16 >= 12:
                ramp = 0.4 + 0.6 * ((bar % 16 - 12) * 4 + beat) / 16      # comes in slowly
                for b_ in (0, 0.5):
                    put(instr, at(b_), hz([0, 1, 3, 5, 3, 1, 4, 3][int(2 * (beat + b_))] + 5, 3), 0.9, ramp * v)
            elif instr == "pad" and beat == 0 and bar % 2 == 0:
                for deg in (0, 1, 3):
                    put(instr, t0, hz(deg, 3), 8.4, 0.5)
            elif instr == "sub" and beat == 0 and bar % 2 == 0:
                put(instr, t0, hz(0, 2), 8.2, 1.0)
            elif instr == "monks" and beat == 0 and bar % 4 == 0:
                deg = [0, 0, 1, 0, 3, 1, 0, 0][(bar // 4) % 8]             # one note for each 4 bars
                put(instr, t0, hz(0, 2), 16.0, 0.6)
                put(instr, t0, hz(deg, 3), 16.0, 0.9)
            elif instr == "strings" and beat == 0 and bar % 2 == 0:
                for deg in (0, 1, 3):
                    put(instr, t0, hz(deg, 3), 8.6, 0.6)
            elif instr == "horn" and beat == 0 and bar % 8 == 4:
                for b_, deg, ln in phrases[rng.integers(len(phrases))]:
                    put(instr, at(b_), hz(deg, 3), ln + 1.0, v)
            elif instr == "flute" and beat == 0 and bar % 8 == 0:
                for b_, deg, ln in phrases[rng.integers(len(phrases))]:
                    put(instr, at(b_), hz(deg + 5, 4), ln, v)
            elif instr == "trumpet" and beat == 0 and bar % 8 == 6:
                for b_, deg, ln in phrases[rng.integers(len(phrases))]:
                    put(instr, at(b_), hz(deg, 4), ln, v)
            elif instr == "sax" and beat == 0 and bar % 8 == 2:
                for b_, deg, ln in phrases[rng.integers(len(phrases))]:
                    put(instr, at(b_), hz(deg, 3), ln, v)
    return out


# --------------------------------------------------------------- real audio --
def open_stream(eng, in_dev, out_dev):
    """Microphone plus primary speaker. Return (stream, input name, output name)."""
    import sounddevice as sd

    def cb(indata, outdata, frames, t, status):
        adc = t.inputBufferAdcTime or t.currentTime
        dac = t.outputBufferDacTime or t.currentTime
        if status:
            eng.xruns += 1
        eng.callback(indata, outdata, frames, adc, dac)

    i_info, o_info = sd.query_devices(in_dev, "input"), sd.query_devices(out_dev, "output")
    stream = sd.Stream(samplerate=FS, blocksize=BLOCK, device=(in_dev, out_dev),
                       channels=(1, min(2, o_info["max_output_channels"])),
                       dtype="float32", callback=cb)
    return stream, i_info["name"], o_info["name"]


def open_output(player, out_dev):
    """One more speaker. Return (stream, output name)."""
    import sounddevice as sd

    def cb(outdata, frames, t, status):
        player.render(outdata, frames, t.outputBufferDacTime or t.currentTime)

    info = sd.query_devices(out_dev, "output")
    stream = sd.OutputStream(samplerate=FS, blocksize=BLOCK, device=out_dev,
                             channels=min(2, info["max_output_channels"]),
                             dtype="float32", callback=cb)
    return stream, info["name"]


def load_settings():
    """Read settings.yaml. Return a dict (empty if there is no file)."""
    data = {}
    try:
        import yaml
        path = SETTINGS_FILE if os.path.exists(SETTINGS_FILE) else LEGACY_SETTINGS_FILE
        with open(path) as f:
            data = yaml.safe_load(f) or {}
    except FileNotFoundError:
        pass
    except Exception as err:
        print(f"settings.yaml was not read: {err}")
    if not data.get("calibration_ms"):          # import the calibration of old versions
        try:
            with open(OLD_CAL_FILE) as f:
                data["calibration_ms"] = {k: v * 1000 for k, v in json.load(f).items()}
        except Exception:
            pass
    return data


_settings_lock = threading.Lock()


def save_settings(data):
    try:
        import yaml
        tmp = SETTINGS_FILE + ".tmp"
        with _settings_lock:
            with open(tmp, "w") as f:
                f.write("# misync settings. The program writes this file after each change.\n")
                yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)
            os.replace(tmp, SETTINGS_FILE)
    except Exception as err:
        print(f"settings.yaml was not saved: {err}")


def find_device(name, kind):
    """Device number for a saved device name. None = system default."""
    if name is None:
        return None
    import sounddevice as sd
    for d in sd.query_devices():
        if d["name"] == name and d[f"max_{kind}_channels"] > 0:
            return d["index"]
    print(f"Saved {kind} device '{name}' is not connected. The system default is used.")
    return None


# ----------------------------------------------------------- interactive CLI --
HELP = """Commands (a leading / or \\ is accepted, and a unique prefix, e.g. /cal):
  /load <path>     index a music file or folder, then start to listen
  /play [track]    play a loaded track now on all speakers, no phone necessary
  /tracks          show the loaded tracks
  /analysis        show genre, instruments and the layers to add (from <music>.misync.yaml)
  /analyze         run the music analysis again (lfm3-audio + ornith)
  /instruments     list the instruments that misync can add, with on/off and level
  /add <names>     add instruments, by name or number: /add trumpet sax 5, /add suggested
  /remove <names>  remove instruments: /remove guitar, /remove all
  /level <i> <v>   level of one instrument, 0 to 3
  /layers <v>      overall level of the added instruments, 0 to 3
  /sync            start to listen for the phone, then play with the phone
  /resync          stop the Mac playback and acquire again
  /stop            stop the playback and stop listening
  /track on|off    tracking loop on or off (on = the Mac does not play 2.0-2.8 kHz)
  /gain <Kp> <Ki>  loop gains (default 0.2 0.01)
  /loop            show the loop under the hood: stages, gains, delay, error terms
  /monitor on|off  print one line for each loop update (1 per second)
  /calibrate       measure the round-trip latency error, 3 runs for each speaker
  /autocal on|off  3 calibration chirps at the start of misync (default on). No chirps after the start
  /trim <ms> [k]   set the trim. Positive = the Mac plays later. k = one speaker
  /nudge <ms> [k]  change the trim by this amount, e.g. /nudge -2
  /listen <s>      set the snippet length (default 4 s)
  /devices         show the audio devices
  /input <n>       set the microphone device number
  /output <n> ...  set one or more speaker device numbers, e.g. /output 1 3
  /status          show all settings
  /selftest        run the simulation test
  /help  /quit
Display while the Mac plays with the phone:
  error  -2 ms |-----o-----| +2 ms   phone time minus Mac time. o in the centre = synchronised
  P, I, f          proportional term, integral term and rate command, ppm of Mac speed
  q                detector quality (peak / median). The loop coasts if q < 25
  HOLD             error step > 3 ms after LOCK: the loop waits 15 seconds before stepping
  match            detector output from -5 ms to +5 ms. One narrow peak = good match
  mic / file       level in 8 bands, 200-3800 Hz: what the microphone hears, and the file"""
COMMANDS = ["/load", "/play", "/tracks", "/analysis", "/analyze", "/instruments", "/add", "/remove", "/level", "/layers", "/sync", "/resync", "/stop", "/track", "/gain", "/loop",
            "/monitor", "/calibrate", "/autocal", "/trim", "/nudge", "/listen", "/devices", "/input",
            "/output", "/status", "/selftest", "/help", "/quit"]


def _mmss(s):
    s = max(0, int(s))
    return f"{s // 60:02d}:{s % 60:02d}"


def _bars(v):
    return "".join(BARS[int(round(float(a) * 8))] for a in np.clip(v, 0, 1))


def _meter(e_ms, span=2.0, width=41):
    k = int(round((np.clip(e_ms, -span, span) + span) / (2 * span) * (width - 1)))
    line = ["─"] * width
    line[width // 2] = "┼"
    line[k] = "●"
    return f"-{span:.0f} ms ├" + "".join(line) + f"┤ +{span:.0f} ms"


class App:
    def __init__(self, args):
        st = load_settings()
        self.gui_mixer = dict(st.get("gui_mixer") or {})
        self.outs = []                  # speakers: dicts with name, key, player, e, cal, trim
        self.cfg = {"trim_ms": float(st.get("trim_ms", 0.0)) if args.trim_ms is None else args.trim_ms,
                    "listen": float(st.get("listen_s", 4.0)) if args.listen is None else args.listen,
                    "track": bool(st.get("track", True)),
                    "kp": float(st.get("kp", KP)), "ki": float(st.get("ki", KI)),
                    "min_q": float(st.get("min_q", MIN_Q)),
                    "outs": self.outs,
                    "recal": lambda: self.run_calibration(runs=1)}
        # Devices are saved by name, because the device numbers can change.
        self.saved_in = st.get("input")
        self.saved_outs = st.get("outputs") or [None]
        self.in_dev = args.input_device
        self.out_devs = list(args.output_device) if args.output_device else None
        self.resolved = False
        self.autocal = bool(st.get("autocal", True))
        self.monitor = False
        self.spk_trim = dict(st.get("speaker_trim_ms") or {})     # speaker name -> trim, ms
        self.cal = dict(st.get("calibration_ms") or {})           # "input|output" -> ms
        self.lib, self.music = [], st.get("music")
        self.state, self.info, self.trk = "idle", {}, {}
        self.last = ""                  # result of the last listen cycle
        self.t_listen = self.t_lock = time.time()
        self.proc = 0.6                 # measured match + load time, s
        self.window = 0.0               # length of the snippet in the last match, s
        self.eng = self.worker = None
        self.an_busy = ""               # name of the track in analysis
        self.layers = dict(st.get("layers") or {})          # track name -> list of instruments
        self.levels = {k: float(v) for k, v in (st.get("instrument_levels") or {}).items()}
        self.layer_level = float(st.get("layer_level", 1.0))
        self.ly_busy = False
        self.mode = "sync"
        self.streams = []
        self.in_name = ""
        self.stop, self.resync = threading.Event(), threading.Event()

    def save(self):
        save_settings({
            "music": self.music,
            "input": self.saved_in,
            "outputs": self.saved_outs,
            "trim_ms": self.cfg["trim_ms"],
            "listen_s": self.cfg["listen"],
            "autocal": self.autocal,
            "track": self.cfg["track"],
            "kp": self.cfg["kp"],
            "ki": self.cfg["ki"],
            "min_q": self.cfg["min_q"],
            "layers": self.layers,
            "instrument_levels": self.levels,
            "layer_level": self.layer_level,
            "speaker_trim_ms": self.spk_trim,
            "calibration_ms": self.cal,
            **({"gui_mixer": self.gui_mixer} if self.gui_mixer else {}),
        })

    # ---- audio and worker ----
    def close(self):
        self.stop_sync()
        for st in self.streams:
            try:
                st.close()
            except Exception:
                pass
        self.streams = []

    def open_audio(self, microphone=True, calibrate_on_open=True):
        self.close()
        self.eng = Engine()
        outs = []
        try:
            if not self.resolved:           # first start: use the saved device names
                if self.in_dev is None:
                    self.in_dev = find_device(self.saved_in, "input")
                if self.out_devs is None:
                    self.out_devs = [find_device(n, "output") for n in self.saved_outs]
                    self.out_devs = list(dict.fromkeys(self.out_devs))
                self.resolved = True
            if microphone:
                st, self.in_name, name = open_stream(self.eng, self.in_dev, self.out_devs[0])
            else:
                # Reuse calibration measured for the normal listening position.
                # Device enumeration does not open a microphone stream.
                try:
                    import sounddevice as sd
                    self.in_name = sd.query_devices(self.in_dev, "input")["name"]
                except Exception:
                    self.in_name = self.saved_in or ""
                st, name = open_output(self.eng.player, self.out_devs[0])
            st.start()
            self.streams.append(st)
            outs.append((name, self.eng.player))
            for dev in self.out_devs[1:]:
                player = Player()
                st, name = open_output(player, dev)
                st.start()
                self.streams.append(st)
                outs.append((name, player))
        except Exception as err:
            self.close()
            self.outs[:] = []
            self.out_devs = self.out_devs or [None]
            self.state = "no audio"
            self.last = f"Audio did not start: {err}"
            print(self.last)
            return False
        self.outs[:] = [dict(name=name, key=f"{self.in_name}|{name}", player=player,
                             e=self.cal.get(f"{self.in_name}|{name}", 0.0) / 1000,
                             cal=f"{self.in_name}|{name}" in self.cal,
                             trim=float(self.spk_trim.get(name, 0.0)))
                        for name, player in outs]
        if microphone:
            self.saved_in = None if self.in_dev is None else self.in_name
        self.saved_outs = [None if d is None else o["name"] for d, o in zip(self.out_devs, self.outs)]
        self.state = "idle"
        if microphone and calibrate_on_open and self.autocal:
            # Measured: the latency error changes by 20 ms or more between
            # stream openings. It is constant while the stream stays open.
            print("Automatic calibration (3 chirps for each speaker) ...")
            self.run_calibration(runs=1)
        return True

    def run_calibration(self, runs, stop=None):
        self.state = "calibrating"
        for k, o in enumerate(self.outs, 1):
            print(f"Speaker {k}: {o['name']}")
            e = calibrate(self.eng, o["player"], runs, stop)
            if stop is not None and stop.is_set():
                break
            if e is not None:
                o["e"], o["cal"] = e, True
                self.cal[o["key"]] = round(e * 1000, 3)
            elif o["cal"]:
                print(f"  The stored value {o['e'] * 1000:+.2f} ms is used. It can be wrong for this session.")
        self.state = "idle"
        self.save()

    def report(self, state, info):
        if state == "silence":
            self.last = "silence"
            return
        if state == "no match":
            self.last = "no match"
            if info:
                self.last += (f": fine score {info['score']:.1f} (necessary {MIN_SCORE:.0f}), coarse "
                              f"{info['pos_c']:.2f} s and fine {info['pos']:.2f} s "
                              + ("agree" if info["agree"] else "do not agree"))
            return
        if state == "jump":
            self.last = f"jump of {info['e_ms']:+.1f} ms (phone seek or audio latency change)"
            print(f"JUMP of {info['e_ms']:+.1f} ms after LOCK: phone seek or audio latency change. "
                  "Calibrating and acquiring again ...")
            return
        if state == "lost":
            self.last = "phone lost (pause, stop or track change)"
            print("LOST the phone signal. Acquiring again ...")
            return
        if state == "track":
            self.trk = info
            if self.monitor:
                e = "   n/a  " if info["e_ms"] is None else f"{info['e_ms']:+8.3f}"
                q = " n/a" if info["q"] is None else f"{info['q']:5.1f}"
                print(f"loop {info['updates']:4d}  {info['stage']:8s} e {e} ms  P {info['p_ppm']:+7.1f}  "
                      f"I {info['i_ppm']:+7.1f}  f {info['f_ppm']:+7.1f} ppm  q {q}  delay {info['delay']:.2f} s")
            return
        self.state = state
        if state == "matching" and info:
            self.window = info["window"]
        if state == "listening":
            self.t_listen = time.time()
        if state == "playing":
            self.attach_layers()
            self.info, self.trk = info, {}
            self.t_lock = time.time()
            self.last = ""
            self.proc = info.get("proc", self.proc)
            if "score" in info:
                print(f"ACQUIRED {info['name']} at {_mmss(info['pos'])} ({info['pos']:.3f} s) | coarse "
                      f"{info['pos_c']:.2f} s, similarity {info['sim']:.2f}, unique {info['uniq_c']:.2f} | fine "
                      f"score {info['score']:.1f}, unique {info['unique']:.2f} | "
                      + ("agree" if info["agree"] else "coarse and fine do not agree"))
            else:
                print(f"PLAY {info['name']}")

    def start_sync(self):
        if not self.streams and not self.open_audio():
            return
        if not self.lib:
            print("No music is loaded. Use /load <path>.")
            return
        if self.worker and self.worker.is_alive():
            if self.mode == "sync":
                print("The program is already listening. Use /resync to acquire again.")
                return
            self.stop_sync()                # stop a /play
        self.mode = "sync"
        if not all(o["cal"] for o in self.outs):
            print("One or more speakers have no calibration. Use /calibrate for an accurate result.")
        self.stop.clear()
        self.resync.clear()
        self.worker = threading.Thread(
            target=sync_loop, daemon=True,
            args=(self.eng, lambda: self.lib, self.cfg, self.stop, self.resync, self.report))
        self.worker.start()

    def stop_sync(self):
        if self.worker and self.worker.is_alive():
            self.stop.set()
            self.worker.join(timeout=5)
        self.worker = None
        if self.streams:
            self.state = "idle"

    # ---- status ----
    def status_text(self):
        text = self._status_main()
        ent = self._current()
        if self.an_busy:
            text += f"\n ♪ analysing {self.an_busy} ({AUDIO_MODEL}, {TEXT_MODEL}) ... "
        elif ent is not None and ent["analysis"]:
            text += "\n " + analysis_line(ent["analysis"]) + " "
        if ent is not None:
            on = [i for i in self.layers.get(ent["name"], []) if i in INSTRUMENTS]
            if on or self.ly_busy:
                text += ("\n + playing with: " + (", ".join(on) or "none") + f" (level {self.layer_level:g})"
                         + (" ... building" if self.ly_busy else "") + " ")
        return text

    def _status_main(self):
        trim = f"trim {self.cfg['trim_ms']:+.1f} ms"
        if self.state in ("listening", "matching") and self.eng is not None:
            total = self.cfg["listen"]
            if self.state == "listening":
                done = min(time.time() - self.t_listen, total)
                parts = [f"1 ACQUIRE: LISTENING {done:.1f}/{total:.1f} s"]
                eta = total - done + self.proc
            else:
                parts, eta = [f"1 ACQUIRE: MATCHING {self.window:.0f} s snippet"], self.proc
            parts.append(f"mic {20 * np.log10(max(self.eng.level, 1e-6)):.0f} dB")
            parts.append(f"play in ~{eta:.1f} s if match")
            text = " " + " | ".join(parts) + " "
            if self.last:
                text += "\n last: " + self.last + " "
            return text
        if self.state == "playing" and self.eng is not None and self.eng.player.position() is not None:
            t = self.trk
            head = (f" PLAYING {self.info.get('name', '')} {_mmss(self.eng.player.position())}"
                    f"/{_mmss(self.info.get('length', 0))}")
            if self.mode != "sync":
                return head + f" | no phone (/play) | {trim} "
            if not self.info.get("tracking"):
                return head + f" | tracking off, acquired {int(time.time() - self.t_lock)} s ago | {trim} "
            if not t:
                return head + f" | 2 PULL-IN: first measurement ... | {trim} "
            phase = {"LOCK": "3 LOCK", "HOLD": "3 HOLD"}.get(t["stage"], "2 " + t["stage"])
            head += f" | {phase} | {trim} "
            if t["e_ms"] is None:
                return head + f"\n no measurement (start or end of the track), coast {t['coast']:.0f} s "
            l2 = (f" error {_meter(t['e_ms'])}  e {t['e_ms']:+.3f} ms  P {t['p_ppm']:+.1f}  I {t['i_ppm']:+.1f}"
                  f"  f {t['f_ppm']:+.1f} ppm  q {t['q']:.0f} ")
            l3 = ""
            if "env" in t:
                l3 = (f"\n match -5 ms {_bars(t['env'])} +5 ms   mic {_bars(t['mic'])}  file {_bars(t['file'])}"
                      "  (8 bands) ")
            return head + "\n" + l2 + l3
        if len(self.outs) == 1:
            o = self.outs[0]
            cal = "cal " + (f"{o['e'] * 1000:+.1f} ms" if o["cal"] else "NONE")
        else:
            cal = f"{len(self.outs)} speakers, cal {sum(o['cal'] for o in self.outs)}/{len(self.outs)}"
        n = len(self.lib)
        return (f" {self.state.upper()} | {trim} | {cal}"
                f" | {n} track{'s' if n != 1 else ''} | /help ")

    # ---- commands ----
    def c_load(self, arg):
        if not arg:
            print("Use: /load <file or folder>")
            return
        path = os.path.expanduser(arg)
        if not os.path.exists(path):
            try:
                path = os.path.expanduser(" ".join(shlex.split(arg)))
            except ValueError:
                pass
        if not os.path.exists(path):
            print(f"Not found: {path}")
            return
        self.stop_sync()
        print("Indexing (decode, fingerprint) ...")
        try:
            self.lib = load_library(path)
        except ValueError as err:
            print(err)
            return
        self.music = path
        self.save()
        self.start_sync()
        for ent in self.lib:
            if self.layers.get(ent["name"]) and ent["audio"] is not None:
                self.build_layers(ent)
        self.analyse_async(self.lib[:3] if len(self.lib) <= 3 else
                           [e for e in self.lib if e["path"] and os.path.exists(e["path"] + AN_SUFFIX)])

    def analyse_async(self, entries, force=False):
        """Genre, instruments and layer suggestions, in the background. Saved beside the music file."""
        def work():
            for ent in entries:
                cached = ent["path"] and not force and analysis_load(ent["path"])
                if not cached:
                    self.an_busy = ent["name"]
                    print(f"Analysing {ent['name']} with {AUDIO_MODEL} and {TEXT_MODEL} (1 to 2 minutes, first time only) ...")
                try:
                    ent["analysis"] = analyse(ent, force)
                    print(("Analysis from file: " if cached else "Analysis: ") + analysis_line(ent["analysis"]))
                    for note in ent["analysis"]["notes"]:
                        print("  note: " + note)
                except Exception as err:
                    print(f"Analysis of {ent['name']} failed: {err}")
                self.an_busy = ""
        threading.Thread(target=work, daemon=True).start()

    # ---- extra instruments ----
    def build_layers(self, ent):
        """Render the selected instruments of one track in the background, then give them to the players."""
        sel = [i for i in self.layers.get(ent["name"], []) if i in INSTRUMENTS]

        def work():
            self.ly_busy = True
            try:
                if not sel:
                    ent["layer"] = None
                else:
                    ensure(ent, audio=True)
                    if ent.get("beats") is None:
                        facts = (ent["analysis"] or {}).get("facts") or music_facts(ent["lo"])
                        ent["facts"] = facts
                        ent["beats"] = beat_grid(ent["lo"], facts["beat_s"])
                    key = (ent["analysis"] or {}).get("facts", ent.get("facts", {})).get("key", "A minor")
                    ent["layer"] = render_layers(len(ent["audio"]), ent["beats"], key, sel, self.levels)
                self.attach_layers()
                print("Instruments: " + (", ".join(sel) if sel else "none"))
            except Exception as err:
                print(f"The instruments were not built: {err}")
            self.ly_busy = False
        threading.Thread(target=work, daemon=True).start()

    def attach_layers(self):
        """Give each player the layer of the track that it plays."""
        for o in self.outs:
            pl = o["player"]
            pl.layer_gain = self.layer_level
            pl.layer = next((e.get("layer") for e in self.lib if e["audio"] is not None and pl.buf is e["audio"]), None)

    def _pick(self, arg):
        names = list(INSTRUMENTS)
        out = []
        for w in arg.replace(",", " ").split():
            w = w.lower()
            if w.isdigit() and 1 <= int(w) <= len(names):
                out.append(names[int(w) - 1])
            else:
                hits = [n for n in names if n.startswith(w)]
                if len(hits) != 1:
                    print(f"Not an instrument: {w}. Use /instruments to see the list.")
                    return None
                out.append(hits[0])
        return out

    def c_instruments(self, arg):
        ent = self._current()
        on = self.layers.get(ent["name"], []) if ent else []
        sug = [a["name"] for a in ((ent or {}).get("analysis") or {}).get("add", [])]
        print(f"Instruments for {ent['name'] if ent else '(no track)'}   (overall level {self.layer_level:g})")
        for k, (name, (desc, lvl)) in enumerate(INSTRUMENTS.items(), 1):
            src = "recorded" if sample_bank(name) else "synth   "
            print(f"  {k:2d} [{'x' if name in on else ' '}] {name:8s} {src} level {self.levels.get(name, lvl):<4g} {desc}"
                  + ("   <- suggested" if name in sug else ""))
        print("Use: /add trumpet sax 5   /add suggested   /remove guitar   /remove all   /level sax 0.5   /layers 0.8")

    def _change(self, arg, add):
        ent = self._current()
        if ent is None:
            print("No music is loaded. Use /load <path>.")
            return
        cur = [i for i in self.layers.get(ent["name"], []) if i in INSTRUMENTS]
        if arg.strip().lower() == "all":
            picks = list(INSTRUMENTS)
        elif arg.strip().lower() == "suggested":
            picks = [a["name"] for a in (ent["analysis"] or {}).get("add", [])]
            if not picks:
                print("No suggestion is available. Use /analyze.")
                return
        else:
            picks = self._pick(arg)
        if not picks:
            if picks is not None:
                print("Use: /add <instrument ...>  or  /remove <instrument ...>. /instruments shows the list.")
            return
        cur = [i for i in INSTRUMENTS if (i in cur or i in picks)] if add else [i for i in cur if i not in picks]
        self.layers[ent["name"]] = cur
        self.save()
        self.build_layers(ent)

    def c_add(self, arg):
        self._change(arg, True)

    def c_remove(self, arg):
        self._change(arg, False)

    def c_level(self, arg):
        parts = arg.split()
        picks = self._pick(parts[0]) if len(parts) == 2 else None
        try:
            v = float(parts[1])
            assert picks and 0 <= v <= 3
        except (IndexError, ValueError, AssertionError):
            print("Use: /level <instrument> <0 to 3>, e.g. /level sax 0.5")
            return
        self.levels[picks[0]] = v
        self.save()
        ent = self._current()
        if ent is not None:
            self.build_layers(ent)

    def c_layers(self, arg):
        try:
            v = float(arg)
            assert 0 <= v <= 3
        except (ValueError, AssertionError):
            print("Use: /layers <0 to 3>. Overall level of the added instruments. 0 = off.")
            return
        self.layer_level = v
        self.save()
        self.attach_layers()
        print(f"Overall instrument level {v:g}")

    def _current(self):
        """The track that plays, or the first loaded track."""
        name = self.info.get("name") if self.state == "playing" else None
        for ent in self.lib:
            if ent["name"] == name:
                return ent
        return self.lib[0] if self.lib else None

    def c_analyze(self, arg):
        ent = self._current()
        if ent is None:
            print("No music is loaded. Use /load <path>.")
        elif self.an_busy:
            print(f"The analysis of {self.an_busy} is in progress.")
        else:
            self.analyse_async([ent], force=True)

    def c_analysis(self, arg):
        ent = self._current()
        d = ent and ent["analysis"]
        if not d:
            print("No analysis is available yet. Use /analyze.")
            return
        f = d["facts"]
        print(f"{d['file']}  ({_mmss(d['duration_s'])}, analysed {d['analysed']} with {d['models']['audio']} and {d['models']['text']})")
        print(f"  measured     {f['tempo_bpm']} BPM (beat {f['beat_s']} s) | key {f['key']} (alternative {f['key_alternative']},"
              f" margin {f['key_margin']}) | energy low/mid/high {f['balance_pct']['low_60_250']}/"
              f"{f['balance_pct']['mid_250_1000']}/{f['balance_pct']['high_1000_4000']} %")
        print(f"  genre        {d['genre']} / {d['subgenre']}   mood: {d['mood']}")
        print(f"  instruments  {', '.join(d['instruments'])}")
        print("  to add")
        for a in d["add"]:
            print(f"    - {a['name']}: {a['role']} ({a['why']})")
        print("  the audio model heard")
        for c in d["listening"]:
            print(f"    {_mmss(c['at_s'])}  {c['genre_mood']} | {c['instruments']}")
        for note in d["notes"]:
            print("  note: " + note)
        if ent["path"]:
            print(f"  file         {ent['path'] + AN_SUFFIX}")

    def c_tracks(self, arg):
        if not self.lib:
            print("No music is loaded. Use /load <path>.")
        for k, ent in enumerate(self.lib, 1):
            print(f"  {k:3d}  {ent['name']}  {_mmss(ent['dur'])}")

    def c_play(self, arg):
        if not self.lib:
            print("No music is loaded. Use /load <path>.")
            return
        if not arg:
            hits = self.lib[:1]
        elif arg.isdigit():
            hits = self.lib[int(arg) - 1: int(arg)] if int(arg) >= 1 else []
        else:
            hits = [t for t in self.lib if arg.lower() in t["name"].lower()]
        if not hits:
            print("No track matches. Use /tracks to see the loaded tracks.")
            return
        if not self.streams and not self.open_audio():
            return
        self.stop_sync()
        self.mode = "play"
        self.stop.clear()
        self.worker = threading.Thread(target=play_loop, daemon=True,
                                       args=(self.eng, hits[0], self.cfg, self.stop, self.report))
        self.worker.start()

    def c_sync(self, arg):
        self.start_sync()

    def c_resync(self, arg):
        if self.mode == "sync" and self.worker and self.worker.is_alive():
            self.resync.set()
        else:
            self.start_sync()

    def c_stop(self, arg):
        self.stop_sync()

    def _onoff(self, arg, name):
        if arg.lower() not in ("on", "off"):
            print(f"Use: /{name} on  or  /{name} off")
            return None
        return arg.lower() == "on"

    def c_track(self, arg):
        v = self._onoff(arg, "track")
        if v is None:
            return
        self.cfg["track"] = v
        self.save()
        print("Tracking loop " + ("on. The Mac does not play 2.0-2.8 kHz." if v else "off. Open loop after the match."))
        if self.mode == "sync" and self.worker and self.worker.is_alive() and self.state == "playing":
            self.resync.set()

    def c_autocal(self, arg):
        v = self._onoff(arg, "autocal")
        if v is not None:
            self.autocal = v
            self.save()
            print("Calibration chirps at the start: " + ("on." if v else "off. The stored calibration is used. Use /calibrate if the sound has an echo."))

    def c_monitor(self, arg):
        v = self._onoff(arg, "monitor")
        if v is not None:
            self.monitor = v

    def c_gain(self, arg):
        try:
            kp, ki = (float(a) for a in arg.split())
            assert 0 < kp <= 2 and 0 < ki <= 1
        except (ValueError, AssertionError):
            print("Use: /gain <Kp> <Ki>, e.g. /gain 0.2 0.01  (0 < Kp <= 2, 0 < Ki <= 1)")
            return
        self.cfg["kp"], self.cfg["ki"] = kp, ki
        self.save()
        print(f"Kp {kp:g} 1/s, Ki {ki:g} 1/s^2 -> natural frequency {np.sqrt(ki):.3f} rad/s, "
              f"damping {kp / (2 * np.sqrt(ki)):.2f}")

    def c_loop(self, arg):
        c, t = self.cfg, self.trk
        print("Phase 1 ACQUIRE")
        print(f"  coarse     {FP_BANDS} bands 200-3800 Hz, 10 ms frames, PCA-whitened, file <music>{FP_SUFFIX}")
        print(f"  fine       whitened correlation {BAND[0]}-{BAND[1]} Hz, resolution {1000 / FS_LO:.3f} ms")
        print(f"  accept     fine score >= {MIN_SCORE:.0f} and (coarse agrees within {AGREE * 1000:.0f} ms"
              f" or fine unique >= {MIN_UNIQUE})")
        if "score" in self.info:
            i = self.info
            print(f"  last       {i['name']} at {i['pos']:.3f} s | coarse {i['pos_c']:.2f} s (similarity {i['sim']:.2f},"
                  f" unique {i['uniq_c']:.2f}) | fine score {i['score']:.1f}, unique {i['unique']:.2f}"
                  f" | {'agree' if i['agree'] else 'do not agree'} | compute {i.get('proc', 0):.2f} s")
        print("Phases 2 PULL-IN and 3 LOCK" + ("" if c["track"] else "  (off: /track on)"))
        print(f"  detector   GCC-PHAT, pilot band {PILOT[0]}-{PILOT[1]} Hz, window {TRK_WIN:.1f} s,"
              f" update {TRK_UPD:.1f} s, search +/-{TRK_SEARCH * 1000:.0f} ms")
        print(f"  gains      Kp {c['kp']:g} 1/s, Ki {c['ki']:g} 1/s^2 -> natural frequency {np.sqrt(c['ki']):.3f} rad/s,"
              f" damping {c['kp'] / (2 * np.sqrt(c['ki'])):.2f}")
        print(f"  limits     rate +/-{TRK_MAX_PPM:.0f} ppm | step if |e| > {TRK_STEP * 1000:.0f} ms | LOCK if |e| <"
              f" {TRK_LOCK * 1000:.1f} ms for 3 updates | coast if q < {c['min_q']:.0f} | LOST after {TRK_LOST:.0f} s")
        if t:
            e = "n/a" if t["e_ms"] is None else f"{t['e_ms']:+.3f} ms"
            q = "n/a" if t["q"] is None else f"{t['q']:.1f}"
            print(f"  stage      {t['stage']}   updates {t['updates']}   steps {t['steps']}   coast {t['coast']:.1f} s")
            print(f"  error e    {e}   (phone time - Mac target time)")
            print(f"  P term     {t['p_ppm']:+.2f} ppm    I term {t['i_ppm']:+.2f} ppm    command f {t['f_ppm']:+.2f} ppm (Mac speed)")
            print(f"  quality q  {q}    measurement delay {t['delay']:.2f} s")
        if self.eng is not None:
            print(f"  audio      stream warnings (overflow or underflow): {self.eng.xruns}")
        for k, o in enumerate(self.outs, 1):
            if o["player"].buf is not None:
                d = o["player"].stats()
                print(f"  speaker {k}  sample clock follower: error {d['err_ms']:+.3f} ms, rate {d['ppm']:+.1f} ppm,"
                      f" restarts {d['restarts']}, calibration {o['e'] * 1000:+.2f} ms")

    def c_calibrate(self, arg):
        print("Calibration: set the speaker volume to a normal level.")
        auto, self.autocal = self.autocal, False
        ok = self.open_audio()          # also stops the playback
        self.autocal = auto
        if not ok:
            return
        self.run_calibration(runs=3)
        if self.lib:
            self.start_sync()

    def _trim(self, arg, relative):
        parts = arg.split()
        try:
            val = float(parts[0])
            k = int(parts[1]) if len(parts) > 1 else None
            assert k is None or 1 <= k <= len(self.outs)
        except (ValueError, IndexError, AssertionError):
            print("Use: /trim <ms> [speaker number], e.g. /trim 5 or /trim -3 2")
            return
        if k is None:
            new = self.cfg["trim_ms"] + val if relative else val
            delta, self.cfg["trim_ms"] = new - self.cfg["trim_ms"], new
            targets = self.outs
            print(f"Trim {new:+.1f} ms, all speakers")
        else:
            o = self.outs[k - 1]
            new = o["trim"] + val if relative else val
            delta, o["trim"] = new - o["trim"], new
            self.spk_trim[o["name"]] = new
            targets = [o]
            print(f"Trim {new:+.1f} ms, speaker {k} ({o['name']})")
        for o in targets:
            if o["player"].buf is not None:
                o["player"].shift(delta / 1000)     # applies immediately
        self.save()

    def c_trim(self, arg):
        self._trim(arg, False)

    def c_nudge(self, arg):
        self._trim(arg, True)

    def c_listen(self, arg):
        try:
            v = float(arg)
            assert 1.0 <= v <= MAX_LISTEN
            self.cfg["listen"] = v
            self.save()
            print(f"Snippet length {v:.1f} s")
        except (ValueError, AssertionError):
            print(f"Use: /listen <seconds>, range 1 to {MAX_LISTEN:.0f}")

    def c_devices(self, arg):
        try:
            import sounddevice as sd
            print(sd.query_devices())
            print(f"Input: {self.in_dev if self.in_dev is not None else 'default'}   Output: "
                  + ", ".join("default" if d is None else str(d) for d in self.out_devs or [None]))
        except Exception as err:
            print(f"Audio is not available: {err}")

    def _reopen(self):
        was = bool(self.worker and self.worker.is_alive())
        if self.open_audio():
            self.save()
            self.c_status("")
            if was:
                self.start_sync()

    def c_input(self, arg):
        try:
            self.in_dev = int(arg)
        except ValueError:
            print("Use: /input <n> with the device number from /devices.")
            return
        self._reopen()

    def c_output(self, arg):
        try:
            devs = [int(x) for x in arg.replace(",", " ").split()]
            assert devs and len(set(devs)) == len(devs)
        except (ValueError, AssertionError):
            print("Use: /output <n> [<n> ...] with different device numbers from /devices.")
            return
        self.out_devs = devs
        self._reopen()

    def c_status(self, arg):
        print(f"State        {self.state}")
        print(f"Music        {self.music or '-'}  ({len(self.lib)} tracks)")
        print(f"Microphone   {self.in_name or '-'}")
        for k, o in enumerate(self.outs, 1):
            cal = f"{o['e'] * 1000:+.2f} ms" if o["cal"] else "none"
            print(f"Speaker {k}    {o['name']}  | calibration {cal} | trim {o['trim']:+.1f} ms")
        print(f"Trim (all)   {self.cfg['trim_ms']:+.1f} ms")
        print(f"Snippet      {self.cfg['listen']:.1f} s")
        print(f"Tracking     {'on' if self.cfg['track'] else 'off'}  Kp {self.cfg['kp']:g}  Ki {self.cfg['ki']:g}"
              "   (/loop shows the details)")
        print(f"Settings     {SETTINGS_FILE}")

    def c_selftest(self, arg):
        try:
            selftest()
        except AssertionError:
            print("SELF-TEST FAIL")

    def c_help(self, arg):
        print(HELP)

    def handle(self, line):
        """Run one input line. Return False to quit."""
        line = line.strip()
        if not line:
            return True
        if line[0] not in "/\\":
            print("Commands start with /. Type /help.")
            return True
        name, _, arg = line[1:].partition(" ")
        name = name.lower()
        if name in ("quit", "exit", "q"):
            return False
        fn = getattr(self, "c_" + name, None)
        if fn is None:                      # accept a unique prefix, e.g. /cal
            hits = [c[1:] for c in COMMANDS if c[1:].startswith(name)] if name else []
            if len(hits) == 1:
                if hits[0] == "quit":
                    return False
                fn = getattr(self, "c_" + hits[0])
        if fn is None:
            print(f"Unknown command /{name}. Type /help.")
            return True
        try:
            fn(arg.strip())
        except Exception as err:            # keep the session alive
            print(f"Error: {err}")
        return True

    def run(self, music=None):
        print("misync - type /help for the commands, /quit to stop.")
        self.open_audio()
        music = music or self.music
        if music and os.path.exists(os.path.expanduser(music)):
            self.c_load(music)
        elif music:
            print(f"Saved music was not found: {music}")
        session = None
        if sys.stdin.isatty():
            try:
                session = _make_session()
            except ImportError:
                print("(Install prompt_toolkit for the status display: pip install prompt_toolkit)")
        try:
            if session is not None:
                from prompt_toolkit.patch_stdout import patch_stdout
                with patch_stdout():
                    while True:
                        line = session.prompt("misync> ", bottom_toolbar=self.status_text,
                                              refresh_interval=0.5)
                        if not self.handle(line):
                            break
            else:
                while True:
                    line = input(f"[{self.status_text().strip()}]\nmisync> ")
                    if not self.handle(line):
                        break
        except (EOFError, KeyboardInterrupt):
            pass
        self.close()


def _make_session():
    from prompt_toolkit import PromptSession
    from prompt_toolkit.completion import Completer, Completion, PathCompleter
    from prompt_toolkit.document import Document

    paths = PathCompleter(expanduser=True)

    class SlashCompleter(Completer):
        def get_completions(self, doc, event):
            text = doc.text_before_cursor
            if not text or text[0] not in "/\\":
                return
            if " " not in text:
                for c in COMMANDS:
                    if c[1:].startswith(text[1:].lower()):
                        yield Completion(text[0] + c[1:], start_position=-len(text))
            elif text[1:].split(" ", 1)[0].lower() == "load":
                yield from paths.get_completions(Document(text.split(" ", 1)[1]), event)

    return PromptSession(completer=SlashCompleter(), complete_while_typing=True)


# ---------------------------------------------------------------- self-test --
def _fake_music(seconds, fs, rng):
    """Noise in 6 bands, each band with its own rhythm."""
    n = int(seconds * fs)
    x = np.zeros(n)
    edges = np.geomspace(120, 5000, 7)
    for a, b in zip(edges[:-1], edges[1:]):
        y = signal.sosfilt(signal.butter(2, [a, b], btype="band", fs=fs, output="sos"), rng.standard_normal(n))
        env = np.repeat(rng.uniform(0.05, 1.0, n // (fs // 8) + 1), fs // 8)[:n]
        x += y / np.std(y) * env
    return (0.2 * x / np.abs(x).max()).astype(np.float32)


def _sim(eng, total, phone, lo_lat=480, eo=0, ei=0, speed=8):
    """Simulated sound card and room. Return (thread, Mac sound at the microphone)."""
    fs, blk = eng.fs, BLOCK
    mac = np.zeros(total + 4 * fs, np.float32)

    def driver():
        out = np.zeros((blk, 2), np.float32)
        for k in range(1, total // blk):
            n0 = k * blk
            ind = (phone[n0 - blk: n0] + 0.5 * mac[n0 - blk: n0])[:, None]
            eng.callback(ind, out, blk, (n0 - blk - ei) / fs, (n0 + lo_lat) / fs)
            mac[n0 + lo_lat + eo: n0 + lo_lat + eo + blk] = out[:, 0]
            time.sleep(blk / fs / speed)

    th = threading.Thread(target=driver, daemon=True)
    th.start()
    return th, mac


def _lag_ms(a, b, fs):
    c = signal.correlate(a, b, mode="full", method="fft")
    return (int(np.argmax(c)) - (len(b) - 1)) / fs * 1000


def selftest():
    rng = np.random.default_rng(1)
    fs = FS

    # Test 1: phase 1 through a bad acoustic path.
    track = _fake_music(60, 44100, rng)
    ent = make_entry(None, track[:, None], 44100, keep_audio=False)
    true_pos = 23.4567
    seg = track[int(true_pos * 44100):][: int(4.2 * 44100)]
    seg = signal.resample(seg, int(len(seg) * (1 + 50e-6)))            # 50 ppm clock error
    seg = signal.resample_poly(seg, 160, 147)                          # to 48 kHz
    ir = 0.5 * rng.standard_normal(int(0.3 * FS)) * np.exp(-np.arange(int(0.3 * FS)) / (0.05 * FS))
    ir[0] = 8.0                                                        # direct path + reverberation
    mic = signal.fftconvolve(seg, ir)[: int(4 * FS)]
    mic = signal.sosfilt(signal.butter(2, 300, btype="high", fs=FS, output="sos"), mic)
    mic += rng.standard_normal(len(mic)) * np.sqrt(np.mean(mic ** 2)) * 0.5   # SNR 6 dB
    r = acquire(mic.astype(np.float32), FS, [ent])
    err1 = (r["pos"] - true_pos) * 1000
    print(f"Test 1 acquire:   fine error {err1:+.3f} ms, score {r['score']:.1f}, unique {r['unique']:.2f} | "
          f"coarse error {(r['pos_c'] - true_pos) * 1000:+.1f} ms, unique {r['uniq_c']:.2f} | agree {r['agree']}")
    assert r["ok"] and r["agree"] and abs(err1) < 1.0

    # Test 2: calibration + open-loop start with a sound card that reports wrong latencies.
    eo, ei = 1337, 211                    # output error, input error (samples)
    total = 36 * fs
    track = _fake_music(30, fs, rng)
    phone_start = 7 * fs
    phone = np.zeros(total, np.float32)
    phone[phone_start: phone_start + len(track)] = track[: total - phone_start]
    eng = Engine(fs)
    th, mac = _sim(eng, total, phone, eo=eo, ei=ei)
    e, cscore = measure_round_trip(eng)
    print(f"Test 2 calibration: e {e * 1000:+.3f} ms (true {(eo - ei) / fs * 1000:+.3f} ms)  score {cscore:.1f}")
    assert abs(e - (eo - ei) / fs) < 0.0002
    while eng.n_in < phone_start + fs // 2:
        time.sleep(0.01)
    lib = [make_entry(None, np.stack([track, track], axis=1), fs)]
    cfg = {"trim_ms": 0.0, "listen": 4.0, "track": False, "kp": KP, "ki": KI, "min_q": MIN_Q,
           "outs": [dict(player=eng.player, e=e, trim=0.0)]}
    halt = threading.Event()
    threading.Thread(target=sync_loop, daemon=True,
                     args=(eng, lambda: lib, cfg, halt, threading.Event(), lambda *a: None)).start()
    th.join()
    halt.set()
    a, b = 28 * fs, 32 * fs
    lag = _lag_ms(mac[a:b], phone[a:b], fs)
    print(f"Test 2 playback:  Mac minus phone offset {lag:+.3f} ms")
    assert np.abs(mac[a:b]).max() > 0.01 and abs(lag) < 0.5

    # Test 3: phases 2 and 3. The phone clock is 80 ppm fast.
    ppm, total = 80.0, 80 * fs
    track = _fake_music(85, fs, rng)
    phone_start = 2 * fs
    n = total - phone_start
    phone = np.zeros(total, np.float32)
    phone[phone_start:] = np.interp(np.arange(n) * (1 + ppm * 1e-6), np.arange(len(track)), track)
    eng = Engine(fs)
    lib = [make_entry(None, np.stack([track, track], axis=1), fs)]
    cfg = {"trim_ms": 0.0, "listen": 4.0, "track": True, "kp": KP, "ki": KI, "min_q": MIN_Q,
           "outs": [dict(player=eng.player, e=0.0, trim=0.0)]}
    log = []
    halt = threading.Event()
    th, mac = _sim(eng, total, phone)
    threading.Thread(target=sync_loop, daemon=True,
                     args=(eng, lambda: lib, cfg, halt, threading.Event(),
                           lambda s, i: log.append(i) if s == "track" else None)).start()
    th.join()
    halt.set()
    for i in log[::8]:
        print(f"   loop {i['updates']:3d} {i['stage']:8s} e {i['e_ms']:+7.3f} ms  P {i['p_ppm']:+7.1f}  "
              f"I {i['i_ppm']:+7.1f}  f {i['f_ppm']:+7.1f} ppm  q {i['q']:.0f}")
    last = log[-1]
    print(f"Test 3 tracking:  {len(log)} updates, final stage {last['stage']}, e {last['e_ms']:+.3f} ms, "
          f"f {last['f_ppm']:+.1f} ppm (phone clock {ppm:+.0f} ppm)")
    assert last["stage"] == "LOCK" and abs(last["e_ms"]) < 0.15 and abs(last["f_ppm"] - ppm) < 25
    print("SELF-TEST PASS")


# -------------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser(
        prog="misync",
        description="Synchronise Mac playback with a phone by microphone. "
                    "With no option, misync opens an interactive session with slash commands.")
    ap.add_argument("music", nargs="?", help="music file or folder to load at the start")
    ap.add_argument("--calibrate", action="store_true", help="measure the latency error, then exit")
    ap.add_argument("--selftest", action="store_true", help="run the simulation test, then exit")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--gui-bridge", action="store_true", help="serve the graphical app over JSON lines")
    ap.add_argument("--input-device", type=int, default=None)
    ap.add_argument("--output-device", type=int, nargs="+", default=None,
                    help="one or more speaker device numbers")
    ap.add_argument("--trim-ms", type=float, default=None, help="positive = Mac plays later")
    ap.add_argument("--listen", type=float, default=None, help="snippet length, s")
    args = ap.parse_args()
    if args.gui_bridge:
        from misync_bridge import serve
        serve(sys.modules[__name__], args)
    elif args.selftest:
        selftest()
    elif args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
    elif args.calibrate:
        app = App(args)
        app.c_calibrate("")
        app.close()
    else:
        App(args).run(args.music)


if __name__ == "__main__":
    main()
