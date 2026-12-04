"""
AirWave synth engine — the sound side of the clone.

The real Airwave drives ROLI's Airwave Player synth, where each gesture moves
real sound parameters. Windows' built-in MIDI synth ignores most CCs (filter,
LFO, texture), so this engine renders audio itself and every Air dimension
changes the actual sound:

  RAISE  → intensity: loudness + saturation drive + filter resonance
  TILT   → filter cutoff (twist = knob)
  GLIDE  → layer blend: bright "keys" saw ↔ warm detuned pad, + stereo position
  SLIDE  → texture: chorus + reverb depth
  FLEX   → vibrato depth + filter wobble (wah)
  GRASP  → hold (sustain) while the fist is closed

Pure numpy/scipy and block-based, so it also renders offline (see tests).
"""
from collections import deque
import numpy as np
from scipy.signal import lfilter

SR = 48000
BLOCK = 256           # every delay line below must be longer than this
MAX_VOICES = 16
TWO_PI = 2 * np.pi


def midi_hz(note):
    return 440.0 * 2 ** ((note - 69) / 12)


def lowpass_coeffs(fc, q):
    """RBJ cookbook biquad lowpass."""
    w = TWO_PI * fc / SR
    alpha = np.sin(w) / (2 * q)
    c = np.cos(w)
    b = np.array([(1 - c) / 2, 1 - c, (1 - c) / 2])
    a = np.array([1 + alpha, -2 * c, 1 - alpha])
    return b / a[0], a / a[0]


class Delay:
    """Ring buffer. Reads must reach back further than the block being written,
    which lets combs/allpasses/chorus run vectorised per block."""
    def __init__(self, size):
        self.buf = np.zeros(size)
        self.pos = 0

    def read(self, delay, n):
        t = self.pos + np.arange(n) - delay          # delay: scalar or per-sample array
        i0 = np.floor(t).astype(int)
        frac = t - i0
        size = len(self.buf)
        return self.buf[i0 % size] * (1 - frac) + self.buf[(i0 + 1) % size] * frac

    def write(self, x):
        idx = (self.pos + np.arange(len(x))) % len(self.buf)
        self.buf[idx] = x
        self.pos = (self.pos + len(x)) % len(self.buf)


class Reverb:
    """Schroeder reverb (4 combs + 2 allpasses) per channel, damped on input."""
    COMBS = (1695, 1760, 1623, 1548)
    ALLPASS = (605, 480)

    def __init__(self, spread=0):
        self.combs = [Delay(d + spread + 8) for d in self.COMBS]
        self.cd = [d + spread for d in self.COMBS]
        self.aps = [Delay(d + spread + 8) for d in self.ALLPASS]
        self.ad = [d + spread for d in self.ALLPASS]
        self.damp_b, self.damp_a = lowpass_coeffs(5000, 0.7)
        self.zi = np.zeros(2)

    def process(self, x):
        x, self.zi = lfilter(self.damp_b, self.damp_a, x, zi=self.zi)
        out = np.zeros_like(x)
        for line, d in zip(self.combs, self.cd):
            y = x + 0.84 * line.read(d, len(x))
            line.write(y)
            out += y
        out *= 0.25
        for line, d in zip(self.aps, self.ad):
            vd = line.read(d, len(x))
            v = out + 0.5 * vd
            line.write(v)
            out = vd - 0.5 * v
        return out


class Voice:
    def __init__(self, note, vel):
        self.note = note
        self.freq = midi_hz(note)
        self.vel = vel / 127
        self.gate = True
        self.held = False          # released while sustain is on
        self.env = 0.0
        self.ph = np.random.rand(3)

    def render(self, n, pitch_mul, blend):
        f = self.freq * pitch_mul                                    # per-sample
        ph = self.ph[:, None] + np.cumsum(f[None, :] * np.array([[1.0], [1.004], [0.996]]), axis=1) / SR
        self.ph = ph[:, -1] % 1.0
        saw = 2 * (ph[0] % 1.0) - 1
        pad = 0.5 * (np.sin(TWO_PI * ph[1]) + np.sin(TWO_PI * ph[2]))
        # Pad layer is slow to swell and fade; keys layer is percussive-fast.
        tau = (0.003 + 0.25 * blend) if self.gate else (0.06 + 0.7 * blend)
        target = 1.0 if self.gate else 0.0
        env = target + (self.env - target) * np.exp(-np.arange(1, n + 1) / (tau * SR))
        self.env = env[-1]
        return self.vel * env * ((1 - blend) * 0.45 * saw + blend * 0.7 * pad)

    @property
    def dead(self):
        return not self.gate and self.env < 1e-4


def _drum_kit():
    rng = np.random.default_rng(7)
    t = lambda s: np.arange(int(s * SR)) / SR

    def sweep(f0, f1, dur, decay):
        tt = t(dur)
        f = f1 + (f0 - f1) * np.exp(-tt * 30)
        return np.sin(TWO_PI * np.cumsum(f) / SR) * np.exp(-tt * decay)

    def noise(dur, decay, hp):
        tt = t(dur)
        nz = rng.standard_normal(len(tt))
        b, a = lowpass_coeffs(hp, 0.7)
        nz = nz - lfilter(b, a, nz)                     # crude highpass
        return nz * np.exp(-tt * decay)

    tt = t(0.25)
    clap = noise(0.25, 18, 1200) * (1 + 1.5 * ((tt < 0.01) | ((tt > 0.02) & (tt < 0.03))))
    return {                                            # GM drum note numbers
        36: 0.9 * sweep(160, 45, 0.45, 9),              # kick
        38: 0.5 * noise(0.22, 22, 1500) + 0.4 * sweep(220, 180, 0.22, 25),  # snare
        42: 0.25 * noise(0.06, 70, 7000),               # closed hat
        46: 0.25 * noise(0.35, 9, 7000),                # open hat
        39: 0.35 * clap,                                # clap
        45: 0.7 * sweep(140, 90, 0.35, 10),             # tom
    }


class Synth:
    def __init__(self):
        # Targets written by the UI thread; the audio thread eases toward them.
        self.params = {"raise": 0.6, "tilt": 0.6, "glide": 0.3, "slide": 0.2, "flex": 0.0}
        self._cur = dict(self.params)
        self.sustain = False
        self.voices = []
        self.events = deque()      # thread-safe handoff from UI to audio thread
        self.drums = _drum_kit()
        self.drum_hits = []        # [sample_array, position]
        self.lfo_ph = 0.0
        self.wah_ph = 0.0
        self.fzi = np.zeros(2)
        self.cutoff = 2000.0
        self.gain = 0.5
        self.chorus = [Delay(4096), Delay(4096)]
        self.chorus_ph = 0.0
        self.reverb = [Reverb(0), Reverb(23)]

    # ── called from any thread ──
    def note_on(self, note, vel=100):  self.events.append(("on", note, vel))
    def note_off(self, note):          self.events.append(("off", note, 0))
    def drum(self, note):              self.events.append(("drum", note, 0))
    def set_sustain(self, on):         self.events.append(("sus", int(on), 0))

    def _handle(self, kind, note, vel):
        if kind == "on":
            if len(self.voices) >= MAX_VOICES:
                self.voices.pop(0)                       # steal oldest
            self.voices.append(Voice(note, vel))
        elif kind == "off":
            for v in self.voices:
                if v.note == note and v.gate and not v.held:
                    if self.sustain:
                        v.held = True
                    else:
                        v.gate = False
        elif kind == "drum" and note in self.drums:
            self.drum_hits.append([self.drums[note], 0])
        elif kind == "sus":
            self.sustain = bool(note)
            if not self.sustain:
                for v in self.voices:
                    if v.held:
                        v.gate = v.held = False

    def process(self, frames):
        """Render `frames` stereo samples as float32 (frames, 2)."""
        out = np.empty((frames, 2), np.float32)
        for s in range(0, frames, BLOCK):
            n = min(BLOCK, frames - s)
            out[s:s + n] = self._block(n)
        return out

    def _block(self, n):
        while self.events:
            self._handle(*self.events.popleft())
        for k, target in self.params.items():           # ~30 ms glide, no zipper noise
            self._cur[k] += (target - self._cur[k]) * 0.15
        p = self._cur
        ar = np.arange(n)

        # FLEX → vibrato (5.5 Hz, up to ±0.6 semitone)
        lfo = np.sin(self.lfo_ph + TWO_PI * 5.5 * ar / SR)
        self.lfo_ph = (self.lfo_ph + TWO_PI * 5.5 * n / SR) % TWO_PI
        pitch_mul = 2 ** (p["flex"] * 0.6 * lfo / 12)

        dry = np.zeros(n)
        for v in self.voices:
            dry += v.render(n, pitch_mul, p["glide"])
        self.voices = [v for v in self.voices if not v.dead]

        # TILT → cutoff 120 Hz..15 kHz (exponential), FLEX adds wah wobble,
        # RAISE pushes resonance.
        wah = np.sin(self.wah_ph)
        self.wah_ph = (self.wah_ph + TWO_PI * 3.0 * n / SR) % TWO_PI
        target_fc = 120 * 2 ** (p["tilt"] * 7) * 2 ** (p["flex"] * 1.5 * wah)
        self.cutoff += (min(target_fc, 0.45 * SR) - self.cutoff) * 0.3
        b, a = lowpass_coeffs(self.cutoff, 0.8 + 2.5 * p["raise"])
        dry, self.fzi = lfilter(b, a, dry, zi=self.fzi)

        # RAISE → intensity: drive into saturation + output level (ramped)
        drive = 1 + 3 * p["raise"]
        g1 = 0.15 + 0.85 * p["raise"]
        gain = np.linspace(self.gain, g1, n, endpoint=False)
        self.gain = g1
        dry = np.tanh(dry * drive) * gain

        # GLIDE → stereo position (gentle equal-power pan)
        pan = 0.3 + 0.4 * p["glide"]
        L, R = dry * np.cos(pan * np.pi / 2), dry * np.sin(pan * np.pi / 2)

        # SLIDE → texture: stereo chorus, then reverb
        sl = p["slide"]
        cph = self.chorus_ph + TWO_PI * 0.8 * ar / SR
        self.chorus_ph = (self.chorus_ph + TWO_PI * 0.8 * n / SR) % TWO_PI
        chans = []
        for ch, (x, off) in enumerate(((L, 0.0), (R, np.pi / 2))):
            line = self.chorus[ch]
            d = 0.015 * SR + 0.004 * SR * np.sin(cph + off)   # 11–19 ms > BLOCK
            wet = line.read(d, n)
            line.write(x)
            x = x + 0.7 * sl * wet
            x = (1 - 0.35 * sl) * x + 0.6 * sl * self.reverb[ch].process(x)
            chans.append(x)
        mix = np.stack(chans, axis=1)

        # Drums sit after the filter so they stay punchy.
        alive = []
        for hit in self.drum_hits:
            smp, pos = hit
            chunk = smp[pos:pos + n]
            mix[:len(chunk)] += chunk[:, None]
            hit[1] += n
            if hit[1] < len(smp):
                alive.append(hit)
        self.drum_hits = alive
        return np.clip(mix, -1, 1)


def start_stream(synth):
    """Open the sound card. Returns the stream (keep a reference) or None."""
    import sounddevice as sd

    def cb(outdata, frames, _time, _status):
        outdata[:] = synth.process(frames)

    # WASAPI is ~22 ms on Windows vs ~100 ms for the default MME driver.
    # It rejects rates other than the device's own, hence the fallback.
    devices = [h["default_output_device"] for h in sd.query_hostapis()
               if h["name"] == "Windows WASAPI" and h["default_output_device"] >= 0] + [None]
    for dev in devices:
        try:
            stream = sd.OutputStream(device=dev, samplerate=SR, blocksize=BLOCK, channels=2,
                                     dtype="float32", latency="low", callback=cb)
            stream.start()
            print(f"[AirWave] Audio out: {sd.query_devices(stream.device)['name']} "
                  f"({stream.latency * 1000:.0f} ms)")
            return stream
        except Exception as e:
            print(f"[AirWave] Audio device {dev} failed: {e}")
    return None
