"""Offline checks: each Air gesture must audibly change the sound.
Run: python -m pytest -q   (or: python test_airwave.py)"""
import time
from types import SimpleNamespace as P

import numpy as np
from scipy.signal import hilbert

import gestures as g
from camera import normalize_url
from synth import SR, Synth


def render(seconds=0.5, note=57, **params):
    s = Synth()
    s.params.update(params)
    s._cur = dict(s.params)                   # skip the easing, measure the setting
    s.note_on(note, 110)
    return s.process(int(SR * seconds)), s


def centroid(x):
    mag = np.abs(np.fft.rfft(x[:, 0] + x[:, 1]))
    f = np.fft.rfftfreq(len(x), 1 / SR)
    return (mag * f).sum() / mag.sum()


def rms(x):
    return float(np.sqrt((x ** 2).mean()))


def test_tilt_opens_filter():
    dark, _ = render(tilt=0.1, glide=0.0)
    bright, _ = render(tilt=0.9, glide=0.0)
    assert centroid(bright) > 2 * centroid(dark)


def test_raise_is_intensity():
    soft, _ = render(**{"raise": 0.05})
    loud, _ = render(**{"raise": 1.0})
    assert rms(loud) > 2.5 * rms(soft)


def test_glide_blends_layers_and_pans():
    keys, _ = render(tilt=1.0, glide=0.0)
    pad, _ = render(tilt=1.0, glide=1.0, seconds=1.0)
    assert centroid(pad) < centroid(keys)                # pad layer is warmer
    assert rms(keys[:, 0]) > rms(keys[:, 1])             # glide left → left-heavy
    assert rms(pad[:, 1]) > rms(pad[:, 0])               # glide right → right-heavy


def test_slide_adds_reverb_tail():
    tails = []
    for slide in (0.0, 1.0):
        _, s = render(slide=slide, glide=0.0)
        s.note_off(57)
        s.process(int(SR * 0.3))                         # let the note release
        tails.append(rms(s.process(int(SR * 0.3))))
    assert tails[1] > 10 * tails[0] + 1e-4


def test_flex_adds_vibrato():
    def pitch_spread(flex):
        out, _ = render(flex=flex, glide=0.0, tilt=0.2, seconds=1.0, note=69)
        x = out[SR // 4:, 0]
        inst = np.diff(np.unwrap(np.angle(hilbert(x)))) * SR / (2 * np.pi)
        inst = np.convolve(inst, np.ones(480) / 480, "valid")[1000:-1000]   # 10 ms smoothing
        return np.std(inst)
    assert pitch_spread(1.0) > 3 * pitch_spread(0.0) + 2   # Hz


def test_sustain_holds_then_releases():
    s = Synth()
    s.set_sustain(True)
    s.note_on(60)
    s.process(4800)
    s.note_off(60)
    s.process(SR)
    assert rms(s.process(4800)) > 0.01                   # still ringing while held
    s.set_sustain(False)
    s.process(SR * 3)
    assert not s.voices


def test_drums_and_safety():
    s = Synth()
    for n in (36, 38, 42, 46, 39, 45):
        s.drum(n)
    out = s.process(SR // 2)
    assert rms(out) > 0.01
    assert np.isfinite(out).all() and np.abs(out).max() <= 1.0


def test_realtime_fast_enough():
    s = Synth()
    s.params.update(slide=1.0, flex=1.0)
    for n in range(48, 64, 2):
        s.note_on(n)
    t = time.perf_counter()
    s.process(SR)                                        # 1 s of audio, 8 voices
    assert time.perf_counter() - t < 0.5


# ── gestures on synthetic hands ──
def hand(tip_scale=2.0, wrist=(0.5, 0.8), down=False):
    """Wrist + MCPs + fingertips. tip_scale = fingertip distance in palm lengths."""
    wx, wy = wrist
    pts = [P(x=wx, y=wy, z=0.0) for _ in range(21)]
    d = 0.1
    direction = (0, 1) if down else (0, -1)
    for i, x_off in zip((5, 9, 13, 17), (-0.03, 0, 0.02, 0.04)):
        pts[i] = P(x=wx + x_off, y=wy + direction[1] * d, z=0.0)
    for i, x_off in zip((8, 12, 16, 20), (-0.04, 0, 0.03, 0.06)):
        pts[i] = P(x=wx + x_off, y=wy + direction[1] * d * tip_scale, z=0.0)
    return pts


def test_grasp():
    assert g.air_grasp(hand(tip_scale=2.0)) < 0.1
    assert g.air_grasp(hand(tip_scale=1.0)) > 0.9


def test_raise_glide_flex():
    assert g.air_raise(hand(wrist=(0.5, 0.2))) > g.air_raise(hand(wrist=(0.5, 0.9)))
    assert g.air_glide(hand(wrist=(0.9, 0.5))) > 0.8
    assert g.air_flex(hand(down=True)) > 0.9
    assert g.air_flex(hand()) == 0.0


def test_tilt_signed():
    h = hand()
    assert abs(g.air_tilt(h) - 0.5) < 1e-6
    h[17] = P(x=h[17].x, y=h[17].y, z=0.05)
    assert g.air_tilt(h) > 0.5
    h[17] = P(x=h[17].x, y=h[17].y, z=-0.05)
    assert g.air_tilt(h) < 0.5


def test_normalize_url():
    assert normalize_url("0") == 0
    assert normalize_url("192.168.1.5:8080") == "http://192.168.1.5:8080/video"
    assert normalize_url("http://10.0.0.2:4747/video") == "http://10.0.0.2:4747/video"
    assert normalize_url("http://10.0.0.2:4747/mjpegfeed") == "http://10.0.0.2:4747/mjpegfeed"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
