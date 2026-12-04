"""
AirWave PC — a software take on ROLI Airwave.
Any camera (webcam, or your phone) + MediaPipe hand tracking shapes the sound
of a built-in synth in real time with six Air gestures. Play notes on the PC
keyboard or a USB MIDI keyboard.

RUN:
  pip install -r requirements.txt
  python airwave.py                          # pick a camera
  python airwave.py --source 192.168.1.5:8080   # phone over Wi-Fi (IP Webcam app)
  python airwave.py --midi loopMIDI          # also send notes + CCs to a DAW

KEYS:
  Notes  : A S D F G H J K  (C4–C5)    Z X C V B N M  (C3–B3)
  Octave : [  ]        Drums: Q W E R T Y (toggle)     BPM: 1–7
  Sustain: SPACE       Recal: TAB (re-baseline Air Slide depth)   Quit: ESC

GESTURES (what they do to the sound — see synth.py):
  RAISE  hand height        → intensity: level, drive, resonance
  TILT   twist like a knob  → filter cutoff
  GLIDE  move left/right    → blend keys ↔ pad layer, stereo position
  SLIDE  move toward/away   → texture: chorus + reverb
  FLEX   wrist down         → vibrato + wah
  GRASP  close your fist    → hold notes (sustain)
"""
import argparse
import os
import sys
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode
from mediapipe.tasks.python.core.base_options import BaseOptions
import pygame
import pygame.midi

import camera
import gestures as g
from synth import Synth, start_stream

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
             "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")

DIMS = ["raise", "tilt", "glide", "slide", "flex", "grasp"]
# CCs sent when --midi is used, so a DAW synth can be mapped like Airwave's MIDI out.
CC_MAP = {"raise": 11, "tilt": 74, "glide": 1, "slide": 91, "flex": 21, "grasp": 20}


def parse_args():
    ap = argparse.ArgumentParser(description="AirWave PC")
    ap.add_argument("--source", help="camera index or phone stream address")
    ap.add_argument("--midi", help="also send to MIDI output whose name contains this (e.g. loopMIDI)")
    ap.add_argument("--no-midi-in", action="store_true", help="don't listen to MIDI keyboards")
    return ap.parse_args()


def ensure_model():
    if os.path.exists(MODEL_PATH):
        return
    print("[AirWave] Downloading hand landmark model...")
    tmp = MODEL_PATH + ".part"     # a truncated .task would break every later run
    try:
        urllib.request.urlretrieve(MODEL_URL, tmp)
        os.replace(tmp, MODEL_PATH)
    except Exception as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        sys.exit(f"[ERROR] Could not download model: {e}")


def find_midi(want_output, name_part=None):
    for i in range(pygame.midi.get_count()):
        _, name, is_in, is_out, opened = pygame.midi.get_device_info(i)
        name = name.decode(errors="replace")
        if opened or not (is_out if want_output else is_in):
            continue
        if name_part is None or name_part.lower() in name.lower():
            return i, name
    return None, None


# ══════════════════════════════════════════════
#  HUD
# ══════════════════════════════════════════════
C_BG, C_PANEL, C_ACCENT = (10, 10, 18), (20, 22, 35), (0, 200, 255)
C_WHITE, C_DIM = (230, 230, 230), (90, 90, 110)
DIM_COLORS = {"raise": (255, 80, 80), "tilt": (255, 160, 0), "glide": (255, 230, 0),
              "slide": (80, 255, 120), "flex": (80, 160, 255), "grasp": (200, 110, 255)}
DIM_LABELS = {"raise": "RAISE  Intensity", "tilt": "TILT   Filter",
              "glide": "GLIDE  Keys<>Pad", "slide": "SLIDE  Texture",
              "flex": "FLEX   Vibrato", "grasp": "GRASP  Hold"}
CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
               (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15),
               (15, 16), (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17)]
TIP_IDS = {4, 8, 12, 16, 20}
HUD_W, HUD_H = 500, 270


def draw_hud(screen, fonts, vals, detected, status):
    font_title, font_sm = fonts
    screen.fill(C_BG)
    pygame.draw.rect(screen, C_PANEL, (0, 0, HUD_W, 34))
    screen.blit(font_title.render("AIRWAVE PC", True, C_ACCENT), (12, 6))
    screen.blit(font_sm.render(status, True, C_DIM), (160, 10))
    pygame.draw.circle(screen, (0, 255, 100) if detected else (180, 40, 40), (HUD_W - 20, 17), 7)
    bar_x, bar_w = 170, HUD_W - 170 - 40
    for i, key in enumerate(DIMS):
        y = 46 + i * 34
        col = DIM_COLORS[key]
        screen.blit(font_sm.render(DIM_LABELS[key], True, C_WHITE if detected else C_DIM), (10, y + 1))
        pygame.draw.rect(screen, C_PANEL, (bar_x, y, bar_w, 18), border_radius=4)
        fill = int(vals[key] * bar_w)
        if fill > 2:
            pygame.draw.rect(screen, col, (bar_x, y, fill, 18), border_radius=4)
        screen.blit(font_sm.render(f"{int(vals[key] * 127):3d}", True, col), (bar_x + bar_w + 4, y + 1))
    pygame.display.flip()


def draw_skeleton(frame, hand, vals):
    h, w = frame.shape[:2]
    pt = lambda i: (int(hand[i].x * w), int(hand[i].y * h))
    for a, b in CONNECTIONS:
        cv2.line(frame, pt(a), pt(b), (60, 180, 255), 1, cv2.LINE_AA)
    for i in range(21):
        tip = i in TIP_IDS
        cv2.circle(frame, pt(i), 5 if tip else 3, (255, 80, 80) if tip else (255, 255, 255), -1, cv2.LINE_AA)
    wx, wy = pt(0)
    for n, key in enumerate(DIMS):
        r, gg, b = DIM_COLORS[key]
        cv2.putText(frame, f"{key.upper():6s}{int(vals[key] * 127):4d}", (wx + 14, wy - 76 + n * 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (b, gg, r), 1, cv2.LINE_AA)


# ══════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════
def main():
    args = parse_args()
    ensure_model()
    landmarker = HandLandmarker.create_from_options(HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.VIDEO,          # tracks between frames: faster + steadier
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.5,
    ))

    src, cam_label = camera.choose_source(args.source)
    cap, _ = camera.open_camera(src)
    if cap is None:
        sys.exit(f"[ERROR] Could not open camera source: {src}")
    cam = camera.LatestFrame(src, cap)
    print(f"[AirWave] Camera ready: {cam_label}")

    synth = Synth()
    stream = start_stream(synth)
    if stream is None and not args.midi:
        sys.exit("[ERROR] No audio output and no --midi target. Nothing to play through.")

    pygame.init()
    pygame.midi.init()
    midi_out = midi_in = None
    if args.midi:
        dev, name = find_midi(True, args.midi)
        if dev is None:
            sys.exit(f"[ERROR] No MIDI output matching '{args.midi}'.")
        midi_out = pygame.midi.Output(dev)
        print(f"[AirWave] MIDI out: {name}")
    if not args.no_midi_in:
        dev, name = find_midi(False)
        if dev is not None:
            midi_in = pygame.midi.Input(dev)
            print(f"[AirWave] MIDI keyboard: {name}")

    screen = pygame.display.set_mode((HUD_W, HUD_H))
    pygame.display.set_caption(f"AirWave PC  [{cam_label}]")
    fonts = (pygame.font.SysFont("consolas", 22, bold=True), pygame.font.SysFont("consolas", 13))

    notes = {pygame.K_a: 60, pygame.K_s: 62, pygame.K_d: 64, pygame.K_f: 65,
             pygame.K_g: 67, pygame.K_h: 69, pygame.K_j: 71, pygame.K_k: 72,
             pygame.K_z: 48, pygame.K_x: 50, pygame.K_c: 52, pygame.K_v: 53,
             pygame.K_b: 55, pygame.K_n: 57, pygame.K_m: 59}
    drum_notes = {pygame.K_q: 36, pygame.K_w: 38, pygame.K_e: 42,
                  pygame.K_r: 46, pygame.K_t: 39, pygame.K_y: 45}
    bpm_map = {pygame.K_1: 60, pygame.K_2: 80, pygame.K_3: 100, pygame.K_4: 120,
               pygame.K_5: 140, pygame.K_6: 160, pygame.K_7: 180}

    smoothers = {"raise": g.Smoother(0.25, 0.6), "tilt": g.Smoother(0.18, 0.6),
                 "glide": g.Smoother(0.25, 0.3), "slide": g.Smoother(0.15, 0.2),
                 "flex": g.Smoother(0.2, 0.0), "grasp": g.Smoother(0.3, 0.0)}
    vals = {k: s.value for k, s in smoothers.items()}
    slide_range = g.AutoRange(lo=0.12, hi=0.28)
    cc_last = {}

    playing = {}            # key or ("midi", note) → sounding note
    drum_on = {k: False for k in drum_notes}
    octave = 0
    bpm, last_beat = 120, time.monotonic()
    space_sus = grasp_sus = False
    sustain = False
    detected = False
    last_seq = -1
    t0 = time.monotonic()
    clock = pygame.time.Clock()

    def play(note, vel):
        synth.note_on(note, vel)
        if midi_out:
            midi_out.note_on(note, vel, 0)

    def stop(note):
        synth.note_off(note)
        if midi_out:
            midi_out.note_off(note, 0, 0)

    running = True
    while running:
        # ── hand tracking (only on new frames) ──
        seq, frame = cam.read()
        if frame is not None and seq != last_seq:
            last_seq = seq
            frame = cv2.flip(frame, 1)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = landmarker.detect_for_video(img, int((time.monotonic() - t0) * 1000))
            detected = bool(result.hand_landmarks)
            if detected:
                hand = result.hand_landmarks[0]
                raw = {"raise": g.air_raise(hand), "tilt": g.air_tilt(hand),
                       "glide": g.air_glide(hand), "slide": g.air_slide(hand, slide_range),
                       "flex": g.air_flex(hand), "grasp": g.air_grasp(hand)}
                for k in DIMS:
                    vals[k] = smoothers[k].update(raw[k])
                draw_skeleton(frame, hand, vals)
            cv2.imshow("AirWave PC - Hand Control", frame)

        if detected:
            for k in DIMS[:-1]:
                synth.params[k] = vals[k]
            # Hysteresis so a half-closed hand doesn't chatter the hold on/off.
            if vals["grasp"] > 0.7:
                grasp_sus = True
            elif vals["grasp"] < 0.4:
                grasp_sus = False
            if midi_out:
                for k in DIMS:
                    v = int(vals[k] * 127)
                    if cc_last.get(k) != v:       # only send changes
                        cc_last[k] = v
                        midi_out.write_short(0xB0, CC_MAP[k], v)
        else:
            grasp_sus = False      # hand left the frame: never leave notes stuck

        want_sus = space_sus or grasp_sus
        if want_sus != sustain:
            sustain = want_sus
            synth.set_sustain(sustain)
            if midi_out:
                midi_out.write_short(0xB0, 64, 127 if sustain else 0)

        if cv2.waitKey(1) & 0xFF == 27:
            running = False

        # ── MIDI keyboard ──
        if midi_in and midi_in.poll():
            for (status, d1, d2, _), _ts in midi_in.read(64):
                kind = status & 0xF0
                if kind == 0x90 and d2 > 0:
                    play(d1, d2)
                elif kind == 0x80 or (kind == 0x90 and d2 == 0):
                    stop(d1)
                elif kind == 0xB0 and d1 == 64:
                    space_sus = d2 >= 64          # keyboard's own sustain pedal

        # ── PC keyboard ──
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                k = event.key
                if k == pygame.K_ESCAPE:
                    running = False
                elif k == pygame.K_TAB:
                    slide_range.reset()
                    print("[AirWave] Air Slide depth range recalibrated.")
                elif k in bpm_map:
                    bpm = bpm_map[k]
                elif k in drum_notes:
                    drum_on[k] = not drum_on[k]
                elif k == pygame.K_SPACE:
                    space_sus = True
                elif k == pygame.K_LEFTBRACKET:
                    octave = max(-3, octave - 1)
                elif k == pygame.K_RIGHTBRACKET:
                    octave = min(3, octave + 1)
                elif k in notes and k not in playing:
                    note = notes[k] + 12 * octave
                    playing[k] = note
                    play(note, max(40, int(vals["raise"] * 127)))   # RAISE sets velocity
            elif event.type == pygame.KEYUP:
                if event.key == pygame.K_SPACE:
                    space_sus = False
                elif event.key in playing:
                    stop(playing.pop(event.key))

        # ── drum loop ──
        now = time.monotonic()
        if now - last_beat >= 60 / bpm:
            last_beat = now
            for k, on in drum_on.items():
                if on:
                    synth.drum(drum_notes[k])
                    if midi_out:
                        midi_out.note_on(drum_notes[k], 100, 9)
                        midi_out.note_off(drum_notes[k], 0, 9)

        status = f"[{cam_label[:14]}] BPM {bpm}  Oct {octave:+d}  {'HOLD' if sustain else ''}"
        draw_hud(screen, fonts, vals, detected, status)
        clock.tick(60)

    # ── clean exit: nothing left hanging ──
    cam.release()
    cv2.destroyAllWindows()
    if stream:
        stream.stop()
        stream.close()
    if midi_out:
        for ch in (0, 9):
            midi_out.write_short(0xB0 | ch, 64, 0)
            midi_out.write_short(0xB0 | ch, 123, 0)   # all notes off
        midi_out.close()
    if midi_in:
        midi_in.close()
    pygame.midi.quit()
    pygame.quit()


if __name__ == "__main__":
    main()
