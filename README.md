# Wave-music — AirWave PC

A software take on the ROLI Airwave: a camera watches your hand and your gestures shape the
sound in real time. Instead of Airwave's infrared camera rig it uses any webcam **or your phone**,
and instead of the Airwave Player app it has a built-in synth where each gesture changes the
actual sound, not just the volume.

## Gestures

| Gesture | Move | What it does to the sound |
|---|---|---|
| **RAISE** | lift hand up / down | intensity: level, saturation drive, filter resonance, note velocity |
| **TILT** | twist hand like a knob | filter cutoff (dark ↔ bright) |
| **GLIDE** | move left / right | blend bright *keys* layer ↔ warm *pad* layer, stereo position |
| **SLIDE** | move toward / away from camera | texture: chorus + reverb |
| **FLEX** | point wrist down | vibrato + wah wobble |
| **GRASP** | close your fist | hold notes (sustain) |

## Run

```
pip install -r requirements.txt
python airwave.py
```

Play with the PC keyboard (`A S D F G H J K`, `Z X C V B N M`, octave `[` `]`) or any USB MIDI
keyboard (picked up automatically). Drums `Q W E R T Y` toggle a beat, `1`–`7` set BPM,
`SPACE` sustain, `TAB` recalibrates depth, `ESC` quits.

## Using your phone as the camera

* **Over Wi-Fi (Android):** install *IP Webcam*, tap *Start server*, then
  `python airwave.py --source 192.168.x.x:8080` (the address shown on the phone).
* **DroidCam / Iriun / Camo (Android & iPhone):** install the phone app + PC client; the phone
  then appears as a normal camera in the startup list. DroidCam over Wi-Fi also works as
  `--source http://192.168.x.x:4747/video`.

Put the phone on a stand pointing at where your hand will be, with good light.

## Send to a DAW (like Airwave's MIDI out)

Install loopMIDI, create a port, then `python airwave.py --midi loopMIDI`. Notes go out on
channel 1 and the gestures as CCs: Raise 11, Tilt 74, Glide 1, Slide 91, Flex 21, Grasp 20 (the hold itself is sent as sustain, CC 64).

## Tests

`python test_airwave.py` (or `pytest`) — renders audio offline and checks each gesture really changes it
(filter brightness, loudness, layer/pan, reverb tail, vibrato, sustain), plus gesture maths.

Differences from the real Airwave: one hand is tracked (the hardware tracks both with IR
depth cameras at 90 fps); depth is estimated from hand size instead of measured.
