"""
The Air gestures, read from MediaPipe's 21 hand landmarks.
Each returns 0..1. `hand[i]` needs .x .y (normalised image coords) and .z.
"""
import math


class Smoother:
    """Exponential moving average with configurable alpha."""
    def __init__(self, alpha=0.10, initial=0.5):
        self.alpha = alpha
        self.value = float(initial)

    def update(self, target):
        self.value += (float(target) - self.value) * self.alpha
        return self.value


class AutoRange:
    """
    Normalise a raw measure to 0..1 against an auto-calibrating range.

    Needed for depth: apparent hand size depends on the user's build, seating
    distance and camera FOV, so no fixed constant works. The range expands
    instantly to admit new extremes, then creeps back toward the middle so a
    one-off outlier doesn't permanently flatten the response.
    """
    def __init__(self, lo, hi, decay=0.0008, min_span=0.03):
        self.lo, self.hi = float(lo), float(hi)
        self.init = (float(lo), float(hi))
        self.decay = decay
        self.min_span = min_span

    def reset(self):
        self.lo, self.hi = self.init

    def update(self, v):
        self.lo = min(self.lo, v)
        self.hi = max(self.hi, v)
        mid = (self.lo + self.hi) * 0.5
        self.lo += (mid - self.lo) * self.decay
        self.hi += (mid - self.hi) * self.decay
        span = max(self.hi - self.lo, self.min_span)
        return max(0.0, min(1.0, (v - self.lo) / span))


def _clip(v):
    return max(0.0, min(1.0, v))


def lm(hand, idx):
    return hand[idx].x, hand[idx].y


def palm_length(hand):
    """Wrist → middle-finger MCP. Barely changes when fingers curl, so it is
    the size reference for depth and for scale-free grasp."""
    return math.dist(lm(hand, 0), lm(hand, 9))


def air_raise(hand):
    """RAISE — hand height, like a conductor. Bottom = 0, top = 1."""
    return _clip(1.0 - hand[0].y)


def air_tilt(hand):
    """
    TILT — twisting the hand like a knob (roll about the forearm).
    The knuckle line (index MCP → pinky MCP) stays roughly horizontal in the
    image however you twist, but its depth difference flips sign, so this is
    measured in x/z. Palm square to camera = 0.5.
    """
    dx = hand[17].x - hand[5].x
    dz = hand[17].z - hand[5].z
    if abs(dx) < 1e-6 and abs(dz) < 1e-6:
        return 0.5
    angle = math.degrees(math.atan2(dz, dx))
    if angle > 90.0:                 # fold the ±180 wrap
        angle -= 180.0
    elif angle < -90.0:
        angle += 180.0
    return (angle + 90.0) / 180.0


def air_glide(hand):
    """GLIDE — horizontal position across the keys. Left = 0, right = 1."""
    return _clip(hand[0].x)


def air_slide(hand, rng):
    """SLIDE — front/back, read as apparent palm size (bigger = closer).
    `rng` is an AutoRange calibrated to the player's reach."""
    return rng.update(palm_length(hand))


def air_flex(hand):
    """FLEX — wrist angle, straight ahead = 0 → pointed down = 1."""
    wx, wy = lm(hand, 0)
    mx, my = lm(hand, 9)
    length = math.hypot(mx - wx, my - wy)
    if length < 1e-6:
        return 0.0
    return _clip((my - wy) / length)    # +y is down in image coords


def air_grasp(hand):
    """GRASP — closing the hand. Open = 0, fist = 1.
    Fingertip distance from the wrist in palm lengths: ~1.9 open, ~1.0 fist."""
    pl = palm_length(hand)
    if pl < 1e-6:
        return 0.0
    r = sum(math.dist(lm(hand, t), lm(hand, 0)) for t in (8, 12, 16, 20)) / 4 / pl
    return _clip((1.85 - r) / 0.8)
