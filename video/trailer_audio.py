"""Original synthesized soundtrack for the trailer. Tonal only (no noise): a slow pad on three chords,
deep booms on the cards, a soft rising tone into the title, a heartbeat under the slow-motion goal."""
import json, sys, wave
import numpy as np
marks = json.load(open(sys.argv[1])); out = sys.argv[2]
SR = 44100
dur = marks[-1]["end"]
n = int(dur * SR); t = np.arange(n) / SR
L = np.zeros(n); Rr = np.zeros(n)
cards = [m for m in marks if m["kind"] == "card"]
title, endc = cards[2]["start"], marks[-1]["start"]


def note(f, tt, ph=0.0):
    """Soft tone: fundamental plus a few weak harmonics, slightly detuned pair for width."""
    s = np.zeros_like(tt)
    for h, g in [(1, 1.0), (2, 0.35), (3, 0.14), (4, 0.06)]:
        s += g * (np.sin(2 * np.pi * f * h * tt + ph) + np.sin(2 * np.pi * f * h * 1.003 * tt + ph + 1.0))
    return s * 0.5


def seg_env(tt, a, b, fade=1.2):
    return np.clip((tt - a) / fade, 0, 1) * np.clip((b - tt) / fade, 0, 1)

# three chords: A minor (opening), F major (title), A minor again an octave fuller (ending)
A1, C2, E2, F1, A2, C3, E3, F2 = 55.0, 65.41, 82.41, 43.65, 110.0, 130.81, 164.81, 87.31
chords = [(0.0, title + 0.6, [(A1, 1.0), (E2, 0.6), (A2, 0.45), (C3, 0.3)]),
          (title - 0.6, endc + 0.6, [(F1, 1.0), (C2, 0.6), (F2, 0.5), (A2, 0.4), (C3, 0.3)]),
          (endc - 0.6, dur + 2.0, [(A1, 1.0), (E2, 0.6), (A2, 0.5), (C3, 0.35), (E3, 0.25)])]
pad = np.zeros(n)
for a0, b0, ns in chords:
    e = seg_env(t, a0, b0)
    for k, (f, g) in enumerate(ns):
        pad += g * note(f, t, ph=k * 0.7) * e
swell = np.interp(t, [0, 2.0, title - 0.2, title + 0.4, endc, dur - 1.5, dur], [0, 0.45, 1.0, 0.7, 0.8, 0.6, 0.0])
trem = 0.12 * np.sin(2 * np.pi * 0.17 * t)
L += 0.11 * pad * swell * (1 + trem); Rr += 0.11 * pad * swell * (1 - trem)
# quiet high line that holds one note per chord
for a0, b0, f in [(1.0, title, 659.26), (title, endc, 698.46), (endc, dur + 2, 659.26)]:
    hi = np.sin(2 * np.pi * f * t) * seg_env(t, a0, b0, 2.0) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.3 * t))
    L += 0.018 * hi * swell; Rr += 0.018 * hi * swell


def add(x, at):
    i = int(max(at, 0) * SR); j = min(i + len(x), n)
    if i < n:
        L[i:j] += x[:j - i]; Rr[i:j] += x[:j - i]


def boom(g=1.0, d=2.6):
    tt = np.arange(int(d * SR)) / SR
    f = 36 + 55 * np.exp(-tt * 10)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt * 1.8)
    x[: int(0.004 * SR)] *= np.linspace(0, 1, int(0.004 * SR))
    return g * x


def rise(d=2.6, g=0.10):
    tt = np.arange(int(d * SR)) / SR
    f = 110 * 2 ** (tt / d)                         # one octave, A2 to A3
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) + 0.4 * np.sin(2 * np.pi * np.cumsum(f * 1.5) / SR)
    return g * x * (tt / d) ** 2 * np.clip((d - tt) / 0.05, 0, 1)

for m in cards:
    add(boom(0.55), m["start"])
add(rise(), title - 2.6)
add(boom(0.9, 3.2), title)
add(boom(0.8, 3.6), endc)
g = marks[4]                                        # heartbeat under the slow-motion goal
for bt in np.arange(g["start"] + 0.3, g["end"] - 0.4, 0.95):
    add(boom(0.32, 0.45), bt); add(boom(0.22, 0.4), bt + 0.24)
x = np.stack([L, Rr], 1)
x = np.tanh(x * 1.2) * 0.85
k = int(0.05 * SR); x[:k] *= np.linspace(0, 1, k)[:, None]
w = wave.open(out, "wb"); w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
w.writeframes((x * 32767).astype(np.int16).tobytes()); w.close()
print("audio", out, "%.1f s" % dur, "peak %.2f" % np.abs(x).max(), "rms %.3f" % np.sqrt((x ** 2).mean()))
