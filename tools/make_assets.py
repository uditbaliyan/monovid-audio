#!/usr/bin/env python3
"""Synthesize CC0 story-genre assets and add them to the mvaudio library.
Edit any sound below and re-run; old versions are replaced.
Usage: python tools/make_assets.py [library_dir]
"""
import sys, tempfile, wave
from pathlib import Path
import numpy as np
from monovid_audio.library import Library
from monovid_audio.demo import generate_demo_assets

SR = 48000
rng = np.random.default_rng(7)

def t(d): return np.arange(int(d * SR)) / SR
def sine(f, d): return np.sin(2 * np.pi * f * t(d))

def noise(d, lo, hi):
    n = int(d * SR)
    s = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    s[(f < lo) | (f > hi)] = 0
    s /= np.sqrt(np.maximum(f, 40))
    x = np.fft.irfft(s, n)
    return x / np.abs(x).max()

def env(x, a=0.01, r=0.3):
    e = np.ones(len(x))
    na, nr = int(a * SR), int(r * SR)
    e[:na] = np.linspace(0, 1, na)
    e[-nr:] *= np.linspace(1, 0, nr)
    return x * e

def place(d, events):
    out = np.zeros(int(d * SR))
    for at, x in events:
        i = int(at * SR)
        x = x[: len(out) - i]
        out[i:i + len(x)] += x
    return out

def ring(freqs, d, decay):
    return env(sum(sine(f, d) / (i + 1) for i, f in enumerate(freqs)) * np.exp(-decay * t(d)), 0.005, 0.05)

def thud(f=55, d=0.4): return env(sine(f, d) * np.exp(-12 * t(d)))
def click(): return env(noise(0.04, 800, 7000), 0.001, 0.035)

def heartbeat():
    return place(24, [(s + o, thud() * g) for s in range(24) for o, g in ((0, 1), (0.28, 0.6))])

def crickets():
    chirp = place(0.3, [(i * 0.06, env(sine(4300, 0.035), 0.005, 0.01)) for i in range(4)])
    return 0.08 * noise(24, 80, 900) + place(24, [(s * 0.8 + 0.1, 0.25 * chirp) for s in range(29)])

def fire():
    pops = [(rng.uniform(0, 23.8), click() * rng.uniform(0.1, 0.6)) for _ in range(220)]
    return 0.3 * noise(24, 60, 600) + place(24, pops)

def wind():
    return noise(24, 80, 900) * (0.55 + 0.4 * np.sin(2 * np.pi * t(24) / 8))

def drone(freqs):
    x = sum(sine(f, 24) for f in freqs) / len(freqs)
    return x * (0.75 + 0.25 * np.sin(2 * np.pi * t(24) / 12)) + 0.1 * noise(24, 40, 400)

def siren():
    f = 750 + 250 * np.sin(2 * np.pi * 0.7 * t(4))
    return env(np.sin(2 * np.pi * np.cumsum(f) / SR), 0.8, 1.5)

def creak():
    x = t(1.6)
    y = np.sin(2 * np.pi * (140 * x + 55 * x**2) + 2 * np.sin(2 * np.pi * 23 * x))
    return env(y * (0.55 + 0.45 * np.sin(2 * np.pi * 9 * x)), 0.05, 0.1)

def riser():
    x = t(3)
    y = np.sin(2 * np.pi * (100 * x + 110 * x**2)) + noise(3, 500, 6000)
    return env(y * (x / 3) ** 2, 0.1, 0.05)

BEDS = {
    "crickets": crickets,
    "fireplace": fire,
    "wind": wind,
    "city_night": lambda: noise(24, 40, 500) + 0.04 * sine(120, 24),
    "clock_room": lambda: 0.1 * noise(24, 80, 1200) + place(24, [(s, 0.35 * click()) for s in range(24)]),
    "ether_pad": lambda: drone([220, 221.5, 329.6, 440.7]),
    "bed_dread_quiet": lambda: drone([55, 58.3, 82.4]),
    "beds_heartbeat": heartbeat,
    "beds_rain_roof": lambda: noise(24, 300, 6000) + place(
        24, [(rng.uniform(0, 23.9), 0.4 * click()) for _ in range(500)]),
}

STINGERS = {
    "chime": lambda: ring([880, 1320, 1760], 2.5, 2),
    "page_turn": lambda: env(noise(0.6, 1500, 9000), 0.15, 0.3),
    "siren": siren,
    "typewriter": lambda: place(1.2, [(i * 0.13, click()) for i in range(8)]),
    "piano_note": lambda: ring([220, 440, 660, 880], 3, 1.5),
    "st_footsteps": lambda: place(2.6, [(i * 0.6, thud(90, 0.3) + 0.3 * env(noise(0.3, 100, 2000))) for i in range(4)]),
    "st_bell": lambda: ring([196, 392.5, 539, 784], 4, 1),
    "st_whisper": lambda: env(noise(2, 1000, 5000) * np.abs(sine(2.5, 2)), 0.5, 0.7),
    "reverse_swell": lambda: env(ring([330, 495, 660], 2.5, 1.8)[::-1], 0.3, 0.05),
    "st_creak": creak,
    "st_sub_drop": lambda: env(np.sin(2 * np.pi * (90 * t(2.5) - 12 * t(2.5) ** 2)), 0.02, 1),
    "st_riser": riser,
    "st_metal_scrape": lambda: env(noise(2, 2000, 5000) * (0.6 + 0.4 * sine(31, 2)) + 0.3 * sine(2350, 2), 0.3, 0.6),
    "st_jump_hit": lambda: env(thud(50, 1.5) + noise(1.5, 40, 4000) * np.exp(-6 * t(1.5)), 0.002, 0.3),
}

def write(path, x, peak):
    x = x / np.abs(x).max() * peak
    pcm = (np.column_stack([x, np.roll(x, 240)]) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(pcm.tobytes())

def main():
    lib = Library(sys.argv[1] if len(sys.argv) > 1 else None)
    generate_demo_assets(lib.root)
    with tempfile.TemporaryDirectory() as td:
        for kind, specs, peak in (("bed", BEDS, 0.5), ("stinger", STINGERS, 0.7)):
            for name, fn in specs.items():
                path = Path(td) / f"{name}.wav"
                write(path, fn(), peak)
                rel = f"{kind}s/{name}.wav"
                lib._write([a for a in lib.assets() if a.file != rel])
                (lib.root / rel).unlink(missing_ok=True)
                lib.add(path, kind, "cc0", "generated:tools/make_assets.py", "synthesized")
                print("added", rel)

if __name__ == "__main__":
    main()
