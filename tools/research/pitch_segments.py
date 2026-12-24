"""Label each Whisper segment of a two-speaker recording by median voice pitch.

Usage: python pitch_segments.py AUDIO16K.wav ASR.txt OUT.tsv
ASR.txt lines look like "[mm:ss] text" (or [h:mm:ss]); a segment ends where the next begins.
Writes: start_s, end_s, median_f0_hz, voiced_fraction, text. A split between a low and a high
voice tells two speakers apart; calibrate it on windows where the speaker is known before trusting
it. For the 2026-12-11 poteto stream: Lauren Tan about 135 to 176 Hz, Matt Palmer about 105 to
120 Hz, split at 130 Hz (second_pass.py uses that split by default). Audio: 16 kHz mono wav.
"""
import re
import sys
import wave

import numpy as np


def load(path):
    with wave.open(path) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1
        a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    return a


def f0_frames(x, sr=16000, frame=800, hop=320, fmin=70, fmax=450, thresh=0.15):
    """YIN: cumulative mean normalized difference, first dip under thresh."""
    out = []
    lo, hi = sr // fmax, sr // fmin
    w = frame - hi
    for i in range(0, len(x) - frame, hop):
        f = x[i:i + frame]
        if float((f * f).sum()) < 1e-3:
            continue
        d = np.array([np.sum((f[:w] - f[t:t + w]) ** 2) for t in range(hi + 1)])
        cm = np.cumsum(d[1:])
        dn = np.ones_like(d)
        dn[1:] = d[1:] * np.arange(1, hi + 1) / (cm + 1e-12)
        cand = np.where(dn[lo:hi] < thresh)[0]
        if len(cand) == 0:
            continue
        t = lo + int(cand[0])
        while t + 1 < hi and dn[t + 1] < dn[t]:
            t += 1
        out.append(sr / t)
    return out


def parse(asr):
    segs = []
    for line in open(asr, encoding="utf-8"):
        m = re.match(r"\[(?:(\d+):)?(\d+):(\d+)\]\s*(.*)", line.strip())
        if m:
            h, mm, ss, t = m.groups()
            segs.append(((int(h or 0) * 3600 + int(mm) * 60 + int(ss)), t))
    return segs


def main(audio, asr, out):
    x = load(audio)
    segs = parse(asr)
    with open(out, "w", encoding="utf-8") as fh:
        for i, (s, t) in enumerate(segs):
            e = segs[i + 1][0] if i + 1 < len(segs) else s + 5
            e = max(e, s + 1)
            f0 = f0_frames(x[s * 16000:e * 16000])
            nfr = max(1, (e - s) * 50)
            med = float(np.median(f0)) if f0 else 0.0
            fh.write(f"{s}\t{e}\t{med:.0f}\t{len(f0) / nfr:.2f}\t{t}\n")


if __name__ == "__main__":
    main(*sys.argv[1:4])
