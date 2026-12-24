"""Second, independent ASR pass over chosen windows of a recording, plus a pitch summary.

Usage: python second_pass.py AUDIO16K.wav PITCH.tsv WINDOWS.txt OUT.md [MODEL]
Needs mlx_whisper (Apple silicon) and ffmpeg on PATH; not part of requirements.txt.
WINDOWS.txt: one window per line, "ID START_S END_S".
For each window: the second model's transcript (different model from the first pass),
and the share of voiced frames per pitch band from PITCH.tsv segments inside the window.
"""
import os
import subprocess
import sys
import tempfile

import mlx_whisper


def pitch_summary(tsv, s, e, split=130):
    lo = hi = 0.0
    rows = []
    for line in open(tsv, encoding="utf-8"):
        a, b, f0, vf, t = line.rstrip("\n").split("\t", 4)
        a, b, f0, vf = int(a), int(b), float(f0), float(vf)
        if a >= s and a < e and f0 > 0:
            w = (b - a) * vf
            if f0 >= split:
                hi += w
            else:
                lo += w
            rows.append(f"    {a // 60:02d}:{a % 60:02d} {f0:.0f} Hz  {t[:80]}")
    tot = lo + hi or 1
    return f"high voice {hi / tot:.0%}, low voice {lo / tot:.0%}", rows


def main(audio, tsv, windows, out, model="mlx-community/whisper-medium.en-mlx"):
    res = []
    with tempfile.TemporaryDirectory() as td:
        for line in open(windows, encoding="utf-8"):
            if not line.strip() or line.startswith("#"):
                continue
            qid, s, e = line.split()[:3]
            s, e = int(s), int(e)
            clip = os.path.join(td, f"{qid}.wav")
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(s), "-t", str(e - s), "-i", audio, clip], check=True)
            text = mlx_whisper.transcribe(clip, path_or_hf_repo=model, language="en")["text"].strip()
            summ, rows = pitch_summary(tsv, s, e)
            res.append(f"## {qid} [{s // 60:02d}:{s % 60:02d} to {e // 60:02d}:{e % 60:02d}]\n\npitch: {summ}\n\n" + "\n".join(rows) + f"\n\nsecond pass ({model}):\n\n{text}\n")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(res))


if __name__ == "__main__":
    main(*sys.argv[1:])
