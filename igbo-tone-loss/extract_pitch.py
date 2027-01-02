"""Measure the pitch (F0) of the 21 published recordings in audio/ and write pitch.json.

Usage: python3 extract_pitch.py > pitch.json        (needs ffmpeg, numpy and praat-parselmouth)
Each clip is decoded to 16 kHz mono and tracked with Praat's autocorrelation method at the study's own settings:
10 ms steps, 75 to 400 Hz. Pitch is given in semitones from the clip's median voiced pitch. This is the voice only:
it does not say which tone any word carries.
"""
import json, pathlib, subprocess, sys, tempfile
import numpy as np
import parselmouth

HERE = pathlib.Path(__file__).resolve().parent
ABC = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
LO, STEP = -30.0, 0.02          # two characters per frame: 4,096 levels of 0.02 semitones from -30 up; '..' is unvoiced


def code(st):
    if st is None:
        return ".."
    k = int(round((min(max(st, LO), LO + STEP * 4095) - LO) / STEP))
    return ABC[k // 64] + ABC[k % 64]


def main():
    out = {"method": "Praat autocorrelation (parselmouth), 16 kHz mono, 10 ms steps, 75-400 Hz",
           "lo": LO, "step": STEP, "dt": 0.01, "clips": {}}
    with tempfile.TemporaryDirectory() as tmp:
        for f in sorted((HERE / "audio").glob("*.m4a")):
            wav = pathlib.Path(tmp) / (f.stem + ".wav")
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(f), "-ac", "1", "-ar", "16000", str(wav)], check=True)
            p = parselmouth.Sound(str(wav)).to_pitch_ac(time_step=0.01, pitch_floor=75, pitch_ceiling=400)
            hz = p.selected_array["frequency"]
            v = hz[hz > 0]
            med = float(np.median(v))
            st = 12 * np.log2(v / med)
            out["clips"][f.stem[:2]] = {
                "t0": round(float(p.xs()[0]), 4),
                "median_hz": round(med, 1),
                "sd_st": round(float(st.std()), 2),
                "range_st": round(float(np.percentile(st, 95) - np.percentile(st, 5)), 1),   # middle 90% of voiced frames
                "voiced": int(len(v)), "frames": int(len(hz)),
                "f0": "".join(code(12 * np.log2(x / med) if x > 0 else None) for x in hz),
            }
    json.dump(out, sys.stdout, separators=(",", ":"))
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
