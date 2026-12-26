"""Pull the training log and saved stories for this page out of a chizkidd/gpt2-tinystories checkout.

Usage: python3 extract_data.py /path/to/gpt2-tinystories > data.json
The log has a row every 10 steps. Training loss keeps every fifth row, unaveraged; validation loss keeps every check.
"""
import csv, json, os, sys


def main(d):
    rows = list(csv.DictReader(open(os.path.join(d, "results/metrics.csv"), encoding="utf-8")))
    story = lambda n: open(os.path.join(d, f"results/sample_{n}.txt"), encoding="utf-8").read().strip()
    out = {
        "source": "chizkidd/gpt2-tinystories results/, GPT-2 124M on TinyStories, one Modal L4, one run",
        "train": [[int(r["step"]), round(float(r["train_loss"]), 4), float(f"{float(r['lr']):.4g}")] for r in rows[::5] + rows[-1:]],
        "val": [[int(r["step"]), round(float(r["val_loss"]), 4)] for r in rows if r["val_loss"]],
        "tokens": int(rows[-1]["tokens"]),
        "tok_s": sorted(float(r["tok_s"]) for r in rows)[len(rows) // 2],
        "stories": {n: story(n) for n in (1000, 6000, 20000)},
    }
    json.dump(out, sys.stdout, separators=(",", ":"), ensure_ascii=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main(sys.argv[1])
