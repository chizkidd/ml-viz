"""Pull the measured numbers out of chizkidd/ddpm-ddim's and chizkidd/score-sde's results/*.csv.

Usage: python3 extract_data.py /path/to/ddpm-ddim /path/to/score-sde > data.json      (needs pillow)
Also writes sde_progress.png: the first 3 rows of score-sde's sample grid at epochs 25, 50 ... 200, stacked, pixels unchanged.
One training run (CIFAR-10, 200 epochs, one L4), 10,000 generated samples per sampler, in each repo.
"""
import csv, json, os, sys

from PIL import Image


def score_sde(d, rows):
    strip = Image.new("RGB", (274, 8 * 104))
    for k in range(8):
        im = Image.open(os.path.join(d, "results", f"epoch_{25 * (k + 1)}.png")).convert("RGB")
        assert im.size == (274, 274)
        strip.paste(im.crop((0, 0, 274, 104)), (0, 104 * k))
    strip.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sde_progress.png"), optimize=True)
    (e,), m = rows(d, "eval_results.csv"), rows(d, "metrics.csv")
    assert e["sampler"] == "em" and [int(r["epoch"]) for r in m] == list(range(1, 201))
    return {"fid": round(float(e["fid"]), 2), "is": round(float(e["is"]), 2), "steps": int(e["steps"]), "samples": int(e["samples"]),
            "eval_seconds": int(e["seconds"]), "train_hours": round(float(m[-1]["seconds"]) / 3600, 2),
            "train": [[int(r["epoch"]), round(float(r["loss"]), 5)] for r in m]}


def main(d, s):
    read = lambda base, n: list(csv.DictReader(open(os.path.join(base, "results", n), encoding="utf-8")))
    rows = lambda n: read(d, n)
    ev = [{"sampler": r["sampler"], "nfe": int(r["sampler"].split("-")[1]), "fid": round(float(r["fid"]), 2), "is": round(float(r["is"]), 2),
           "seconds": int(r["seconds"])} for r in rows("eval_results.csv")]
    loss = [{"epoch": int(r["epoch"]), "t_from": int(r["t_from"]), "t_to": int(r["t_to"]), "loss": float(r["loss"])}
            for r in rows("flat_loss.csv") if r["weights"] == "ema"]
    train = [[int(r["epoch"]), round(float(r["loss"]), 5)] for r in rows("metrics.csv") if r["loss"]]
    json.dump({"source": "chizkidd/ddpm-ddim and chizkidd/score-sde results/*.csv", "eval": ev, "loss_by_t": loss, "train": train, "sde": score_sde(s, read)}, sys.stdout, separators=(",", ":"))
    sys.stdout.write("\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
