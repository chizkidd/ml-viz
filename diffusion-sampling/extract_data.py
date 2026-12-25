"""Pull the measured numbers out of chizkidd/ddpm-ddim's results/*.csv.

Usage: python3 extract_data.py /path/to/ddpm-ddim > data.json
One training run (CIFAR-10, 200 epochs, one L4), 10,000 generated samples per sampler.
"""
import csv, json, os, sys


def main(d):
    rows = lambda n: list(csv.DictReader(open(os.path.join(d, "results", n), encoding="utf-8")))
    ev = [{"sampler": r["sampler"], "nfe": int(r["sampler"].split("-")[1]), "fid": round(float(r["fid"]), 2), "is": round(float(r["is"]), 2),
           "seconds": int(r["seconds"])} for r in rows("eval_results.csv")]
    loss = [{"epoch": int(r["epoch"]), "t_from": int(r["t_from"]), "t_to": int(r["t_to"]), "loss": float(r["loss"])}
            for r in rows("flat_loss.csv") if r["weights"] == "ema"]
    train = [[int(r["epoch"]), round(float(r["loss"]), 5)] for r in rows("metrics.csv") if r["loss"]]
    json.dump({"source": "chizkidd/ddpm-ddim results/*.csv", "eval": ev, "loss_by_t": loss, "train": train}, sys.stdout, separators=(",", ":"))
    sys.stdout.write("\n")


if __name__ == "__main__":
    main(sys.argv[1])
