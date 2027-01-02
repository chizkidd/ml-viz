"""Pull the numbers for this page out of chizkidd/mini-vllm's results/stage13-15.json and the masked-autoencoder page's data.

Usage: python3 extract_data.py /path/to/mini-vllm/results > data.json
The image accuracies are read from ../masked-autoencoder/data.json, which its own extract_data.py builds from the
masked-autoencoder repo. Every serving number is measured on one Tesla T4.
"""
import json, os, pathlib, sys

BASE = {13: "V1", 14: "B0", 15: "B0"}  # the same settings in all three sessions: CUDA graph decode, expand, gather


def main(d):
    mae = json.loads((pathlib.Path(__file__).resolve().parent.parent / "masked-autoencoder/data.json").read_text(encoding="utf-8"))
    out = {"source": "chizkidd/mini-vllm results/stage13.json, stage14.json, stage15.json, Tesla T4; masked-autoencoder accuracies",
           "mae": {"finetune": mae["finetune"]["val"][-1][2], "scratch": mae["scratch"]["val"][-1][2], "n": 10000},
           "sessions": [], "repeats": [], "variants": []}
    for s in (13, 14, 15):
        j = json.load(open(os.path.join(d, f"stage{s}.json"), encoding="utf-8"))
        labels = {k: (v["label"] if isinstance(v, dict) else v) for k, v in j["variants"].items()}
        out["sessions"].append({"stage": s, "base": BASE[s], "torch": j["env"]["torch"], "transformers": j["env"]["transformers"],
                                "config": j["run_config"][f"0.5B|{BASE[s]}|"]})
        for x in j["load"]:
            row = {"stage": s, "size": x["size"], "rate": x["rate"], "variant": x["variant"], "tpot_ms": round(x["tpot_p50_ms"], 3),
                   "goodput": round(x["goodput_tok_s"], 2)}
            if x["variant"] == BASE[s]:
                out["repeats"].append({**row, "repeat": x["tag"] == "repeat"})
            if not x["tag"]:
                out["variants"].append({**row, "label": labels[x["variant"]]})
    json.dump(out, sys.stdout, separators=(",", ":"))
    sys.stdout.write("\n")


if __name__ == "__main__":
    main(sys.argv[1])
