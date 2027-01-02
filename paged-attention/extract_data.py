"""Pull the measured attention numbers for this page out of chizkidd/mini-vllm's results/*.json.

Usage: python3 extract_data.py /path/to/mini-vllm/results > data.json
Every value is measured on a Tesla T4, except mb_* (bytes counted from the shapes).
"""
import json, os, sys


def main(d):
    load = lambda n: json.load(open(os.path.join(d, n), encoding="utf-8"))
    r = lambda v: round(v, 5) if isinstance(v, float) else v
    pick = lambda rows, keys: [{k: r(x[k]) for k in keys} for x in rows]
    s13, s14, s15 = load("stage13.json"), load("stage14.json"), load("stage15.json")

    def top(s):
        rows = [x for x in s["load"] if x["rate"] == 8 and not x.get("tag")]
        return [{"size": x["size"], "variant": x["variant"], "tpot_ms": round(x["tpot_p50_s"] * 1000, 1)} for x in rows]

    out = {
        "source": "chizkidd/mini-vllm results/stage13.json, stage14.json, stage15.json, Tesla T4",
        "pieces": pick(s13["bytes"]["rows"], ("size", "B", "NB", "mb_expand", "mb_fold", "ms_gather", "ms_expand", "ms_attend_expanded",
                                                "ms_attend_folded", "ms_path_expand", "ms_path_fold")),
        "gate": pick(s15["gate"]["rows"], ("size", "B", "NB", "fill", "mb_fold", "mb_paged", "ms_fold", "ms_simple", "ms_grouped", "ms_split", "ms_auto")),
        "tuning": pick(s15["tuning"]["rows"], ("size", "B", "NB", "best_kernel", "num_splits", "num_warps")),
        "profile13": pick(s13["bytes"]["profile"], ("size", "mode", "total_ms", "attention", "matmul", "copy and index", "elementwise")),
        "profile14": pick(s14["gate"]["profile"], ("size", "mode", "total_ms", "attention", "matmul", "copy and index", "elementwise")),
        "top14": top(s14),
        "top15": top(s15),
    }
    json.dump(out, sys.stdout, separators=(",", ":"))
    sys.stdout.write("\n")


if __name__ == "__main__":
    main(sys.argv[1])
