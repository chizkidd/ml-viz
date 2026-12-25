"""Pull the numbers and sample answers for this page out of a chizkidd/qlora checkout.

Usage: python3 extract_data.py /path/to/qlora > data.json
"""
import csv, json, os, re, sys


def main(d):
    rows = list(csv.DictReader(open(os.path.join(d, "results/metrics.csv"), encoding="utf-8")))
    md = open(os.path.join(d, "results/compare.md"), encoding="utf-8").read()
    final = json.loads(re.search(r"Held-out loss / perplexity: (\{.*\})", md).group(1))
    answers = [{"prompt": p.strip(), "base": b.strip(), "tuned": t.strip()} for p, b, t in
               re.findall(r"### Prompt\n(.*?)\n\*\*Base\*\*\n(.*?)\n\*\*QLoRA fine-tuned\*\*\n(.*?)\n---", md + "\n---", re.S)]
    assert len(answers) == md.count("### Prompt"), "compare.md changed shape"
    out = {
        "source": "chizkidd/qlora results/, Llama 3.2 3B on OASST1, one Modal L4, one run",
        "train": [[int(r["step"]), round(float(r["loss"]), 4)] for r in rows],
        "eval": [[int(r["step"]), round(float(r["eval_loss"]), 5)] for r in rows if r["eval_loss"]],
        "hours": round(float(rows[-1]["seconds"]) / 3600, 3),
        "final": final,
        "answers": answers,
    }
    json.dump(out, sys.stdout, separators=(",", ":"), ensure_ascii=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main(sys.argv[1])
