"""Pull the numbers the playground shows out of chizkidd/mini-vllm's results/*.json.

Usage: python3 extract_data.py /path/to/mini-vllm/results > data.json
Everything in the output is a measured value (Tesla T4). Nothing is invented here.
"""
import json, sys, os

def load(d, name):
    with open(os.path.join(d, name)) as f:
        return json.load(f)

def pick(rows, keys, nd=4):
    out = []
    for r in rows:
        o = {}
        for k in keys:
            v = r.get(k)
            o[k] = round(v, nd) if isinstance(v, float) else v
        out.append(o)
    return out

def first_pass(rows):
    """Drop the repeated baseline runs, which the engine repo uses only to check for drift."""
    return [r for r in rows if not r.get("tag")]

def ms(rows):
    """Stages 15 to 18 store some times only in seconds; give every row the same millisecond fields."""
    return [{**r, **{f"{k}_ms": r[f"{k}_s"] * 1000 for k in ("tpot_p50", "stall_p99", "stall_max") if f"{k}_s" in r}} for r in rows]

def main(d):
    s12, s3, s4, s5, s12e, s13, s14, s15, s16, s17, s18, vc = (
        load(d, n)
        for n in (
            "stage1_2.json",
            "stage3.json",
            "stage4.json",
            "stage5.json",
            "stage12.json",
            "stage13.json",
            "stage14.json",
            "stage15.json",
            "stage16.json",
            "stage17.json",
            "stage18.json",
            "vllm_compare.json",
        )
    )
    rf = s3["roofline"]
    ext = s12["extended"]
    r12 = s12["roofline"]
    xover_pts = (
        pick([r for r in s12["table"] if r["n_new"] < 128], ("n_new", "naive_tok_s", "cached_tok_s", "speedup_x"))
        + pick(ext["n_new_sweep"], ("n_new", "naive_tok_s", "cached_tok_s", "speedup_x"))
        + pick(ext["probe_n_new_sweep"], ("n_new", "naive_tok_s", "cached_tok_s", "speedup_x"))
    )
    xover_pts.sort(key=lambda r: r["n_new"])
    bs_ref = next((r for r in s5["block_size"] if not r.get("block_size")), None)

    s13_abl = [
        r for r in s13["load"]
        if r["rate"] == 8 and "(repeat)" not in r.get("system", "")
    ]
    s14_abl = [
        r for r in s14["load"]
        if r["rate"] == 8 and "(repeat)" not in r.get("system", "")
    ]

    data = {
        "source": "chizkidd/mini-vllm results/*.json, Tesla T4",
        "roofline": {k: rf[k] for k in ("context_len", "spec_bw_gbps", "measured_bw_gbps", "weight_bytes",
                                       "kv_bytes_per_token", "compute_peak_tflops")},
        "kv_crossover": {
            "points": xover_pts,
            "crossover_probe": round(ext["crossover_targeted_probe"], 1),
            "crossover_fit": round(ext["crossover_curve_fit"], 1),
            "eager_tok_s": round(r12["achieved_tok_s"], 1),
            "compiled_tok_s": round(ext["compiled_decode_tok_s"], 1),
            "compiled_vs_eager_x": round(r12["compiled_vs_eager_x"], 2),
            "eager_pct_ceiling": round(r12["eager_pct_measured_ceiling"], 1),
            "compiled_pct_ceiling": round(r12["compiled_pct_measured_ceiling"], 1),
        },
        "batch_scaling": pick(s3["batch_scaling"], ("B", "ttft_ms", "itl_p50_ms", "agg_tok_s", "per_req_tok_s", "kv_mib")),
        "ceiling": pick(rf["points"], ("B", "ceiling_agg_tok_s", "pct_of_ceiling")),
        "closed": pick(s4["closed"], ("B", "policy", "goodput_tok_s", "lat_mean_s", "lat_p99_s", "ttft_mean_s")),
        "load": pick(s4["load"], ("rate", "policy", "goodput_tok_s", "lat_p50_s", "lat_p99_s", "ttft_p50_s", "utilization")),
        "prefill_budget": pick(s4["prefill_budget"], ("max_prefills", "goodput_tok_s", "ttft_p50_s", "ttft_p99_s", "gap_p99_ms", "gap_max_ms")),
        "mem": pick(s5["memory"], ("budget_slots", "policy", "pool_mib", "goodput_tok_s", "lat_p50_s", "mean_running", "kv_fill")),
        "kv_breakdown": pick(s5["kv_breakdown"], ("budget_slots", "policy", "stored", "reserved_empty", "rounding", "not_handed_out")),
        "block_size": pick(
            [r for r in s5["block_size"] if r.get("block_size")],
            ("block_size", "rounding_pct", "kv_fill", "goodput_tok_s", "step_vs_contiguous_x"),
        ),
        "block_size_ref": pick([bs_ref], ("goodput_tok_s", "itl_p50_ms", "kv_fill"))[0] if bs_ref else None,
        "vllm_load": pick(vc["load"], ("system", "size", "rate", "tpot_p50_ms", "ttft_p50_s", "goodput_tok_s", "req_s", "slo_attainment")),
        "s12_modes": pick(s12e["modes"], ("size", "rate", "mode", "tpot_p50_ms", "tpot_p99_ms", "goodput_tok_s", "tpot_vs_eager")),
        "s13_http": pick(s13["http"]["rows"], ("size", "rate", "tpot_p50_ms", "ttft_p50_s", "goodput_tok_s", "slo_attainment")),
        "s13_ablation": pick(s13_abl, ("size", "variant", "system", "tpot_p50_ms", "goodput_tok_s", "slo_attainment")),
        "s14_http": pick(s14["http"]["rows"], ("size", "rate", "tpot_p50_ms", "ttft_p50_s", "goodput_tok_s", "slo_attainment")),
        "s14_ablation": pick(s14_abl, ("size", "variant", "system", "tpot_p50_ms", "goodput_tok_s", "slo_attainment")),
        "s15_http": pick(ms(s15["http"]["rows"]), ("size", "rate", "tpot_p50_ms", "ttft_p50_s", "goodput_tok_s", "slo_attainment")),
        "s15_ablation": pick(ms([r for r in first_pass(s15["load"]) if r["rate"] == 8]),
                             ("size", "variant", "system", "tpot_p50_ms", "goodput_tok_s", "slo_attainment")),
        "chunk": pick(ms(first_pass(s16["long_load"])), ("size", "rate", "chunk_size", "stall_p99_ms", "stall_max_ms", "tpot_p50_ms", "ttft_p50_s",
                                                        "goodput_tok_s", "slo_attainment")),
        "prefix": pick(ms(first_pass(s17["shared_load"])), ("size", "rate", "variant", "ttft_p50_s", "tpot_p50_ms", "stall_max_ms", "goodput_tok_s",
                                                           "slo_attainment", "prefix_hit_rate")),
        "prefix_pool": pick(s17["kv_budget"], ("num_blocks", "variant", "goodput_tok_s", "slo_attainment", "ttft_p50_s", "evictions")),
        "lazy_pool": {
            "full": pick(ms([r for r in s18["kv_budget"] if r["variant"] != "E2"]), ("size", "num_blocks", "variant", "goodput_tok_s", "slo_attainment",
                         "ttft_p50_s", "stall_max_ms", "preemptions", "recompute_share", "batch_max")),
            "early": pick(ms(s18["overbook"]), ("size", "num_blocks", "variant", "goodput_tok_s", "slo_attainment", "ttft_p50_s", "stall_max_ms",
                          "preemptions", "recompute_share", "batch_max", "mean_out_tokens")),
        },
        "same_session": {
            k: pick(ms([r for r in s["vllm_session"]["load"] if r["size"] == "1.5B" and r["rate"] == top]),
                    ("variant", "rate", "ttft_p50_s", "tpot_p50_ms", "stall_p99_ms", "goodput_tok_s", "slo_attainment"))
            for k, s, top in (("chunk", s16, 3), ("prefix", s17, 4), ("lazy", s18, 1.5))
        },
        "latency": pick(vc["latency"], ("size", "workload", "system", "tpot_ms", "ttft_ms", "speedup_vs_hf")),
        "capacity": vc["capacity"],
        "slo": vc["config"]["slo"],
    }
    json.dump(data, sys.stdout, separators=(",", ":"))
    sys.stdout.write("\n")

if __name__ == "__main__":
    main(sys.argv[1])
