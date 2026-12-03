"""Pair AIPerf records from two policies by their original Weka request identities."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median

parser = argparse.ArgumentParser()
parser.add_argument("root", type=Path)
parser.add_argument("candidate")
parser.add_argument("reference")
parser.add_argument("output", type=Path)
parser.add_argument("--complete", action="store_true")
args = parser.parse_args()
metrics = {
    "ttft_ms": "time_to_first_token",
    "latency_ms": "request_latency",
    "cached_tokens": "usage_prompt_cache_read_tokens",
    "prompt_tokens": "usage_prompt_tokens",
    "output_tokens": "usage_completion_tokens",
}
def read_rows(arm):
    result = {}
    with (args.root / f"native-{arm}-01" / "profile_export.jsonl").open() as fp:
        for line in fp:
            row = json.loads(line)
            m = row["metadata"]
            key = (m["source_trace_id"], m["source_outer_idx"], m.get("source_inner_idx"), m["source_kind"])
            if key in result:
                raise ValueError("Duplicate source request identity")
            result[key] = {label: row["metrics"].get(name, {}).get("value") for label, name in metrics.items()}
    return result
candidate = read_rows(args.candidate)
reference = read_rows(args.reference)
keys = set(candidate) & set(reference)
if not keys:
    raise ValueError("No paired source requests")
if args.complete and (len(keys) != 134 or set(candidate) != set(reference)):
    raise ValueError("Expected the same 134 source requests in two complete replays")
sources = {}
for file in (args.root / "full-corpus").glob("*.json"):
    episode = json.loads(file.read_bytes())
    sources[episode["id"]] = file.stem
def stats(values):
    if not values:
        return {}
    ordered = sorted(values)
    return {"n": len(values), "min": ordered[0], "p50": median(ordered), "p95": ordered[math.ceil(len(ordered)*.95)-1], "max": ordered[-1], "sum": sum(ordered)}
def compare(subset):
    out = {"pairs": len(subset)}
    for metric in metrics:
        values = [(candidate[k][metric], reference[k][metric]) for k in subset if candidate[k][metric] is not None and reference[k][metric] is not None]
        diff = [a-b for a,b in values]
        out[metric] = {"candidate": stats([a for a,_ in values]), "reference": stats([b for _,b in values]),
                       "paired_difference": stats(diff), "directions": dict(Counter("lower" if d<0 else "higher" if d>0 else "equal" for d in diff))}
    return out
bins = [(0, 64), (64, 256), (256, 1024), (1024, float("inf"))]
by_output = {}
for low, high in bins:
    label = f"{low+1}-{int(high)}" if math.isfinite(high) else f"{low+1}+"
    subset = [k for k in keys if (length := reference[k]["output_tokens"]) is not None and low < length <= high]
    if not subset:
        continue
    assert all(candidate[k]["output_tokens"] == reference[k]["output_tokens"] for k in subset)
    by_output[label] = compare(subset)
result = {"candidate": args.candidate, "reference": args.reference, "complete": args.complete,
          "finished": {args.candidate: len(candidate), args.reference: len(reference)}, "all": compare(keys),
          "by_output_length": by_output,
          "by_episode": {episode: compare([k for k in keys if k[0]==ident]) for ident,episode in sorted(sources.items(), key=lambda pair: pair[1])},
          "by_request_kind": {kind: compare([k for k in keys if k[3]==kind]) for kind in sorted({k[3] for k in keys})}}
args.output.write_text(json.dumps(result, indent=2)+"\n")
print("paired",len(keys),"of",len(candidate),len(reference),"TTFT",result["all"]["ttft_ms"],flush=True)
