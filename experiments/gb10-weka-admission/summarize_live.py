"""Validate matched server usage receipts and reduce live queue observations."""
import collections
import hashlib
import itertools
import json
import math
import os
import statistics
from pathlib import Path

root = Path(os.environ.get("REPLAY_DIR", "/job"))
base = root / "live/heldout-01"
manifest = json.loads((base / "cases.json").read_text())
digest = hashlib.sha256(json.dumps(manifest, separators=(",", ":")).encode()).hexdigest()
assert digest == "6ec22d66beaa28c9cd8f8f6b231cb948af0405f9e251f6249e6466ed69a052f8"
arms = ("fcfs", "history", "anonymous")

def load_lines(path):
    with path.open() as f:
        return [json.loads(line) for line in f]

def stats(data):
    seq = sorted(data)
    return {"p50": round(statistics.median(seq), 4),
            "p95": round(seq[math.ceil(0.95 * len(seq)) - 1], 4),
            "mean": round(statistics.fmean(seq), 4)}

all_rows = collections.defaultdict(list)
cohorts = []
aggregate = {}
for n, cases in enumerate(manifest, 1):
    expected = {r["id"]: r for r in cases}
    assert len(expected) == len(cases) == 64
    results = {}
    for arm in arms:
        prefix = base / f"{n:02}-{arm}"
        receipts = load_lines(prefix.with_suffix(".jsonl"))
        metrics = load_lines(prefix.with_suffix(".metrics"))
        assert len(receipts) == 64 and {r["id"] for r in receipts} == set(expected)
        for r in receipts:
            case = expected[r["id"]]
            assert all(r[key] == value for key, value in case.items())
            assert r["ttft"] > 0 and r["elapsed"] >= r["ttft"]
        def peak(start, required=""):
            return int(max(v for tick in metrics for k, v in tick["metrics"].items()
                           if k.startswith(start) and required in k))
        runtime = max(r["end_offset"] for r in receipts)
        results[arm] = {"ttft_seconds": stats(r["ttft"] for r in receipts),
                        "e2e_seconds":stats(r["elapsed"] for r in receipts),
                        "duration_seconds":round(runtime,4),
                        "max_send_lag_seconds":round(max(r["send_lag"] for r in receipts),5),
                        "peak_waiting":peak("dynamo_frontend_router_queue_pending_requests{"),
                        "peak_decoding":peak("dynamo_frontend_worker_active_requests{",'request_phase="decode"')}
        all_rows[arm].extend(receipts)
    cohorts.append({"episode":cases[0]["episode"], "sessions":len({r["session"] for r in cases}),
                    "requests":len(cases),"output_tokens":sum(r["out_tokens"] for r in cases),
                    "per_arm":results})
for arm, rows in all_rows.items():
    output=sum(r["out_tokens"] for r in rows)
    duration=sum(c["per_arm"][arm]["duration_seconds"] for c in cohorts)
    assert len(rows)==512 and len({r["id"] for r in rows})==512 and output==357627
    aggregate[arm]={"requests":len(rows), "input_tokens":sum(r["in_tokens"] for r in rows),
                    "output_tokens":output,"ttft_seconds":stats(r["ttft"] for r in rows),
                    "e2e_seconds":stats(r["elapsed"] for r in rows),
                    "output_tokens_per_active_window_second":round(output/duration,3),
                    "sum_active_seconds":round(duration,4),
                    "max_pending":max(c["per_arm"][arm]["peak_waiting"] for c in cohorts),
                    "max_decoding":max(c["per_arm"][arm]["peak_decoding"] for c in cohorts)}
# Only compare order for the same pairs visibly waiting together in every arm.
# First streamed content is observable; it can follow actual dispatch by a prefill.
indexed = {arm:{r["id"]:r for r in rows} for arm,rows in all_rows.items()}
pair_order = {arm:{"shorter_first":0,"longer_first":0,"tied_first_content":0} for arm in arms}
pairs_per_episode = {}
for window in manifest:
    n=0
    for left,right in itertools.combinations((r["id"] for r in window),2):
        if indexed["fcfs"][left]["out_tokens"]==indexed["fcfs"][right]["out_tokens"]:
            continue
        first_times={}
        for arm in arms:
            a,b=indexed[arm][left],indexed[arm][right]
            fa,fb=a["sent_offset"]+a["ttft"],b["sent_offset"]+b["ttft"]
            if max(a["sent_offset"],b["sent_offset"])>=min(fa,fb):
                break
            first_times[arm]=(fa,fb)
        if len(first_times)!=len(arms):
            continue
        n+=1
        for arm,(fa,fb) in first_times.items():
            a,b=indexed[arm][left],indexed[arm][right]
            key=("tied_first_content" if fa==fb else "shorter_first"
                 if (fa<fb)==(a["out_tokens"]<b["out_tokens"]) else "longer_first")
            pair_order[arm][key]+=1
    pairs_per_episode[window[0]["episode"]]=n
for arm,rows in all_rows.items():
    buckets={}
    for label,lo,hi in [("1_to_128",1,128),("129_to_1023",129,1023),("1024_to_2048",1024,2048)]:
        subset=[r for r in rows if lo<=r["out_tokens"]<=hi]
        buckets[label]={"n":len(subset),"ttft_seconds":stats(r["ttft"] for r in subset)}
    aggregate[arm]["ttft_by_output_tokens"]=buckets
result={"trace_sha256":json.loads((root/"prepared/manifest.json").read_text())["trace_sha256"],
        "cases_sha256":digest, "native_offline_score":json.loads((root/"score.json").read_text()),
        "live_router":"04f3f414f315c92d6c09f0bc9d64f39faa0f4105","offline_replay":"79aeab75cd06cd1d37f178499166ab24c4860b94",
        "live_model":"Qwen3-0.6B BF16, four decode slots, single GB10, no prefix caching",
        "live_trace_mapping":"First four eligible >=64-request episodes in single-session and multi-session strata. Input ceil(original/32) clamped to [64,8192]. Output clamped to [1,2048], ignore EOS. Gaps divided by 12 and capped at two seconds. One window per episode and policy. Six policy orders cycled; all arms retain their independent predictor state across windows.",
        "aggregate":aggregate,"cohorts":cohorts,
        "shared_wait_pairs":{"definition":"Different actual output lengths, both requests sent before either produced its first content in all three arms in their matched episode. First streamed content includes prefill time.","n_by_episode":pairs_per_episode,"arms":pair_order}}
(root/"summary-live-01.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(aggregate,indent=2))
