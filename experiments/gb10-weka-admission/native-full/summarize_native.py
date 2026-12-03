"""Reduce AIPerf and Dynamo's independent observations of one complete Weka replay."""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time

root=Path(__file__).resolve().parent
arm,attempt=sys.argv[1:3]
stem=f"native-{arm}-{attempt}"
def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
report=json.loads((root/stem/"profile_export_aiperf.json").read_text())
records=lines(root/stem/"profile_export.jsonl")
cap=lines(root/(stem+"-capacity.jsonl"))
# The client can finish before the buffered trace sink flushes its last request.
trace_file=root/"large-traces"/(arm+".jsonl")
expected_ids={r["metadata"]["x_request_id"] for r in records}
deadline=time.monotonic()+90
while True:
    with trace_file.open() as stream:
        complete_lines=[line for line in stream if line.endswith("\n") and line.strip()]
    traces=[obj.get("event",obj) for obj in map(json.loads,complete_lines)]
    seen_ids={t["request"]["x_request_id"] for t in traces if t.get("event_type")=="request_end" and t.get("request",{}).get("x_request_id")}
    if expected_ids<=seen_ids or time.monotonic()>=deadline:
        break
    time.sleep(2)
req=[x["request"] for x in traces if x.get("event_type")=="request_end" and x.get("request")]
select=[x["selection"] for x in traces if x.get("event_type")=="router_selection" and x.get("selection")]
src={}
source_requests={}
for f in sorted((root/"full-corpus").glob("*.json")):
    obj=json.loads(f.read_bytes())
    src[obj["id"]]=f.stem
    source_requests[obj["id"]]=obj["requests"]
meta=[r["metadata"] for r in records]
def val(r,name):
    return r["metrics"].get(name,{}).get("value")
def positive(rows):
    return [r for r in rows if val(r,"time_to_first_token") is not None]
def aggregate(rows):
    ok=positive(rows)
    def distribution(name):
        values=sorted(v for r in ok if (v:=val(r,name)) is not None)
        if not values: return None
        return {"n":len(values),"p50":statistics.median(values),"p95":values[math.ceil(len(values)*.95)-1],"sum":round(sum(values),3)}
    return {"rows":len(rows),"with_first_token":len(ok),
            "ttft_ms":distribution("time_to_first_token"),"request_ms":distribution("request_latency"),
            "usage_prompt":distribution("usage_prompt_tokens"),"usage_cached":distribution("usage_prompt_cache_read_tokens"),
            "usage_output":distribution("usage_completion_tokens"),"tokenized_input":distribution("input_sequence_length")}
fidelity={"source_requests":len(records),"exact_output_counts":0,"exact_input_counts":0,
          "source_inputs":0,"source_outputs":0,"actual_inputs":0,"actual_outputs":0}
input_deltas=[]
for row in records:
    metadata=row["metadata"]
    original=source_requests[metadata["source_trace_id"]][metadata["source_outer_idx"]]
    if metadata["source_kind"]=="weka_subagent":
        original=original["requests"][metadata["source_inner_idx"]]
    else:
        assert metadata["source_kind"] in {"weka_main", "weka_flat"}
        assert metadata.get("source_inner_idx") is None and "out" in original
    observed_in=val(row,"usage_prompt_tokens")
    observed_out=val(row,"usage_completion_tokens")
    if observed_in is None or observed_out is None:
        continue
    input_deltas.append(observed_in-original["in"])
    fidelity["source_inputs"]+=original["in"]
    fidelity["source_outputs"]+=original["out"]
    fidelity["actual_inputs"]+=observed_in
    fidelity["actual_outputs"]+=observed_out
    fidelity["exact_output_counts"]+=observed_out==original["out"]
    fidelity["exact_input_counts"]+=observed_in==original["in"]
if input_deltas:
    fidelity["retokenized_delta_min"]=min(input_deltas)
    fidelity["retokenized_delta_max"]=max(input_deltas)
    fidelity["retokenized_median_absolute_delta"]=statistics.median(map(abs,input_deltas))
per_episode={f:aggregate([r for r in records if r["metadata"].get("source_trace_id")==i]) for i,f in src.items()}
by_worker=defaultdict(lambda:{"n":0,"in":0,"out":0,"cached":0})
for r in req:
    w=r.get("worker") or {}
    wid=str(w.get("decode_worker_id",w.get("prefill_worker_id","unrecorded")))
    item=by_worker[wid]
    item["n"]+=1
    for key,field in [("in","input_tokens"),("out","output_tokens"),("cached","cached_tokens")]:
        item[key]+=r.get(field) or 0
trace_decision=Counter(s["candidate_count"] for s in select)
by_external_id={r["x_request_id"]:r for r in req if r.get("x_request_id")}
by_selection={s["request_id"]:s for s in select}
matches=0
usage_mismatch=Counter()
by_session=defaultdict(list)
selected_min=Counter()
for row in records:
    m=row["metadata"]
    r=by_external_id.get(m.get("x_request_id"))
    if r is None:
        continue
    matches+=1
    for client,router in [("usage_prompt_tokens","input_tokens"),("usage_completion_tokens","output_tokens"),("usage_prompt_cache_read_tokens","cached_tokens")]:
        if val(row,client)!=r.get(router): usage_mismatch[router]+=1
    w=(r.get("worker") or {}).get("decode_worker_id")
    by_session[m["conversation_id"]].append((m["turn_index"],w,r.get("input_tokens",0),r.get("cached_tokens",0)))
    selection=by_selection.get(r["request_id"])
    if selection and selection["candidates"] and w is not None:
        candidates=selection["candidates"]
        cost=next((c for wid,dp,c in candidates if wid==w),None)
        if cost is None: selected_min["chosen_candidate_not_retained"]+=1
        else: selected_min["minimum_cost" if cost==min(c for _,_,c in candidates) else "above_minimum_cost"]+=1
placement=defaultdict(lambda:{"requests":0,"cached":0,"prompt":0})
for session in by_session.values():
    previous=None
    for turn,w,prompt,cached in sorted(session):
        key="first_observed_turn" if previous is None else "same_worker" if w==previous else "worker_changed"
        placement[key]["requests"]+=1
        placement[key]["cached"]+=cached
        placement[key]["prompt"]+=prompt
        previous=w
ids=sorted((m.get("source_trace_id"),m.get("source_outer_idx",-1),(-1 if m.get("source_inner_idx") is None else m["source_inner_idx"]),m.get("source_kind","")) for m in meta)
def peak(prefix):
    return max((sum(v for k,v in r["metrics"].items() if k.startswith(prefix) and ("worker_active" not in prefix or 'request_phase="decode"' in k)) for r in cap),default=None)
result={"arm":arm,"attempt":attempt,"trace_revision":"pinned Weka trace 8a5df339ba3c31a48dd79a2f5ceb81e08679266b",
        "duration":report.get("benchmark_duration"),"request_rate":report.get("request_throughput"),
        "server_reported_error_rate":report.get("request_error_rate"),"errors":report.get("error_summary"),
        "source_record_multiset_sha256":hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest(),
        "trace_fidelity":fidelity,
        "sources":dict(Counter(m.get("source_kind") for m in meta)),"sessions":len({m.get("conversation_id") for m in meta}),
        "all":aggregate(records),"per_episode":per_episode,"router_completed":len(req),
        "router_worker_usage":list(sorted(by_worker.values(),key=lambda x:-x["n"])),
        "client_router_matched_requests":matches,"client_router_usage_disagreements":dict(usage_mismatch),
        "placement_relative_to_previous_turn":dict(placement),"selected_cost":dict(selected_min),
        "router_selection_candidate_count":dict(trace_decision),"peak_pending":peak("dynamo_frontend_router_queue_pending_requests{"),
        "peak_decoding":peak("dynamo_frontend_worker_active_requests{"),
        "minimum_host_available_GiB":round(min(r["MemAvailable_KiB"] for r in cap)/1024**2,2)}
(root/(stem+"-summary.json")).write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps({k:v for k,v in result.items() if k not in ["all","per_episode"]},indent=2))
print(json.dumps(result["all"],indent=2))
