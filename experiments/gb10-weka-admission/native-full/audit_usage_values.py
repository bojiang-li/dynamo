"""Compare usage from every AIPerf reply with the corresponding request-end record."""
import json
from pathlib import Path

root=Path(__file__).resolve().parent
episodes={}
for p in (root/"full-corpus").glob("*.json"):
    episodes[json.loads(p.read_bytes())["id"]]=p.stem
result={}
for arm in ("cache","fifo"):
    events={}
    for line in (root/"large-traces"/(arm+".jsonl")).open():
        frame=json.loads(line)
        ev=frame.get("event",frame)
        if ev["event_type"]=="request_end":
            req=ev["request"]
            assert req["x_request_id"] not in events
            events[req["x_request_id"]]=req
    report={"requests":0,"matching_all_usage_fields":0,"disagreements":[]}
    client_sums=dict.fromkeys(("input_tokens","output_tokens","cached_tokens"),0)
    router_sums=client_sums.copy()
    for line in (root/("native-"+arm+"-01")/"profile_export.jsonl").open():
        row=json.loads(line)
        m=row["metadata"]; req=events[m["x_request_id"]]
        report["requests"]+=1
        details={}
        for field,name in (("input_tokens","usage_prompt_tokens"),("output_tokens","usage_completion_tokens"),("cached_tokens","usage_prompt_cache_read_tokens")):
            a=row["metrics"].get(name,{}).get("value");b=req.get(field)
            assert isinstance(a,int) and isinstance(b,int)
            client_sums[field]+=a;router_sums[field]+=b
            if a!=b:
                details[field]={"client":a,"request_end":b}
        if details:
            report["disagreements"].append({"episode":episodes[m["source_trace_id"]],"source_kind":m["source_kind"],
                  "source_outer_idx":m["source_outer_idx"],"source_inner_idx":m.get("source_inner_idx"),"usage":details})
        else:report["matching_all_usage_fields"]+=1
    assert len(events)==report["requests"]==134
    report.update({"client_sums":client_sums,"request_end_sums":router_sums})
    result[arm]=report
(root/"usage-comparison.json").write_text(json.dumps(result,indent=2)+"\n")
print({key:value["disagreements"] for key,value in result.items()})
