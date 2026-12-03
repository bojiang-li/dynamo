"""Check the recorded gateway, routing and planner observations using the Python standard library."""

import json
from pathlib import Path

evidence = json.loads(Path(__file__).with_name("results.json").read_text())
assert evidence["stock_guard"]["exit_code"] == 1
single = evidence["stock_single"]
bypass = evidence["guard_only_bypassed"]
bridge = evidence["identity_bridge"]
for trial in (single, bypass, bridge):
    assert len(trial["requests"]) == 4
    assert sum(r["output_tokens"] for r in trial["requests"]) == trial["output_tokens"] == 384
    assert set(trial["instance_ids"]) == {r["worker"] for r in trial["requests"]}
    assert all(r["input_tokens"] == 256 for r in trial["requests"])
control = single["sample"]
assert len(control["before"]) == len(control["after"]) == 1
assert control["original_advisory"]["decision"] == control["candidate_advisory"]["decision"] == 2
broken = bypass["sample"]
assert not broken["before"] and not broken["after"]
assert len(broken["unjoined"]) == 1 and broken["unjoined"][0] not in bypass["instance_ids"]
assert broken["missing"] == 2
assert broken["live_provider"]["reason"]["decode"] == "worker_join_failure"
fixed = bridge["sample"]
raw = list(fixed["before"].values())
merged = list(fixed["after"].values())
assert len(raw) == 2 and len(merged) == 1 and fixed["live_provider"]["rows"] == 1
assert set((r["c"],r["d"],r["kv"]) for r in raw + merged) == {(104,4,1404)}
assert fixed["original_advisory"]["reason"] == "worker_count_mismatch"
assert fixed["candidate_advisory"]["decision"] == 2
route = evidence["wire_and_router"]
assert route["produced"] == 160 and route["no_worker_id_given_to_router"]
actually_routed = route["router_reported_worker"][0]["worker_id"]
assert actually_routed["prefill_worker_id"] == actually_routed["decode_worker_id"] in route["candidate_ids"]
assert len(route["sample"]) == 3 and route["total_complete_active_counters"] == 159
assert set(route["equal_fields"]) == {"counter_id","dp_rank","queued_requests","scheduled_requests","version","wall_time"}
assert len({(r["counter"], r["decode"], r["scheduled_kv"]) for r in route["sample"].values()}) == 1
life = evidence["lifecycle"]
assert life["group_process_exit"] == 1 and life["signal"] == "SIGTERM"
stages = {row["event"]:row for row in life["events"]}
assert set(stages["verified"]["new"]).isdisjoint(stages["verified"]["old"])
assert stages["old_unavailable"]["instances"] == stages["old_unavailable"]["cards"] == stages["old_unavailable"]["samples"] == []
assert all(row["tokens"] == 8 for row in life["events"] if row["event"] == "new_worker_inference")
assert {row["worker"] for row in life["events"] if row["event"] == "new_worker_inference"} == set(stages["verified"]["new"])
two = evidence["two_physical_schedulers"]
assert two["actual_tokens"] == 680 and two["observations_with_3_vs_1_load"] > 0
check = two["example"]
assert sorted(row["d"] for row in check["stock"].values()) == [1,3,3]
assert sorted(row["d"] for row in check["prototype"].values()) == [1,3]
assert sorted(row["kv"] for row in check["prototype"].values()) == [519,1431]
assert check["independent_subscriber_rows"] == 2 and check["prototype_advisory"]["decision"] == 3
assert check["stock_advisory"]["reason"] == "worker_count_mismatch"
print("Validated the single gateway control, double gateway join, load scaling, routing, restart and independent schedulers.")
