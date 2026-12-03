"""Check the captured two-worker trace without loading Dynamo, SGLang or Mooncake."""

import argparse
import hashlib
import json
import struct
from pathlib import Path


LAYOUTS = {
    "A_full": (8, 0),
    "B_full": (0, 8),
    "A_mixed": (4, 0),
    "B_mixed": (0, 4),
    "cold": (0, 0),
    "A_crossover": (4, 5),
    "B_crossover": (5, 4),
}
CROSSOVER_CASES = {"A_crossover", "B_crossover"}
BASE_CASES = set(LAYOUTS) - CROSSOVER_CASES


def require(condition, detail):
    if not condition:
        raise ValueError(str(detail))


def expected_keys(token_bytes):
    previous = b""
    expected = set()
    for start in range(0, 8 * 256, 256):
        previous = hashlib.sha256(previous + token_bytes[start : start + 256]).digest()
        for suffix in ("k", "v"):
            expected.add(f"{previous.hex()}_0_{suffix}")
    return expected


def check_case(row, registry, control):
    case = row["case"]
    layout = dict(zip(("A", "B"), LAYOUTS[case]))
    base = row["start_token"]
    token_bytes = struct.pack("<513I", *range(base, base + 512), 101)
    prompt_sha = hashlib.sha256(token_bytes).hexdigest()
    require(prompt_sha == row["tokens_sha256"], (case, "prompt digest"))
    events = row["object_events"]
    require(set(events) == expected_keys(token_bytes), (case, "physical K/V keys"))
    require(all(event and event[0] == "stored" and isinstance(event[1], int)
                for event in events.values()), (case, "native Mooncake events"))

    scores = row["scores"]
    require((scores["num_blocks"], scores["block_size"]) == (8, 64), (case, scores))
    shared = scores["shared_cache"]
    require(shared["enabled"] and shared["total_hit_blocks"] == 8 and
            shared["ranges"] == [[0, 8]] and not shared.get("error"), (case, shared))
    workers = registry["workers"]
    by_id = {worker_id: label for label, worker_id in workers.items()}
    local_credit = {}
    require(len(scores["workers"]) == 2, (case, scores["workers"]))
    for worker in scores["workers"]:
        label = by_id[worker["worker_id"]]
        device = worker["device_blocks"]
        extra = worker["shared_beyond_device_blocks"]
        remaining = 8 - layout[label]
        loadable = remaining if remaining >= 4 else 0
        require((worker["dp_rank"], device, extra) == (0, layout[label], loadable),
                (case, label, worker))
        require((worker["host_pinned_extension_blocks"], worker["disk_extension_blocks"]) == (0, 0),
                (case, label, worker))
        local_credit[label] = registry["overlap_score_credit"] * device + registry["shared_cache_multiplier"] * extra
    require(set(local_credit) == {"A", "B"}, (case, "incomplete worker score set"))
    loads = row["loads"]
    require(len(loads) == 2 and {item["worker_id"] for item in loads} == set(by_id),
            (case, loads))
    require(all(item["active_requests"] == 0 for item in loads), (case, "outstanding work", loads))
    if "idle_loads" in row:
        idle = row["idle_loads"]
        require(len(idle) == 2 and {item["worker_id"] for item in idle} == set(by_id), (case, idle))
        require(all(item["potential_decode_blocks"] == item["potential_prefill_tokens"] == 0
                    for item in idle), (case, "unequal idle loads", idle))

    receipt = row["receipt"]
    label = by_id[receipt["worker_id"]]
    require(label == receipt["label"] and bool(receipt["request_id"]) and
            bool(receipt["engine_response_id"]), (case, receipt))
    require(receipt["tokens_sha256"] == prompt_sha and
            (receipt["dp_rank"], receipt["prompt_tokens"], receipt["cached_tokens"]) == (0, 513, 512),
            (case, receipt))
    returns = [frame for frame in row["response"] if "cache_receipt" in frame.get("engine_data", {})]
    require(bool(returns), (case, "missing engine acknowledgement in router response"))
    for frame in returns:
        require(frame["engine_data"]["cache_receipt"] == receipt, (case, "engine acknowledgement"))
        route = frame["routing_data"]["worker_id"]
        for phase in ("prefill", "decode"):
            require((route[phase + "_worker_id"], route[phase + "_dp_rank"])
                    == (receipt["worker_id"], receipt["dp_rank"]), (case, "dispatch metadata", route))
        require(frame["token_ids"] == receipt["output_ids"], (case, "output token acknowledgement"))
    if case != "cold":
        require(local_credit[label] == max(local_credit.values()) and
                row["preview"][:2] == [receipt["worker_id"], 0], (case, label, local_credit))
    tier = receipt["details"]
    require(tier["storage_backend"] == "MooncakeStore", (case, tier))
    require((tier.get("device", 0), tier.get("host", 0), tier.get("storage", 0))
            == (64 * layout[label], 0, 64 * (8 - layout[label])), (case, tier))
    result = {"case": case, "route": label, "credit_blocks": local_credit,
              "device_tokens": tier.get("device", 0), "storage_tokens": tier.get("storage", 0)}
    if case in CROSSOVER_CASES:
        require(bool(control), (case, "missing explicit control"))
        other = control["label"]
        require(other != label and layout[other] == 5 and layout[label] == 4 and
                workers[other] == control["worker_id"], (case, control))
        require(control["tokens_sha256"] == prompt_sha and control["engine_response_id"]
                and control["engine_response_id"] != receipt["engine_response_id"], (case, control))
        control_tier = control["details"]
        require(control_tier["storage_backend"] == "MooncakeStore" and
                (control_tier["device"], control_tier["host"], control_tier["storage"],
                 control["cached_tokens"], control["prompt_tokens"], control["completion_tokens"])
                == (320, 0, 0, 320, 513, 1), (case, control))
        result["direct_control"] = {"route": other, "device_tokens": 320, "storage_tokens": 0}
    return result


def check_log(path):
    records = [json.loads(line[len("RESULT "):]) for line in path.read_text().splitlines()
               if line.startswith("RESULT ")]
    registered = [r for r in records if r["kind"] == "registry"]
    require(len(registered) == 1, "Expected exactly one run with two registered endpoints.")
    registry = registered[0]
    require(set(registry["workers"]) == {"A", "B"} and len(set(registry["workers"].values())) == 2,
            registry)
    require((registry["page"], registry["router_temperature"], registry["overlap_score_credit"],
             registry["shared_cache_multiplier"]) == (64, 0., 1., .5), registry)
    completed = [r for r in records if r["kind"] == "complete"]
    routed = [r for r in records if r["kind"] == "routed"]
    require(len(completed) == 1 and [r["case"] for r in routed] == completed[0]["cases"].split(","),
            "Missing routed case or completion record.")
    order = [r["case"] for r in routed]
    observed = set(order)
    require(observed in (BASE_CASES, CROSSOVER_CASES, set(LAYOUTS)), "Missing a mirror or control case.")
    same_prompt_swaps = order == ["A_crossover", "B_crossover"] * 2
    require(same_prompt_swaps or len(observed) == len(order), "Unexpected repeat in fresh-prompt mode.")
    controls = [r for r in records if r["kind"] == "forced_control"]
    expected_controls = [case for case in order if case in CROSSOVER_CASES]
    require([r["case"] for r in controls] == expected_controls, "Missing or reordered forced control.")
    measured_ids = [r["receipt"]["engine_response_id"] for r in routed]
    measured_ids.extend(r["engine_response_id"] for r in controls)
    require(len(set(measured_ids)) == len(measured_ids), "Duplicate engine response ID.")
    for key in ("start_token", "tokens_sha256"):
        distinct = len({r[key] for r in routed})
        require(distinct == (1 if same_prompt_swaps else len(routed)), "Unexpected prompt identity.")
    control_iter = iter(controls)
    for row in routed:
        control = next(control_iter) if row["case"] in CROSSOVER_CASES else None
        print(json.dumps(check_case(row, registry, control), sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, nargs="+")
    args = parser.parse_args()
    for log in args.log:
        check_log(log)


if __name__ == "__main__":
    main()
