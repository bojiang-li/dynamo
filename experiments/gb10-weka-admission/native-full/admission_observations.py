"""Measure observed contention and selection order from the native frontend trace."""
import argparse
from collections import Counter
import json
from itertools import combinations
import hashlib
import math
from pathlib import Path
import statistics

parser = argparse.ArgumentParser()
parser.add_argument("root", type=Path)
parser.add_argument("arm", choices=("cache", "fifo"))
parser.add_argument("out", type=Path)
args = parser.parse_args()
stem = f"native-{args.arm}-01"
client = {}
for line in (args.root / stem / "profile_export.jsonl").open():
    row = json.loads(line)
    ident = row["metadata"]["x_request_id"]
    assert ident not in client
    client[ident] = row
requests = {}
selected = {}
session_header = {}
with (args.root / "large-traces" / (args.arm + ".jsonl")).open() as stream:
    for line in stream:
        if not line.endswith("\n"):
            continue
        frame = json.loads(line)
        event = frame.get("event", frame)
        if event["event_type"] == "request_end":
            request = event["request"]
            if request.get("x_request_id") in client:
                assert request["request_id"] not in requests
                requests[request["request_id"]] = request
                session_header[request["x_request_id"]] = (event.get("agent_context") or {}).get("session_id")
        if event["event_type"] == "router_selection":
            ident = event["selection"]["request_id"]
            assert ident not in selected
            selected[ident] = event["event_time_unix_ms"]
assert len(requests) == len(client) and requests.keys() <= selected.keys()
spans = [(r["request_received_ms"], selected[ident]) for ident, r in requests.items()]
assert all(start <= end for start, end in spans)
# A later arrival selected first requires two strictly ordered pairs of timestamps.
overlaps = ties = overtakes = 0
for first, second in combinations(spans, 2):
    (a, b), (c, d) = sorted((first, second))
    if a == c:
        ties += 1
    elif c < b:
        overlaps += 1
        overtakes += d < b
capacity = [json.loads(line) for line in (args.root / (stem + "-capacity.jsonl")).open()]
hist = Counter()
duration = Counter()
for i, rec in enumerate(capacity):
    observed = [v for k, v in rec["metrics"].items() if k.startswith("dynamo_frontend_router_queue_pending_requests{")]
    if not observed:
        continue
    pending = int(sum(observed))
    hist[pending] += 1
    if i + 1 < len(capacity):
        gap = capacity[i + 1]["monotonic_seconds"] - rec["monotonic_seconds"]
        if 0 <= gap <= 15:
            duration[pending] += gap
def distribution(values):
    seq = sorted(values)
    return {"p50": statistics.median(seq), "p95": seq[math.ceil(len(seq) * .95) - 1], "max": seq[-1]}
sessions = {}
session_mismatches = 0
for identifier, row in client.items():
    metadata = row["metadata"]
    logical = metadata["conversation_id"]
    observed = session_header[identifier]
    session_mismatches += not observed or observed != metadata["x_correlation_id"]
    sessions.setdefault(logical, set()).add(observed)
fingerprints = []
blocks = 0
trace_sizes = set()
for r in requests.values():
    replay = r["replay"]
    size = replay["trace_block_size"]
    length = replay["input_length"]
    hashes = replay["input_sequence_hashes"]
    assert size > 0 and len(hashes) == (length + size - 1) // size
    assert length == r["input_tokens"]
    trace_sizes.add(size)
    blocks += len(hashes)
    m = client[r["x_request_id"]]["metadata"]
    identity = [m["source_trace_id"], m["source_outer_idx"], m.get("source_inner_idx", -1), m["source_kind"]]
    digest = hashlib.sha256(json.dumps([size, length, hashes], separators=(",", ":")).encode()).hexdigest()
    fingerprints.append([identity, digest])
assert len(set(str(row[0]) for row in fingerprints)) == len(requests)
fingerprint_bytes = json.dumps(sorted(fingerprints, key=lambda r: json.dumps(r[0])), separators=(",", ":")).encode()
output = {
    "prompt_fingerprints": {
        "source_identity_and_token_sequence_digest": hashlib.sha256(fingerprint_bytes).hexdigest(),
        "source_requests": len(fingerprints),
        "trace_block_sizes": sorted(trace_sizes),
        "total_hash_blocks_including_partial_tails": blocks,
    },
    "session_observations": {
        "source_conversations": len(sessions),
        "distinct_router_session_ids": len(set(session_header.values()) - {None}),
        "conversations_with_multiple_router_ids": sum(len(values) > 1 for values in sessions.values()),
        "client_router_session_mismatches": session_mismatches,
    },
    "arm": args.arm,
    "requests": len(requests),
    "distinct_arrival_pairs_overlapping_before_router_selection": overlaps,
    "strictly_later_arrivals_selected_first": overtakes,
    "pairs_with_same_arrival_millisecond": ties,
    "arrival_to_selection_ms": distribution([end - start for start, end in spans]),
    "router_prefill_wait_ms": distribution([r["prefill_wait_time_ms"] for r in requests.values()]),
    "router_prefill_ms": distribution([r["prefill_time_ms"] for r in requests.values()]),
    "request_end_queue_depth": dict(sorted(Counter(r["queue_depth"] for r in requests.values()).items())),
    "pending_gauge_sample_counts": dict(sorted(hist.items())),
    "pending_gauge_sampled_seconds": {key: round(v, 3) for key, v in sorted(duration.items())},
}
args.out.write_text(json.dumps(output, indent=2) + "\n")
print(json.dumps(output))
