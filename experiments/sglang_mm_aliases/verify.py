import json
from pathlib import Path

r = Path(__file__).resolve().parent / "tape"


def load(n):
    return json.loads((r / n).read_text())


phys = {x["step"]: x for x in load("timeline.json")}
normal = {x["step"]: x for x in load("normal-native.json")}
assert phys["a-cold"]["physical"][0]["block_hashes"] == [
    p["native"] for p in phys["a-cold"]["observation"]["pages"]
]
assert phys["b-warm"]["matched_before"] == 24 and not phys["b-warm"]["physical"]
assert phys["a-b"]["matched_before"] == 0 and phys["b-a"]["matched_before"] == 32
assert phys["a-b"]["observation"]["route"] != phys["b-a"]["observation"]["route"]
assert [p["native"] for p in phys["a-b"]["observation"]["pages"]] == [
    p["native"] for p in phys["b-a"]["observation"]["pages"]
]
assert (
    phys["a-split"]["matched_before"] == 16
    and phys["b-extended"]["matched_before"] == 24
)
assert (
    phys["different-tenant"]["matched_before"] == 0
    and phys["changed-content-same-url"]["matched_before"] == 0
)
assert [p["native"] for p in phys["b-warm"]["observation"]["pages"]] != [
    p["native"] for p in phys["changed-content-same-url"]["observation"]["pages"]
]
expect = [
    ("a-cold", "a-cold", [3, 0, 0, 0]),
    ("a-cold", "b-warm", [0, 0, 0, 0]),
    ("b-warm", "b-warm", [3, 0, 0, 0]),
    ("b-extended", "b-extended", [4, 0, 0, 0]),
    ("a-split", "a-split", [3, 0, 0, 0]),
    ("a-split", "a-cold", [3, 0, 0, 0]),
    ("a-b", "a-b", [4, 0, 0, 0]),
    ("a-b", "b-a", [0, 0, 0, 0]),
    ("b-a", "b-a", [4, 0, 0, 0]),
    ("b-a", "a-b", [4, 0, 0, 0]),
    ("a-c", "a-c", [4, 0, 0, 0]),
    ("c-a", "c-a", [4, 0, 0, 0]),
    ("b-warm", "different-tenant", [0, 0, 0, 0]),
    ("different-tenant", "different-tenant", [3, 0, 0, 0]),
    ("host-after-request", "a-cold", [3, 0, 3, 0]),
    ("host-after-request", "b-warm", [3, 0, 3, 0]),
    ("worker2-a", "b-warm", [3, 0, 3, 0]),
    ("worker2-b", "b-warm", [3, 3, 3, 0]),
    ("changed-content-same-url", "b-warm", [3, 3, 3, 0]),
    ("remove-old-physical-variant", "a-cold", [0, 3, 3, 0]),
    ("remove-old-physical-variant", "b-warm", [3, 3, 3, 0]),
    ("remove-old-physical-variant", "b-extended", [3, 3, 3, 0]),
    ("device-evict", "b-warm", [0, 3, 3, 0]),
    ("host-evict", "b-warm", [0, 3, 0, 0]),
    ("worker2-clear", "b-warm", [0, 0, 0, 0]),
]
for step, q, expected in expect:
    assert normal[step]["scores"][q] == expected, (
        step,
        q,
        expected,
        normal[step]["scores"][q],
    )
assert all(x == [0, 0, 0, 0] for x in normal["worker2-clear"]["scores"].values())
assert len(normal["b-warm"]["old_transfer_mapping_misses"]) == 3
assert len(normal["b-a"]["old_transfer_mapping_misses"]) == 4
bound = {x["step"]: x for x in load("bounded-native.json")}
assert bound["b-warm"]["scores"]["b-warm"] == [1, 0, 0, 0]
assert all(
    s["registry"][0] <= 5 and s["registry"][1] <= 4
    for s in load("bounded.json")["steps"]
)
gaps = {x["step"]: x for x in load("gap-native.json")}
assert gaps["b-idempotent"]["scores"]["a-cold"] == [0, 0, 0, 0] and gaps["worker2-b"][
    "scores"
]["b-warm"] == [0, 3, 0, 0]
assert all(
    all(s == [0, 0, 0, 0] for s in x["scores"].values())
    for x in load("unsupported-native.json")
)
print(
    "25 independent per-worker/per-tier score expectations, physical IDs/kv hits, mixed-label order, incarnation isolation, bounded state, gaps and old transfer incompatibility validated"
)
recovered = {x["step"]: x for x in load("recovered-native.json")}
for step in ["a-split", "host-after-request"]:
    assert recovered[step]["scores"]["b-warm"] == [0, 0, 0, 0]
for step in [
    "worker2-a",
    "worker2-b",
    "changed-content-same-url",
    "remove-old-physical-variant",
    "device-evict",
    "worker2-clear",
]:
    assert recovered[step]["scores"] == normal[step]["scores"], step
mixed = {x["step"]: x for x in load("mixed-native.json")}
mphys = {x["step"]: x for x in load("mixed-timeline.json")}
assert mphys["v2-b"]["matched_before"] == 24 and not mphys["v2-b"]["physical"]
assert (
    mphys["v1-b"]["matched_before"] == 0
    and mphys["v1-b"]["physical"]
    and mphys["v1-b"]["observation"] is None
)
assert (
    mphys["v1-b-repeat"]["matched_before"]
    == mphys["v2-b-repeat"]["matched_before"]
    == 24
)
assert mixed["v2-b"]["scores"]["v2-b"] == [3, 0, 0, 0] and mixed["v1-b"]["scores"][
    "v2-b"
] == [3, 3, 0, 0]
assert mixed["v2-cleared"]["scores"]["v2-b"] == [0, 3, 0, 0] and mixed["v1-cleared"][
    "scores"
]["v2-b"] == [0, 0, 0, 0]
print(
    "Peer snapshot repairs only the affected source; stale checkpoint refused; mixed-capability worker remains on scoped-salt fallback."
)
