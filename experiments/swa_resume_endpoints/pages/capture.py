"""Compare per-page SWA residency with whole-window claims on real cache trees."""

import json
import math
import os
from pathlib import Path
import sys

os.environ["SGLANG_USE_CPU_ENGINE"] = "1"
import msgspec
from sglang.srt.disaggregation.kv_events import EventBatch

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent))
import engine_helpers as h
import producer as endpoints


def packet(events):
    return msgspec.msgpack.encode(EventBatch(ts=1.0, events=events))


class PagePublisher:
    def __init__(self, confirmed):
        self.confirmed = confirmed
        self.present = set()

    def capture(self, stage):
        endpoint = self.confirmed.update(stage)
        pages = set()
        for block_hash, path in self.confirmed.paths.items():
            end = len(path)
            if not self.confirmed.cache.tree_core.swa_tombstone_ranges(
                h.rad(path), end - h.page, end, component_type=h.ComponentType.SWA
            ):
                pages.add(block_hash)
        additions = sorted(pages - self.present)
        removals = sorted(self.present - pages)
        self.present = pages
        common = dict(
            medium="GPU", group_idx=1, kv_cache_spec_kind="swa_page_residency"
        )
        updates = []
        if removals:
            updates.append(endpoints.EndpointRemove(block_hashes=removals, **common))
        if additions:
            updates.append(
                endpoints.EndpointStore(
                    block_hashes=additions,
                    parent_block_hash=None,
                    token_ids=[],
                    block_size=h.page,
                    lora_id=None,
                    **common,
                )
            )
        name = self.confirmed.name
        (endpoints.out / f"{stage}-{name}-pages.msgpack").write_bytes(packet(updates))
        dense = (endpoints.out / f"{stage}-{name}-dense.msgpack").read_bytes()
        combined = (endpoints.out / f"{stage}-{name}-full.msgpack").read_bytes()
        return dict(
            page_add=additions,
            page_remove=removals,
            page_count=len(pages),
            byte_count=len(packet(updates)),
            endpoint_add=endpoint["endpoint_stores"],
            endpoint_remove=endpoint["endpoint_removes"],
            endpoint_count=endpoint["confirmed"],
            dense_event_count=endpoint["dense_events"],
            endpoint_extra_bytes=len(combined) - len(dense),
        )


def capture_case(window, branches, shared_length, probe_before_eviction=True):
    h.window = endpoints.window = window
    suffix_length = math.ceil(window / h.page) * h.page + 2 * h.page
    h.capacity = 4096 + 2 * shared_length + branches * suffix_length
    label = f"w{window}-b{branches}-s{shared_length}"
    if not probe_before_eviction:
        label += "-unprobed"
    directory = root / f"captures-{h.backend}" / label
    directory.mkdir(parents=True, exist_ok=True)
    endpoints.out = directory
    a, ap = h.create()
    b, bp = h.create()
    a_pub = PagePublisher(endpoints.EndpointProducer(a, "a"))
    b_pub = PagePublisher(endpoints.EndpointProducer(b, "b"))
    shared = list(range(1000, 1000 + shared_length))
    first, stride = (10000, 4000) if probe_before_eviction else (2000, 1000)
    paths = [
        shared + list(range(first + i * stride, first + i * stride + suffix_length))
        for i in range(branches)
    ]
    b_path = shared[:-32] + list(range(900000, 900000 + suffix_length))
    queries = {"cold": [700000] * 32, "other-worker-leaf": b_path}
    for i in sorted({0, 1, branches - 1}):
        branch = paths[i]
        for length in sorted(
            {
                16,
                max(16, shared_length // 2),
                shared_length - 32,
                shared_length - 16,
                shared_length,
                shared_length + 16,
                shared_length + suffix_length - 48,
                shared_length + suffix_length - 32,
                len(branch),
            }
        ):
            queries[f"branch{i}-at{length}"] = branch[:length] + [800000, 800001] * 8
    stages = []

    def record(name):
        signals = {"a": a_pub.capture(name), "b": b_pub.capture(name)}
        expected = {}
        if probe_before_eviction or name not in ("empty", "warm"):
            expected = {
                label: [h.matched(cache, tokens) for cache in (a, b)]
                for label, tokens in queries.items()
            }
        stages.append({"name": name, "signals": signals, "expected": expected})

    record("empty")
    for path in paths:
        h.insert(a, ap, path)
    h.insert(b, bp, b_path)
    record("warm")
    locks = [
        a.lock(a.match_prefix(h.MatchPrefixParams(key=h.rad(path))).last_device_node)
        for path in paths
    ]
    request = min(shared_length, 128)
    expired = a.evict(h.EvictParams(window_num_tokens={"swa": request}))
    for lock in locks:
        a.unlock(lock)
    record("evicted")
    fork = shared + [810000, 810001] * 16
    h.insert(a, ap, fork)
    record("recompute")
    a.reset()
    record("clear-a")
    h.insert(a, ap, paths[-1])
    record("restart")
    data = {
        "window": window,
        "branches": branches,
        "page_size": h.page,
        "shared_length": shared_length,
        "reported_eviction": {
            "full": expired.num_tokens_evicted,
            "swa": expired.window_num_tokens_evicted["swa"],
        },
        "queries": queries,
        "stages": stages,
    }
    (directory / "expected.json").write_text(
        json.dumps(data, separators=(",", ":")) + "\n"
    )
    lost = stages[2]["signals"]["a"]
    assert expired.num_tokens_evicted == 0 and lost["dense_event_count"] == 0
    assert (
        len(lost["page_remove"]) == expired.window_num_tokens_evicted["swa"] // h.page
    )
    print(
        directory.name,
        "queries",
        len(queries),
        "pages",
        len(lost["page_remove"]),
        "endpoints",
        lost["endpoint_remove"],
        "payload",
        lost["byte_count"],
        flush=True,
    )
    return directory.name


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "unprobed":
        h.policy = "paged"
        case = capture_case(128, 32, 128, False)
        manifest_path = root / f"captures-{h.backend}" / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        if case not in manifest["complete"]:
            manifest["complete"].append(case)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        sys.exit(0)
    cases = [(w, b, 128) for w in (32, 128) for b in (2, 8, 32)]
    cases.extend(
        [(17, 3, 128), (33, 3, 128), (127, 3, 128), (128, 4, 512), (1024, 4, 4096)]
    )
    complete = []
    errors = []
    for w, b, s in cases:
        try:
            complete.append(capture_case(w, b, s))
        except (RuntimeError, ValueError, AssertionError) as exc:
            errors.append(
                {
                    "window": w,
                    "branches": b,
                    "shared": s,
                    "type": type(exc).__name__,
                    "message": str(exc),
                }
            )
            print("unsupported or failed", w, b, s, repr(exc), flush=True)
    (root / f"captures-{h.backend}" / "manifest.json").write_text(
        json.dumps({"complete": complete, "errors": errors}, indent=2) + "\n"
    )
    assert len(complete) >= 6 and all(
        f"w{w}-b{b}-s128" in complete for w in (32, 128) for b in (2, 8, 32)
    )
