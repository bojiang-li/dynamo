"""Measure how many reusable endpoints a real shared-prefix SWA eviction changes."""

from pathlib import Path
import json
import time
import os

os.environ["SGLANG_USE_CPU_ENGINE"] = "1"
import msgspec
import engine_helpers as h
import producer as p

root = Path(__file__).resolve().parent
shared = list(range(1000, 1128))
results = []
for window in (32, 128):
    for branches in (2, 8, 32):
        h.window = window
        p.window = window
        suffix = window + 32
        h.capacity = 4096 + branches * suffix
        p.out = root / "profiles" / f"w{window}-b{branches}"
        p.out.mkdir(parents=True, exist_ok=True)
        cache, allocator = h.create()
        emit = p.EndpointProducer(cache, "a")
        emit.update("initial")
        paths = []
        for i in range(branches):
            path = shared + list(range(2000 + i * 1000, 2000 + i * 1000 + suffix))
            paths.append(path)
            h.insert(cache, allocator, path)
        before = emit.update("warm")
        locks = [
            cache.lock(
                cache.match_prefix(
                    h.MatchPrefixParams(key=h.rad(path))
                ).last_device_node
            )
            for path in paths
        ]
        expired = cache.evict(h.EvictParams(window_num_tokens={"swa": len(shared)}))
        start = time.monotonic_ns()
        after = emit.update("eviction")
        elapsed = (time.monotonic_ns() - start) / 1e6
        for lock in locks:
            cache.unlock(lock)
        wire = (p.out / "eviction-a-full.msgpack").read_bytes()
        assert not msgspec.msgpack.decode(
            (p.out / "eviction-a-dense.msgpack").read_bytes()
        )[1]
        lost = len(shared) // h.page + branches * (window // h.page - 1)
        assert expired.num_tokens_evicted == 0 and expired.window_num_tokens_evicted[
            "swa"
        ] == len(shared)
        assert after["endpoint_removes"] == lost and not after["endpoint_stores"]
        fork = paths[0][: len(shared) + window - h.page] + list(
            range(777777, 777777 + h.page)
        )
        recovered = paths[0][: len(shared) + window] + list(
            range(777777, 777777 + h.page)
        )
        assert (
            h.matched(cache, fork)["usable"] == 0
            and h.matched(cache, recovered)["usable"] == len(shared) + window
        )
        row = {
            "window_tokens": window,
            "branches": branches,
            "removed_swa_pages": len(shared) // h.page,
            "dense_events": after["dense_events"],
            "endpoints_before": before["confirmed"],
            "invalidated_endpoints": lost,
            "encoded_eviction_batch_bytes": len(wire),
            "reference_scanner_ms": round(elapsed, 3),
        }
        results.append(row)
        print(row, flush=True)
(root / "fanout-results.json").write_text(json.dumps(results, indent=2) + "\n")
