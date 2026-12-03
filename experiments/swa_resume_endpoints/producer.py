"""Proof-of-concept producer for explicitly negotiated SGLang SWA resume endpoints."""

import json
import os

os.environ["SGLANG_USE_CPU_ENGINE"] = "1"
from pathlib import Path
import msgspec
from sglang.srt.disaggregation.kv_events import (
    BlockRemoved,
    BlockStored,
    AllBlocksCleared,
    EventBatch,
)
from engine_helpers import (
    ComponentType,
    EvictParams,
    MatchPrefixParams,
    create,
    insert,
    matched,
    rad,
    shared,
    a1,
    a2,
    b1,
    target,
    page,
    window,
    backend,
)


class EndpointStore(BlockStored, tag="BlockStored", kw_only=True):
    group_idx: int
    kv_cache_spec_kind: str


class EndpointRemove(BlockRemoved, tag="BlockRemoved", kw_only=True):
    group_idx: int
    kv_cache_spec_kind: str


out = Path(__file__).resolve().parent / ("captures-" + backend)
out.mkdir(exist_ok=True)


class EndpointProducer:
    def __init__(self, cache, name):
        self.cache = cache
        self.name = name
        self.paths = {}
        self.confirmed = set()

    def update(self, stage):
        dense = self.cache.take_events()
        for event in dense:
            if isinstance(event, AllBlocksCleared):
                self.paths.clear()
                self.confirmed.clear()
            if isinstance(event, BlockRemoved):
                for h in event.block_hashes:
                    self.paths.pop(h, None)
            if isinstance(event, BlockStored):
                prefix = (
                    self.paths[event.parent_block_hash]
                    if event.parent_block_hash is not None
                    else ()
                )
                assert len(event.token_ids) == len(event.block_hashes) * page
                for index, h in enumerate(event.block_hashes):
                    prefix = prefix + tuple(
                        event.token_ids[index * page : (index + 1) * page]
                    )
                    self.paths[h] = prefix
        eligible = set()
        for h, path in self.paths.items():
            end = len(path)
            holes = self.cache.tree_core.swa_tombstone_ranges(
                rad(path), max(0, end - window), end, component_type=ComponentType.SWA
            )
            if not holes:
                eligible.add(h)
        additions = sorted(eligible - self.confirmed)
        removals = sorted(self.confirmed - eligible)
        changes = []
        if removals:
            changes.append(
                EndpointRemove(
                    block_hashes=removals,
                    medium="GPU",
                    group_idx=1,
                    kv_cache_spec_kind="swa_resume_endpoint",
                )
            )
        if additions:
            changes.append(
                EndpointStore(
                    block_hashes=additions,
                    parent_block_hash=None,
                    token_ids=[],
                    block_size=page,
                    lora_id=None,
                    medium="GPU",
                    group_idx=1,
                    kv_cache_spec_kind="swa_resume_endpoint",
                )
            )
        self.confirmed = eligible
        complete = []
        if eligible:
            complete.append(
                EndpointStore(
                    block_hashes=sorted(eligible),
                    parent_block_hash=None,
                    token_ids=[],
                    block_size=page,
                    lora_id=None,
                    medium="GPU",
                    group_idx=1,
                    kv_cache_spec_kind="swa_resume_endpoint",
                )
            )
        (out / f"{stage}-{self.name}-snapshot.msgpack").write_bytes(
            msgspec.msgpack.encode(EventBatch(ts=1.0, events=complete))
        )
        (out / f"{stage}-{self.name}-dense.msgpack").write_bytes(
            msgspec.msgpack.encode(EventBatch(ts=1.0, events=dense))
        )
        (out / f"{stage}-{self.name}-full.msgpack").write_bytes(
            msgspec.msgpack.encode(EventBatch(ts=1.0, events=[*dense, *changes]))
        )
        return {
            "dense_events": len(dense),
            "endpoint_stores": len(additions),
            "endpoint_removes": len(removals),
            "confirmed": len(eligible),
        }


def main():
    a, ap = create()
    b, bp = create()
    pa, pb = EndpointProducer(a, "a"), EndpointProducer(b, "b")
    queries = {
        "fork": target,
        "a-leaf": a1,
        "b-leaf": b1,
        "cold": list(range(600, 660)),
    }
    for end in range(page, len(a1) + 1, page):
        queries["boundary-" + str(end)] = a1[:end] + list(range(9000, 9000 + page))
    rows = []

    def capture(stage):
        sigs = {"a": pa.update(stage), "b": pb.update(stage)}
        results = {
            q: {"a": matched(a, path), "b": matched(b, path)}
            for q, path in queries.items()
        }
        rows.append({"stage": stage, "signals": sigs, "queries": results})
        print(stage, sigs, "fork", results["fork"], flush=True)

    capture("empty")
    insert(a, ap, a1)
    insert(a, ap, a2)
    insert(b, bp, b1)
    capture("warm")
    locks = [
        a.lock(a.match_prefix(MatchPrefixParams(key=rad(path))).last_device_node)
        for path in (a1, a2)
    ]
    a.evict(EvictParams(window_num_tokens={"swa": len(shared)}))
    for lock in locks:
        a.unlock(lock)
    capture("evicted")
    insert(a, ap, target)
    capture("restored")
    a.reset()
    capture("clear-a")
    insert(a, ap, a1)
    capture("rebuilt-a")
    assert (
        rows[2]["queries"]["fork"]["a"]["usable"] == 0
        and rows[2]["queries"]["fork"]["b"]["usable"] == 96
    )
    assert rows[3]["queries"]["fork"]["a"]["usable"] >= 128
    (out / "expected.json").write_text(
        json.dumps({"queries": queries, "stages": rows}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
