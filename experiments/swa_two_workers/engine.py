"""Measure real SWA/Full cache disagreement after a component-only eviction."""

import os

os.environ["SGLANG_USE_CPU_ENGINE"] = "1"
from array import array
from pathlib import Path
import json
import sys
import torch
import msgspec
from sglang.srt.disaggregation.kv_events import EventBatch
from sglang.srt.environ import envs
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.tree_slots import tree_slots_of

destination = Path(__file__).resolve().parent
backend = sys.argv[1]
policy = sys.argv[2] if len(sys.argv) > 2 else "paged"
out = destination / (backend + "-" + policy)
out.mkdir(exist_ok=True)
page = 16
window = 32
capacity = 2048
assert not torch.cuda.is_available()
set_global_server_args_for_scheduler(
    ServerArgs(model_path="dummy", device="cpu", page_size=page)
)


def create():
    req = ReqToTokenPool(size=8, row_width=512, device="cpu", enable_memory_saver=False)
    pool = SWAKVPool(
        size=capacity,
        size_swa=capacity,
        page_size=page,
        dtype=torch.bfloat16,
        head_num=1,
        head_dim=8,
        swa_attention_layer_ids=[0],
        full_attention_layer_ids=[1],
        device="cpu",
    )
    if policy == "ring":
        pool.swa_req_ring_size = window
    if policy == "request_window":
        pool.request_window = object()
    alloc = SWATokenToKVPoolAllocator(
        size=capacity,
        size_swa=capacity,
        page_size=page,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=pool,
        need_sort=False,
        req_to_token_pool=req,
    )
    with envs.SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND.override(backend):
        cache = UnifiedRadixCache(
            params=CacheInitParams(
                req_to_token_pool=req,
                token_to_kv_pool_allocator=alloc,
                page_size=page,
                disable=False,
                sliding_window_size=window,
                swa_gates_prefix_match=policy == "paged",
                tree_slots=tree_slots_of(
                    (ComponentType.FULL, ComponentType.SWA), window=window
                ),
                enable_kv_cache_events=True,
                dynamo_kv_event_format=True,
            )
        )
    return cache, alloc


def rad(tokens):
    return RadixKey(array("q", tokens))


def insert(cache, alloc, tokens):
    previous = cache.match_prefix(MatchPrefixParams(key=rad(tokens)))
    prefix_length = previous.device_prefix_len
    prefix = (
        cache.path_device_indices(previous.last_device_node)[:prefix_length]
        if prefix_length
        else torch.empty(0, dtype=torch.int64)
    )
    prefix_lens = torch.tensor([prefix_length], dtype=torch.int64)
    seq_lens = torch.tensor([len(tokens)], dtype=torch.int64)
    last_loc = prefix[-1:] if prefix_length else torch.tensor([-1], dtype=torch.int64)
    suffix = alloc.alloc_extend(
        prefix_lens,
        prefix_lens,
        seq_lens,
        seq_lens,
        last_loc,
        len(tokens) - prefix_length,
    )
    assert suffix is not None
    return cache.insert(
        InsertParams(
            key=rad(tokens),
            value=torch.cat((prefix, suffix)),
            prev_prefix_len=prefix_length,
        )
    )


def matched(cache, tokens):
    result = cache.match_prefix(MatchPrefixParams(key=rad(tokens)))
    return {
        "usable": result.device_prefix_len,
        "full": result.full_kv_hit_length,
        "missing_window_boundary": result.swa_branching_seqlen,
    }


def events(cache, name):
    batch = cache.take_events()
    (out / (name + ".msgpack")).write_bytes(
        msgspec.msgpack.encode(EventBatch(ts=1.0, events=batch))
    )
    return [type(event).__name__ for event in batch]


def pool_status(cache, alloc):
    return {
        "full_evictable": cache.full_evictable_size(),
        "window_evictable": cache.window_evictable_size("swa"),
        "full_available": alloc.full_available_size(),
        "window_available": alloc.swa_available_size(),
    }


shared = list(range(1000, 1128))
a1 = shared + list(range(2000, 2096))
a2 = shared + list(range(3000, 3096))
b1 = shared[:96] + list(range(4000, 4080))
target = shared + list(range(6000, 6032))
queries = {"fork": target, "a_leaf": a1, "b_leaf": b1, "fresh": list(range(8000, 8080))}
a, ap = create()
b, bp = create()
events(a, "a-init")
events(b, "b-init")
insert(a, ap, a1)
insert(a, ap, a2)
insert(b, bp, b1)


def score():
    return {
        name: {"a": matched(a, tokens), "b": matched(b, tokens)}
        for name, tokens in queries.items()
    }


report = {
    "backend": backend,
    "window": window,
    "page": page,
    "policy": policy,
    "queries": queries,
    "warm_events": {"a": events(a, "a-warm"), "b": events(b, "b-warm")},
    "warm": score(),
}
print("warm", report["warm"], flush=True)
locks = [
    a.lock(a.match_prefix(MatchPrefixParams(key=rad(path))).last_device_node)
    for path in (a1, a2)
]
report["before_pool"] = pool_status(a, ap)
assert report["before_pool"]["full_available"] == capacity - (
    len(a1) + len(a2) - len(shared)
)
eviction = a.evict(EvictParams(window_num_tokens={"swa": len(shared)}))
report["eviction"] = dict(vars(eviction))
report["after_pool"] = pool_status(a, ap)
assert report["after_pool"]["full_available"] == report["before_pool"]["full_available"]
assert report["after_pool"]["window_available"] - report["before_pool"][
    "window_available"
] == len(shared)
report["change_events"] = {"a": events(a, "a-evicted"), "b": events(b, "b-unchanged")}
report["after"] = score()
for lock in locks:
    a.unlock(lock)
print(
    "eviction",
    report["before_pool"],
    report["eviction"],
    report["after_pool"],
    report["change_events"],
    flush=True,
)
print("after", report["after"], flush=True)
(out / "engine.json").write_text(json.dumps(report, indent=2) + "\n")
