"""Measure real SWA/Full cache disagreement after a component-only eviction."""

import os

os.environ["SGLANG_USE_CPU_ENGINE"] = "1"
from array import array
import sys
import torch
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

backend = sys.argv[1]
policy = sys.argv[2] if len(sys.argv) > 2 else "paged"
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
            swa_branching_seqlen=previous.swa_branching_seqlen,
        )
    )


def matched(cache, tokens):
    result = cache.match_prefix(MatchPrefixParams(key=rad(tokens)))
    return {
        "usable": result.device_prefix_len,
        "full": result.full_kv_hit_length,
        "missing_window_boundary": result.swa_branching_seqlen,
    }


shared = list(range(1000, 1128))
a1 = shared + list(range(2000, 2096))
a2 = shared + list(range(3000, 3096))
b1 = shared[:96] + list(range(4000, 4080))
target = shared + list(range(6000, 6032))
