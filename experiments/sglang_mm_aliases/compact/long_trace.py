"""Measure wire and physical reconstruction costs using real published SGLang page histories."""

import gc
import json
import sys
import time
import tracemalloc
from array import array
from pathlib import Path
from unittest.mock import Mock

import msgspec
import torch
from compact import PhysicalHistory, pack_observation, positional_pages
from sglang.srt.disaggregation.kv_events import EventBatch, namespaced_block_hash
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.mem_cache import events
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.mem_cache.utils import hash_str_to_int64
from sglang.srt.multimodal.modality import Modality
from sglang.srt.sampling.sampling_params import SamplingParams

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent))
from alias_fixture import v1_namespace

out = root / "long-data"
out.mkdir(exist_ok=True)
page = 16


def digest_time(fn):
    samples = []
    value = None
    for _ in range(3):
        start = time.perf_counter_ns()
        value = fn()
        samples.append(time.perf_counter_ns() - start)
    return sorted(samples)[1] / 1e6, value


# Spans cross physical page boundaries, including text on both ends.
workloads = [
    (4096, [(3827, 85, 0)]),
    (16384, [(7995, 131, 0)]),
    (32768, [(6077, 97, 0), (24565, 97, 0)]),
    (131072, [(1031, 73, 0), (47119, 113, 1), (84517, 73, 0), (119997, 95, 2)]),
]
results = []
for size, segments in workloads:
    allocator = Mock()
    allocator.device = torch.device("cpu")
    events.MM_ROUTING_LABELS = events.MmRoutingLabels()
    cache = RadixCache.create_simulated(
        mock_allocator=allocator,
        page_size=page,
        enable_kv_cache_events=True,
        dynamo_kv_event_format=True,
    )
    cache.take_events()
    history = PhysicalHistory()
    case_dir = out / str(size)
    case_dir.mkdir(exist_ok=True)
    case = {"tokens": size, "size": page, "media_items": len(segments), "aliases": []}
    for alias, tag in [("a", 100), ("b", 200)]:
        ids = [1000 + (position * 37) % 51001 for position in range(size)]
        items = []
        labels = []
        runs = []
        for i, (start, length, identity) in enumerate(segments):
            value = f"{tag + i:016x}"
            item = MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=torch.full((3, 8, 8), identity + 7, dtype=torch.uint8),
                offsets=[(start, start + length - 1)],
                routing_label=value,
            )
            item.set_pad_value()
            ids[start : start + length] = item.padding_sequence(length)
            items.append(item)
            labels.append(value)
            runs.append((start, length, value))
        req = Req(
            rid=alias,
            origin_input_text=None,
            origin_input_ids=ids,
            sampling_params=SamplingParams(),
            cache_salt="long-context",
        )
        req.extend_image_inputs(
            MultimodalInputs.from_processor_output(
                MultimodalProcessorOutput(mm_items=items)
            )
        )
        key = RadixKey.from_req(req, array("q", ids))
        start = time.monotonic()
        before = cache.match_prefix(MatchPrefixParams(key=key)).device_prefix_len
        if alias == "a":
            cache.insert(InsertParams(key=key, value=torch.arange(size)))
        matched = cache.match_prefix(MatchPrefixParams(key=key))
        physical_ms = (time.monotonic() - start) * 1000
        assert matched.device_prefix_len == size and before == (
            0 if alias == "a" else size
        )
        physical_wire = msgspec.msgpack.encode(
            EventBatch(ts=0.0, events=cache.take_events())
        )
        if alias == "a":
            gc.collect()
            tracemalloc.start()
            frames = msgspec.msgpack.decode(physical_wire)[1]
            case["physical_store_frames"] = len(frames)
            case["physical_wire_bytes"] = len(physical_wire)
            for event in frames:
                history.ingest(42, event)
            del frames, event
            gc.collect()
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            case["python_raw_history_live_bytes"] = current
        else:
            assert not msgspec.msgpack.decode(physical_wire)[1]
        nodes = []
        node = matched.last_device_node
        while node.parent is not None:
            nodes.append(node)
            node = node.parent
        native = [
            namespaced_block_hash(
                hash_str_to_int64(h), namespace_seed=cache.kv_events._namespace_seed(n)
            )
            for n in reversed(nodes)
            for h in cache.kv_events._node_event_hash_values(n)
        ]
        assert len(native) == size // page
        scope = v1_namespace("long-context", labels)
        full = {"route": scope, "pages": positional_pages(native, ids, page, runs)}
        compact = pack_observation(full)
        # A positional full representation already omits per-field names, parent IDs and duplicate scope strings.
        full_binary = msgspec.msgpack.encode(
            [scope, [[p["native"], p["tokens"], p["spans"]] for p in full["pages"]]]
        )
        short_binary = msgspec.msgpack.encode(compact)
        compact_ms, reconstructed = digest_time(
            lambda: history.reconstruct(42, msgspec.msgpack.decode(short_binary))
        )
        full_ms, _ = digest_time(lambda: msgspec.msgpack.decode(full_binary))
        assert reconstructed == full["pages"]
        gone = native[len(native) // 2]
        saved = history.workers[42].pop(gone)
        assert history.reconstruct(42, compact) is None
        history.workers[42][gone] = saved
        wire = {
            "type": "BlockStored",
            "block_hashes": native,
            "parent_block_hash": None,
            "block_size": page,
            "lora_id": None,
            "medium": "GPU",
            "cache_salt": req.cache_salt,
            "request_cache_salt": scope,
            "mm_routing_spans": [p["spans"] for p in reconstructed],
        }
        wire["token_ids"] = [t for p in reconstructed for t in p["tokens"]]
        (case_dir / f"{alias}.msgpack").write_bytes(
            msgspec.msgpack.encode([0.0, [wire], 0])
        )
        query = {"scope": scope, "size": size, "runs": runs}
        (case_dir / f"{alias}-query.json").write_text(json.dumps(query) + "\n")
        case["aliases"].append(
            {
                "which": alias,
                "physical_match": before,
                "physical_work_ms": round(physical_ms, 3),
                "compact_wire_bytes": len(short_binary),
                "full_wire_bytes": len(full_binary),
                "compact_decode_and_reconstruct_ms": round(compact_ms, 3),
                "full_decode_ms": round(full_ms, 3),
                "missing_parent_projected": False,
            }
        )
    results.append(case)
    (out / "sizes.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(case), flush=True)
