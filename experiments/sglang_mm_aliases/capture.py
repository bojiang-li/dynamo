"""Experimental request-local projection observations next to actual native event batches."""

import io
import json
from array import array
from pathlib import Path
from unittest.mock import Mock
from urllib.request import urlopen

import msgspec
import numpy as np
import torch
import xxhash
from PIL import Image
from sglang.srt.disaggregation.kv_events import (
    EventBatch,
    StorageMedium,
    namespaced_block_hash,
)
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.mem_cache import events
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.mem_cache.utils import hash_str_to_int64
from sglang.srt.multimodal.modality import Modality
from sglang.srt.sampling.sampling_params import SamplingParams

from alias_fixture import images, png, v1_namespace

root = Path(__file__).resolve().parent / "tape"
root.mkdir(parents=True, exist_ok=True)
page = 8


class Worker:
    def __init__(self, worker, tape, capable=True):
        self.worker = worker
        self.tape = tape
        self.capable = capable
        self.registry = events.MmRoutingLabels()
        events.MM_ROUTING_LABELS = self.registry
        allocator = Mock()
        allocator.device = torch.device("cpu")
        self.cache = RadixCache.create_simulated(
            mock_allocator=allocator,
            page_size=page,
            enable_kv_cache_events=True,
            dynamo_kv_event_format=True,
        )
        self.cache.take_events()
        self.nodes = {}
        self.host_nodes = {}

    def emit(self, name, observation=None, **details):
        physical = msgspec.msgpack.decode(
            msgspec.msgpack.encode(
                EventBatch(ts=len(self.tape), events=self.cache.take_events())
            )
        )[1]
        self.tape.append(
            {
                "step": name,
                "worker": self.worker,
                "capable": self.capable,
                "physical": physical,
                "observation": observation if self.capable else None,
                **details,
            }
        )

    @staticmethod
    def ancestors(node):
        nodes = []
        while node.parent is not None:
            nodes.append(node)
            node = node.parent
        return list(reversed(nodes))

    def native_ids(self, node):
        recorder = self.cache.kv_events
        return [
            namespaced_block_hash(
                hash_str_to_int64(digest), namespace_seed=recorder._namespace_seed(n)
            )
            for n in self.ancestors(node)
            for digest in recorder._node_event_hash_values(n)
        ]

    def request(
        self, name, media, user="tenant", trailing=(), tail=range(20, 28), insert=True
    ):
        events.MM_ROUTING_LABELS = self.registry
        tokens = list(range(10, 18))
        labels = []
        lookup = []
        items = []
        for asset in media:
            url = "http://127.0.0.1:18942/" + asset + ".png"
            val = f"{xxhash.xxh3_64_intdigest(url.encode()):016x}"
            with urlopen(url) as response:
                feature = torch.from_numpy(
                    np.asarray(
                        Image.open(io.BytesIO(response.read())).convert("RGB")
                    ).copy()
                )
            start = len(tokens)
            item = MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=feature,
                offsets=[(start, start + page - 1)],
                routing_label=val,
            )
            item.set_pad_value()
            tokens.extend(item.padding_sequence(page))
            labels.append(val)
            lookup.append((start, page, val))
            items.append(item)
        tokens.extend(tail)
        tokens.extend(trailing)
        scope = v1_namespace(user, labels)
        supplied = user if self.capable else scope
        req = Req(
            rid=name,
            origin_input_text=None,
            origin_input_ids=tokens,
            sampling_params=SamplingParams(),
            cache_salt=supplied,
        )
        req.extend_image_inputs(
            MultimodalInputs.from_processor_output(
                MultimodalProcessorOutput(mm_items=items)
            )
        )
        key = RadixKey.from_req(req, array("q", tokens))
        matched = self.cache.match_prefix(MatchPrefixParams(key=key)).device_prefix_len
        if insert:
            self.cache.insert(InsertParams(key=key, value=torch.arange(len(tokens))))
        after = self.cache.match_prefix(MatchPrefixParams(key=key))
        self.nodes[name] = after.last_device_node
        ids = self.native_ids(after.last_device_node)
        assert len(ids) * page == after.device_prefix_len
        # A proposed per-request attachment. Each supplied native ID came from an actual matching
        # radix node. Payload spans are page-local projections of this request's item offsets.
        pages = []
        for i, native in enumerate(ids):
            begin, end = i * page, (i + 1) * page
            spans = [
                (max(s, begin) - begin, min(s + n, end) - max(s, begin), v)
                for s, n, v in lookup
                if s < end and s + n > begin
            ]
            pages.append(
                {
                    "native": native,
                    "parent": ids[i - 1] if i else None,
                    "tokens": tokens[begin:end],
                    "spans": spans,
                }
            )
        obs = {
            "engine": req.cache_salt,
            "caller": user,
            "route": scope,
            "labels": labels,
            "pages": pages,
        }
        self.emit(
            name,
            obs,
            matched_before=matched,
            matched_after=after.device_prefix_len,
            query={
                "scope": scope,
                "labels": labels,
                "tail": list(tail) + list(trailing),
            },
        )

    def offload(self, name, origin):
        events.MM_ROUTING_LABELS = self.registry
        nodes = self.ancestors(self.nodes[origin])
        self.host_nodes[name] = nodes
        for node in nodes:
            self.cache.kv_events.record_store(node, medium=StorageMedium.CPU)
        self.emit(name)

    def drop_host(self, name, origin):
        events.MM_ROUTING_LABELS = self.registry
        for node in reversed(self.host_nodes[origin]):
            self.cache.kv_events.record_remove(node, medium=StorageMedium.CPU)
        self.emit(name)

    def evict(self, name):
        events.MM_ROUTING_LABELS = self.registry
        self.cache.evict(EvictParams(num_tokens=self.cache.evictable_size()))
        self.emit(name)

    def clear(self, name):
        events.MM_ROUTING_LABELS = self.registry
        self.cache.reset()
        self.emit(name)


tape = []
with images() as contents:
    w = Worker(42, tape)
    v = Worker(43, tape)
    w.request("a-cold", ["a"])
    w.request("b-warm", ["b"])
    w.request("b-idempotent", ["b"])
    w.request("b-extended", ["b"], trailing=range(40, 48))
    w.request("a-split", ["a"], tail=range(200, 208))
    w.request("a-b", ["a", "b"])
    w.request("b-a", ["b", "a"])
    w.request("a-c", ["a", "c"])
    w.request("c-a", ["c", "a"])
    w.request("different-tenant", ["b"], user="other")
    w.offload("host-after-request", "a-cold")
    v.request("worker2-a", ["a"])
    v.request("worker2-b", ["b"])
    contents["/b.png"] = png((20, 33, 44))
    w.request("changed-content-same-url", ["b"])
    w.request("updated-remote-b", ["b"])
    kept = w.nodes["changed-content-same-url"]
    w.cache.inc_lock_ref(kept)
    w.evict("remove-old-physical-variant")
    w.cache.dec_lock_ref(kept)
    w.evict("device-evict")
    w.drop_host("host-evict", "host-after-request")
    v.clear("worker2-clear")
    w.request("after-eviction-probe", ["a"], insert=False)
(root / "timeline.json").write_text(json.dumps(tape, indent=2) + "\n")
for row in tape:
    print(
        row["step"],
        row["worker"],
        row.get("matched_before"),
        row.get("matched_after"),
        len(row["physical"]),
        flush=True,
    )

mixed = []
with images() as contents:
    modern = Worker(42, mixed, capable=True)
    fallback = Worker(43, mixed, capable=False)
    modern.request("v2-a", ["a"])
    fallback.request("v1-a", ["a"])
    modern.request("v2-b", ["b"])
    fallback.request("v1-b", ["b"])
    modern.request("v2-b-repeat", ["b"])
    fallback.request("v1-b-repeat", ["b"])
    modern.clear("v2-cleared")
    fallback.clear("v1-cleared")
(root / "mixed-timeline.json").write_text(json.dumps(mixed, indent=2) + "\n")
