"""Replay production KV publication from exact physical video tokens and namespaces."""
from array import array
import json
from pathlib import Path
import sys
from unittest.mock import Mock
import torch
import msgspec
from sglang.srt.disaggregation.kv_events import EventBatch
from sglang.srt.mem_cache import events
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.radix_cache import RadixCache,RadixKey

root=Path(__file__).resolve().parent
origin=root/"matched"
identities=json.loads((origin/"media-identities.json").read_text())["front"]
kind=sys.argv[1]

class MeasuredItem:
    def __init__(self,pads,label):
        self.pads=tuple(pads)
        self.routing_label=label
    def padding_values(self):
        return self.pads

def spans(e):
    return sorted({p[2] for block in e.get("mm_routing_spans",[]) or [] for p in block or []})

rows=[]
for worker,order in [("a",[(1,"matched-red"),(3,"matched-25")]),
                     ("b",[(1,"matched-duration"),(7,"matched-90k"),(9,"matched-seven")])]:
    events.MM_ROUTING_LABELS=events.MmRoutingLabels()
    events.enable_mm_routing_labels()
    alloc=Mock();alloc.device=torch.device("cpu")
    cache=RadixCache.create_simulated(mock_allocator=alloc,page_size=16,enable_kv_cache_events=True,dynamo_kv_event_format=True)
    cache.take_events()
    for seq,case in order:
        raw=msgspec.msgpack.decode((origin/"raw"/f"{worker}-{seq}.msgpack").read_bytes())[1]
        item=next(e for e in raw if spans(e))
        tokens=item["token_ids"]
        pads={t for t in tokens if t>2**32}
        assert len(pads)==4
        values=[MeasuredItem(pads,identities[case])]
        if kind=="fixed":
            events.register_mm_routing_labels(values,item["cache_salt"])
        else:
            events.register_mm_routing_labels(values)
        key=RadixKey(array("q",tokens),cache_salt=item["cache_salt"],request_cache_salt=item["request_cache_salt"])
        cache.insert(InsertParams(key=key,value=torch.arange(len(tokens))))
        encoded=msgspec.msgpack.encode(EventBatch(ts=0.,events=cache.take_events()))
        replayed=next(e for e in msgspec.msgpack.decode(encoded)[1] if spans(e))
        assert replayed["token_ids"]==tokens and replayed["cache_salt"]==item["cache_salt"]
        assert replayed["request_cache_salt"]==item["request_cache_salt"]
        assert replayed["block_hashes"]==item["block_hashes"],(worker,seq,"native physical hashes")
        result={"worker":worker,"case":case,"tokens":len(tokens),"same_native_block_hashes":True,
                "scope":item["request_cache_salt"],"gpu":spans(item),"replay":spans(replayed),"frontend":identities[case]}
        assert result["replay"]==([result["frontend"]] if kind=="fixed" else result["gpu"])
        rows.append(result)
(root/f"{kind}-exact.json").write_text(json.dumps(rows,indent=2)+"\n")
print([(r["worker"],r["case"],r["replay"]) for r in rows],flush=True)
