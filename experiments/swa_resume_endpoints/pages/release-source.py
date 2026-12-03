"""Compare actual SGLang component frees with an independent window-residency oracle."""

import json
import os
from pathlib import Path
import sys

os.environ["SGLANG_USE_CPU_ENGINE"] = "1"
folder = Path(__file__).resolve().parent
sys.path.insert(0, str(folder.parent))
import engine_helpers as h
from sglang.srt.disaggregation.kv_events import (
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
)
from sglang.srt.mem_cache.unified_cache.cache_action import FreeComponentDeviceSlot


class PhysicalPages:
    def __init__(self, cache):
        self.cache = cache
        self.paths = {}
        self.by_path = {}
        self.by_slot = {}
        self.slot_by_hash = {}
        self.released = set()
        self.touched = set()
        self.callbacks = 0
        self.unmapped = set()
        self.original = cache._apply_cache_action
        cache._apply_cache_action = self.action

    def action(self, action):
        if (
            isinstance(action, FreeComponentDeviceSlot)
            and action.component_type == h.ComponentType.SWA
        ):
            self.callbacks += 1
            for values in action.indices:
                flat = values.flatten().tolist()
                for offset in range(0, len(flat), h.page):
                    slots = flat[offset : offset + h.page]
                    assert len(slots) == h.page and slots == list(
                        range(slots[0], slots[0] + h.page)
                    )
                    physical = slots[0] // h.page
                    self.touched.add(physical)
                    if physical in self.by_slot:
                        self.released.add(self.by_slot[physical])
                    else:
                        self.unmapped.add(physical)
        self.original(action)

    def inserted(self, path):
        for e in self.cache.take_events():
            if not isinstance(e, BlockStored):
                continue
            prefix = (
                self.paths[e.parent_block_hash]
                if e.parent_block_hash is not None
                else ()
            )
            for i, key in enumerate(e.block_hashes):
                prefix = prefix + tuple(e.token_ids[i * h.page : (i + 1) * h.page])
                self.by_path[prefix] = key
                self.paths[key] = prefix
        length, node, _ = self.cache.tree_core.match_full_device_prefix(h.rad(path))
        assert length == len(path)
        slots = self.cache.path_device_indices(node).tolist()[:length]
        for end in range(h.page, length + 1, h.page):
            chunk = slots[end - h.page : end]
            assert (
                chunk == list(range(chunk[0], chunk[0] + h.page))
                and chunk[0] % h.page == 0
            )
            key = self.by_path[tuple(path[:end])]
            physical = chunk[0] // h.page
            previous = self.by_slot.setdefault(physical, key)
            assert previous == key
            self.slot_by_hash[key] = physical

    def remove_dense(self):
        gone = set()
        for event in self.cache.take_events():
            if isinstance(event, AllBlocksCleared):
                gone.update(self.paths)
                self.paths.clear()
                self.by_path.clear()
                self.by_slot.clear()
                self.slot_by_hash.clear()
            elif isinstance(event, BlockRemoved):
                for key in event.block_hashes:
                    gone.add(key)
                    self.by_path.pop(self.paths.pop(key))
                    slot = self.slot_by_hash.pop(key)
                    assert self.by_slot.pop(slot) == key
            else:
                raise AssertionError(type(event).__name__)
        return gone

    def snapshot(self):
        return {
            key
            for key, path in self.paths.items()
            if not self.cache.tree_core.swa_tombstone_ranges(
                h.rad(path),
                len(path) - h.page,
                len(path),
                component_type=h.ComponentType.SWA,
            )
        }

    def observe(self):
        self.released.clear()
        self.touched.clear()
        self.unmapped.clear()
        self.callbacks = 0


def case(window, branches, shared_length):
    h.window = window
    suffix = window + 32
    h.capacity = 8192 + 3 * shared_length + branches * suffix
    cache, alloc = h.create()
    probe = PhysicalPages(cache)
    root = list(range(1000, 1000 + shared_length))
    paths = [
        root + list(range(10000 + i * 4000, 10000 + i * 4000 + suffix))
        for i in range(branches)
    ]
    for path in paths:
        h.insert(cache, alloc, path)
        probe.inserted(path)
    before = probe.snapshot()
    locks = [
        cache.lock(
            cache.match_prefix(h.MatchPrefixParams(key=h.rad(p))).last_device_node
        )
        for p in paths
    ]
    probe.observe()
    freed = cache.evict(h.EvictParams(window_num_tokens={"swa": 128}))
    for lock in locks:
        cache.unlock(lock)
    after = probe.snapshot()
    assert not probe.unmapped
    assert probe.released == before - after, (
        len(probe.released),
        len(before - after),
        probe.callbacks,
    )
    assert (
        len(probe.touched)
        == len(probe.released)
        == freed.window_num_tokens_evicted["swa"] // h.page
    )
    count = len(probe.released)
    callbacks = probe.callbacks
    probe.observe()
    # Recompute a previously evicted window and establish a fresh cold branch.
    restored = root + list(range(800000, 800000 + suffix))
    h.insert(cache, alloc, restored)
    probe.inserted(restored)
    replenished = probe.snapshot()
    assert replenished - after
    return {
        "window": window,
        "branches": branches,
        "shared": shared_length,
        "initial_dense_pages": len(before),
        "component_callbacks": callbacks,
        "physical_pages_read_at_eviction": count,
        "oracle_removed": len(before - after),
        "full_tokens_evicted": freed.num_tokens_evicted,
        "window_tokens_evicted": freed.window_num_tokens_evicted["swa"],
        "restored_or_added_pages": len(replenished - after),
        "unmapped_frees": len(probe.unmapped),
    }


def reuse():
    h.window = 32
    h.capacity = 192
    cache, alloc = h.create()
    probe = PhysicalPages(cache)

    def fill(start):
        trunk = list(range(start, start + 64))
        branches = [
            trunk + list(range(start + offset, start + offset + 64))
            for offset in (100, 300)
        ]
        for path in branches:
            h.insert(cache, alloc, path)
            probe.inserted(path)
        return branches

    fill(1000)
    old_pages = dict(probe.by_slot)
    assert len(old_pages) == 12
    dropped = cache.evict(h.EvictParams(num_tokens=192))
    retired = probe.remove_dense()
    assert dropped.num_tokens_evicted == 192 and retired == set(old_pages.values())
    assert not probe.by_slot
    branches = fill(9000)
    assert probe.by_slot.keys() == old_pages.keys()
    new_hashes = set(probe.by_slot.values())
    assert not set(old_pages.values()).intersection(new_hashes)
    before = probe.snapshot()
    locks = [
        cache.lock(
            cache.match_prefix(h.MatchPrefixParams(key=h.rad(p))).last_device_node
        )
        for p in branches
    ]
    probe.observe()
    expired = cache.evict(h.EvictParams(window_num_tokens={"swa": 64}))
    for lock in locks:
        cache.unlock(lock)
    lost = before - probe.snapshot()
    assert probe.released == lost and not lost.intersection(retired)
    assert not probe.unmapped and expired.num_tokens_evicted == 0
    cache.reset()
    reset = probe.remove_dense()
    assert reset == new_hashes
    assert not probe.by_slot
    return {
        "reused_physical_slots": len(old_pages),
        "old_hashes_withdrawn": len(retired),
        "new_window_only_withdrawals": len(lost),
        "stale_old_hashes_reported": len(lost.intersection(retired)),
        "physical_slots_after_reset": len(probe.by_slot),
    }


values = [
    case(*x) for x in [(32, 2, 128), (128, 32, 128), (128, 4, 512), (1024, 4, 4096)]
]
recycled = reuse()
(folder / f"recycling-{h.backend}.json").write_text(
    json.dumps(recycled, indent=2) + "\n"
)
(folder / f"direct-{h.backend}.json").write_text(json.dumps(values, indent=2) + "\n")
print(values, flush=True)
