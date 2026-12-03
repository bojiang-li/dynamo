"""Reconstruct request-local routing views from a physical tail and request media ranges."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass


@dataclass(slots=True)
class NativePage:
    parent: int | None
    engine: str | None
    tokens: tuple[int, ...]
    tiers: set[str]


class PhysicalHistory:
    def __init__(self):
        self.workers = defaultdict(dict)

    def ingest(self, worker, event):
        pages = self.workers[worker]
        kind = event["type"]
        if kind == "AllBlocksCleared":
            pages.clear()
            return
        tier = event.get("medium") or "GPU"
        if kind == "BlockRemoved":
            for key in event["block_hashes"]:
                page = pages.get(key)
                if page is not None:
                    page.tiers.discard(tier)
                    if not page.tiers:
                        del pages[key]
            return
        assert kind == "BlockStored"
        size = event["block_size"]
        parent = event.get("parent_block_hash")
        for i, key in enumerate(event["block_hashes"]):
            tokens = tuple(event["token_ids"][i * size : (i + 1) * size])
            found = pages.get(key)
            if found is None:
                pages[key] = NativePage(parent, event.get("cache_salt"), tokens, {tier})
            else:
                assert (found.parent, found.engine, found.tokens) == (
                    parent,
                    event.get("cache_salt"),
                    tokens,
                )
                found.tiers.add(tier)
            parent = key

    def reconstruct(self, worker, compact):
        route, last, count, runs = compact
        if count == 0:
            return []
        current = last
        found = self.workers.get(worker, {})
        pages = []
        for _ in range(count):
            page = found.get(current)
            if page is None:
                return None
            pages.append((current, page))
            current = page.parent
        if current is not None:
            return None
        pages.reverse()
        result = []
        offset = 0
        run_index = 0
        for key, native in pages:
            end = offset + len(native.tokens)
            while (
                run_index < len(runs)
                and runs[run_index][0] + runs[run_index][1] <= offset
            ):
                run_index += 1
            spans = []
            i = run_index
            while i < len(runs) and runs[i][0] < end:
                start, length, value = runs[i]
                head = max(start, offset)
                spans.append([head - offset, min(start + length, end) - head, value])
                i += 1
            result.append(
                {
                    "native": key,
                    "parent": native.parent,
                    "tokens": list(native.tokens),
                    "spans": spans,
                }
            )
            offset = end
        return result


def sparse_ranges(pages):
    ranges = []
    offset = 0
    for page in pages:
        for start, length, tag in page["spans"]:
            begin = offset + start
            if (
                ranges
                and ranges[-1][0] + ranges[-1][1] == begin
                and ranges[-1][2] == tag
            ):
                ranges[-1][1] += length
            else:
                ranges.append([begin, length, tag])
        offset += len(page["tokens"])
    return ranges


def pack_observation(full):
    pages = full["pages"]
    return [
        full["route"],
        pages[-1]["native"] if pages else None,
        len(pages),
        sparse_ranges(pages),
    ]


def positional_pages(ids, tokens, size, ranges):
    pages = []
    for i, id_ in enumerate(ids):
        begin = i * size
        end = begin + size
        spans = [
            [max(start, begin) - begin, min(start + n, end) - max(start, begin), label]
            for start, n, label in ranges
            if start < end and start + n > begin
        ]
        pages.append(
            {
                "native": id_,
                "parent": ids[i - 1] if i else None,
                "tokens": tokens[begin:end],
                "spans": spans,
            }
        )
    return pages
