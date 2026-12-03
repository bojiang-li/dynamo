"""Reference lifecycle for scoped request-local aliases. No SGLang/Dynamo wire contract is assumed."""

import copy
import json
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parent / "tape"
rows = json.loads((root / "timeline.json").read_text())
queries = {r["step"]: r["query"] for r in rows if r.get("query")}


# Preserve native references by owner and tier. Stored projections are used on later lower-tier
# notifications, including when no originating request object exists anymore.
class Registry:
    def __init__(self, max_native=128, max_alias=256, enabled=True):
        self.max_native = max_native
        self.max_alias = max_alias
        self.enabled = enabled
        self.owners = {}
        self.cursors = {}
        self.gaps = set()
        self.actions = []
        self.stats = Counter()

    def snapshot(self):
        return json.dumps(
            {
                "v": 1,
                "native": self.max_native,
                "alias": self.max_alias,
                "enabled": self.enabled,
                "owners": self.owners,
                "cursors": self.cursors,
                "gaps": sorted(self.gaps),
            }
        )

    @classmethod
    def restore(cls, raw):
        x = json.loads(raw)
        assert x["v"] == 1
        o = cls(x["native"], x["alias"], x["enabled"])
        o.owners = x["owners"]
        o.cursors = x["cursors"]
        o.gaps = set(x["gaps"])
        return o

    def count(self):
        return sum(len(p) for p in self.owners.values()), sum(
            len(b["aliases"]) for p in self.owners.values() for b in p.values()
        )

    def mark(self, who, route, block, tier, raw):
        self.actions.append({"worker": int(who), "route": route, "wire": raw})

    def emit_store(self, who, n, tier, route):
        physics = self.owners[who]
        block = physics[n]
        view = block["aliases"][route]
        if tier not in block["tiers"] or tier in view["published"]:
            return
        parent = view["page"]["parent"]
        if parent is not None:
            prev = physics.get(str(parent), {}).get("aliases", {}).get(route)
            if prev is None or tier not in prev["published"]:
                self.stats["unavailable_parent"] += 1
                return
        page = view["page"]
        wire = {
            "type": "BlockStored",
            "block_hashes": [int(n)],
            "parent_block_hash": parent,
            "token_ids": page["tokens"],
            "block_size": 8,
            "lora_id": None,
            "medium": tier,
            "cache_salt": view["engine"],
            "request_cache_salt": route,
        }
        if page["spans"]:
            wire["mm_routing_spans"] = [page["spans"]]
        self.mark(who, route, block, tier, wire)
        view["published"].append(tier)

    def drop(self, who, n, tier):
        physics = self.owners[who]
        block = physics.get(n)
        if block is None or tier not in block["tiers"]:
            return
        for route, entry in block["aliases"].items():
            if tier in entry["published"]:
                self.mark(
                    who,
                    route,
                    block,
                    tier,
                    {"type": "BlockRemoved", "block_hashes": [int(n)], "medium": tier},
                )
                entry["published"].remove(tier)
        block["tiers"].remove(tier)
        if not block["tiers"]:
            del physics[n]

    def clear(self, who):
        scope = self.owners.get(who, {})
        routes = {route for block in scope.values() for route in block["aliases"]}
        for route in sorted(routes):
            self.actions.append(
                {
                    "worker": int(who),
                    "route": route,
                    "wire": {"type": "AllBlocksCleared"},
                }
            )
        self.owners[who] = {}

    def install(self, source, who):
        # Install one worker from an authoritative same-epoch checkpoint, preserving peers.
        # The transport sequence is part of the checkpoint. Stale snapshots cannot undo later removals.
        assert self.enabled == source.enabled
        if source.cursors[who] < self.cursors.get(who, 0):
            self.stats["stale_snapshot"] += 1
            return []
        self.actions = []
        self.clear(who)
        self.owners[who] = copy.deepcopy(source.owners[who])
        self.cursors[who] = source.cursors[who]
        self.gaps.discard(who)
        wanted = []
        for n, block in self.owners[who].items():
            for scope, view in block["aliases"].items():
                for tier in view["published"]:
                    wanted.append((n, tier, scope))
                view["published"] = []
        pending = wanted
        while pending:
            remain = []
            for n, tier, scope in pending:
                self.emit_store(who, n, tier, scope)
                if tier not in self.owners[who][n]["aliases"][scope]["published"]:
                    remain.append((n, tier, scope))
            assert len(remain) < len(pending), "snapshot has an orphaned native parent"
            pending = remain
        assert self.count()[0] <= self.max_native and self.count()[1] <= self.max_alias
        return self.actions

    def apply(self, row, cursor):
        self.actions = []
        who = str(row["worker"])
        last = self.cursors.get(who, 0)
        if cursor <= last:
            self.stats["duplicate"] += 1
            return []
        if cursor != last + 1:
            self.clear(who)
            self.gaps.add(who)
            self.stats["gap"] += 1
        self.cursors[who] = cursor
        if not self.enabled:
            return []
        if not row.get("capable", True):
            return [
                {"worker": int(who), "route": "legacy-v1", "wire": e}
                for e in row["physical"]
            ]
        physics = self.owners.setdefault(who, {})
        for event in row["physical"]:
            tag = event["type"]
            tier = event.get("medium") or "GPU"
            if tag == "AllBlocksCleared":
                self.clear(who)
                self.gaps.discard(who)
                physics = self.owners[who]
                continue
            if who in self.gaps:
                continue
            if tag == "BlockRemoved":
                start = len(self.actions)
                for native in event["block_hashes"]:
                    self.drop(who, str(native), tier)
                batches = {}
                for action in self.actions[start:]:
                    route = action["route"]
                    if route in batches:
                        batches[route]["wire"]["block_hashes"].extend(
                            action["wire"]["block_hashes"]
                        )
                    else:
                        batches[route] = action
                self.actions[start:] = batches.values()
                continue
            for native in event["block_hashes"]:
                n = str(native)
                assert tag == "BlockStored"
                if n not in physics:
                    if self.count()[0] >= self.max_native:
                        self.stats["native_full"] += 1
                        continue
                    physics[n] = {"tiers": [], "aliases": {}}
                item = physics[n]
                if tier not in item["tiers"]:
                    item["tiers"].append(tier)
                for route in item["aliases"]:
                    self.emit_store(who, n, tier, route)
        obs = row.get("observation")
        if obs and who not in self.gaps:
            for page in obs["pages"]:
                n = str(page["native"])
                route = obs["route"]
                block = physics.get(n)
                if not block:
                    self.stats["missing_physical"] += 1
                    break
                if route not in block["aliases"]:
                    if self.count()[1] >= self.max_alias:
                        self.stats["alias_full"] += 1
                        break
                    block["aliases"][route] = {
                        "engine": obs["engine"],
                        "page": page,
                        "published": [],
                    }
                else:
                    assert block["aliases"][route]["page"] == page
                for t in block["tiers"]:
                    self.emit_store(who, n, t, route)
        native, aliases = self.count()
        assert native <= self.max_native and aliases <= self.max_alias
        return self.actions


def execute(name, state, variant=None):
    cursors = Counter()
    result = []
    stats = Counter()
    snapshots = []
    for raw in rows:
        row = copy.deepcopy(raw)
        who = str(row["worker"])
        cursors[who] += 1
        if variant == "gap" and row["step"] == "b-idempotent":
            cursors[who] += 1
        actions = state.apply(row, cursors[who])
        scores = dict(state.stats)
        state.stats.clear()
        stats.update(scores)
        # An exact replay must be idempotent even for first-seen or removal events.
        assert state.apply(row, cursors[who]) == []
        state.stats.clear()
        snap = state.snapshot()
        decoded = Registry.restore(snap)
        assert decoded.snapshot() == snap
        if row["step"] in (
            "b-warm",
            "host-after-request",
            "changed-content-same-url",
            "remove-old-physical-variant",
            "device-evict",
        ):
            snapshots.append((row["step"], len(snap)))
        result.append(
            {
                "step": row["step"],
                "worker": row["worker"],
                "actions": actions,
                "registry": state.count(),
                "gaps": sorted(state.gaps),
            }
        )
        state = decoded
    assert state.count() == (0, 0), state.count()
    (root / f"{name}.json").write_text(
        json.dumps(
            {
                "queries": queries,
                "steps": result,
                "stats": stats,
                "checkpoint_bytes": snapshots,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        name,
        dict(stats),
        "actions",
        sum(len(x["actions"]) for x in result),
        "max registry",
        [max(x["registry"][i] for x in result) for i in (0, 1)],
        flush=True,
    )


execute("normal", Registry())
execute("bounded", Registry(max_native=5, max_alias=4))
execute("gap", Registry(), variant="gap")
execute("unsupported", Registry(enabled=False))

# Losing a genuine new native block forces only the affected source cold until a current peer
# snapshot covers the dropped sequence. Older checkpoints are rejected, even after eviction.
peer = Registry()
live = Registry()
cursors = Counter()
rr = []
old = None
for row in rows:
    who = str(row["worker"])
    cursors[who] += 1
    peer.apply(row, cursors[who])
    acts = []
    if row["step"] == "b-warm":
        old = Registry.restore(peer.snapshot())
    if row["step"] != "b-extended":
        acts = list(live.apply(row, cursors[who]))
    if row["step"] == "worker2-a":
        assert "42" in live.gaps and live.install(old, "42") == []
        acts += live.install(Registry.restore(peer.snapshot()), "42")
        assert live.owners == peer.owners and not live.gaps
    rr.append(
        {
            "step": row["step"],
            "worker": row["worker"],
            "actions": acts,
            "gaps": sorted(live.gaps),
        }
    )
    live = Registry.restore(live.snapshot())
assert live.count() == (0, 0)
(root / "recovered.json").write_text(
    json.dumps({"queries": queries, "steps": rr}, indent=2) + "\n"
)

mixed = json.loads((root / "mixed-timeline.json").read_text())
cx = Counter()
mx = Registry()
steps = []
for row in mixed:
    who = str(row["worker"])
    cx[who] += 1
    action = mx.apply(row, cx[who])
    steps.append({"step": row["step"], "worker": row["worker"], "actions": action})
(root / "mixed.json").write_text(
    json.dumps(
        {
            "queries": {row["step"]: row["query"] for row in mixed if row.get("query")},
            "steps": steps,
        },
        indent=2,
    )
    + "\n"
)
