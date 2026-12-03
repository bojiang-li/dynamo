import json
from pathlib import Path

import msgspec
from compact import PhysicalHistory, pack_observation

root = Path(__file__).resolve().parent
fixtures = root.parent / "tape"
for name in ["timeline", "mixed-timeline"]:
    raw = json.loads((fixtures / (name + ".json")).read_text())
    history = PhysicalHistory()
    seen = 0
    full_bytes = compact_bytes = 0
    rebuilt = []
    for row in raw:
        worker = row["worker"]
        for event in row["physical"]:
            history.ingest(worker, event)
        view = row["observation"]
        if view is not None:
            wire = pack_observation(view)
            pages = history.reconstruct(worker, wire)
            assert pages == view["pages"], row["step"]
            seen += 1
            full_bytes += len(msgspec.msgpack.encode(view))
            compact_bytes += len(msgspec.msgpack.encode(wire))
            rebuilt.append(dict(row, observation=dict(view, pages=pages)))
        else:
            rebuilt.append(row)
    assert rebuilt == raw
    print(
        name,
        seen,
        full_bytes,
        compact_bytes,
        "exact wire projection across all steps",
        flush=True,
    )
