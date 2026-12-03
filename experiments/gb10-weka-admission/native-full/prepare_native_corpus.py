"""Select complete, previously unmeasured held-out episodes for native 128K replay."""
import csv
import hashlib
import json
from pathlib import Path

job=Path(__file__).resolve().parent
episodes=(24,159,234)
target=job/"full-corpus"
target.mkdir(exist_ok=True)
rows=list(csv.DictReader((job/"prepared/requests.tsv").open(), delimiter="\t"))
stats={}
with (job/"traces.jsonl").open("rb") as src:
    digest=hashlib.sha256()
    for i,raw in enumerate(src,1):
        digest.update(raw)
        if i not in episodes:
            continue
        record=json.loads(raw)
        assert record["hash_id_scope"]=="local" and record["block_size"]==64
        measured=[r for r in rows if int(r["episode"])==i]
        assert all(r["fold"]=="held_out" for r in measured)
        maximum=max(int(r["input_tokens"])+int(r["output_tokens"]) for r in measured)
        assert maximum<=131072
        (target/f"episode-{i:03}.json").write_bytes(raw)
        stats[i]={"n":len(measured),"sessions":len({r["session"] for r in measured}),
                  "input_tokens":sum(int(r["input_tokens"]) for r in measured),
                  "output_tokens":sum(int(r["output_tokens"]) for r in measured),
                  "max_total_tokens":maximum,"sha256":hashlib.sha256(raw).hexdigest()}
assert digest.hexdigest()=="954157040cbae47fef3bec70532bdb3406c75ed894e207e502461d70fa06639c"
(job/"full-corpus.json").write_text(json.dumps(stats,indent=2)+"\n")
print(json.dumps(stats),flush=True)
