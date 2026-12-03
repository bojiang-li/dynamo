"""Independently check physical KV keys and sample full K/V bytes per worker."""
import argparse
import hashlib
import json
import struct

from mooncake.store import MooncakeDistributedStore

parser = argparse.ArgumentParser()
parser.add_argument("--base", type=int, required=True)
parser.add_argument("--node", required=True)
parser.add_argument("--master", default="127.0.0.1:35451")
parser.add_argument("--cases", type=int, default=5)
args = parser.parse_args()
store = MooncakeDistributedStore()
code = store.setup("127.0.0.1", "P2PHANDSHAKE", 0, 16 * 1024 * 1024, "tcp", "", args.master)
assert code == 0, code
for i in range(args.cases):
    start = args.base + i * 600
    previous = b""
    keys = []
    for page in range(8):
        first = start + page * 64
        previous = hashlib.sha256(previous + struct.pack("<64I", *range(first, first + 64))).digest()
        keys.extend(previous.hex() + "_0_" + kind for kind in ["k", "v"])
    found = list(store.batch_is_exist(keys))
    assert found == [1] * 16, (args.node, start, found)
    samples = []
    for slot in (0, 1, 8, 9):
        data = store.get(keys[slot])
        assert data, (args.node, start, slot)
        samples.append({"physical_key": keys[slot], "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    print(json.dumps({"node": args.node, "prompt_token_base": start, "key_presence": found, "samples": samples}), flush=True)
