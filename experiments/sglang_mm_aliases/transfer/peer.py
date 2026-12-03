"""Exchange registered CPU KV pages using NIXL/UCX and live native-ID selection."""

import base64
import hashlib
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import torch
from nixl._api import nixl_agent, nixl_agent_config


def tell(stage, **details):
    print("ALIAS_PEER " + json.dumps({"stage": stage, **details}), flush=True)


def command():
    line = sys.stdin.readline()
    if not line:
        raise EOFError("coordinator ended")
    return json.loads(line)


def b64(value):
    return base64.b64encode(value).decode()


def sha(tensor):
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


role = sys.argv[1]
root = Path("/kv-data")
agent = nixl_agent(
    "mm_alias_" + role,
    nixl_agent_config(
        enable_prog_thread=True, enable_listen_thread=False, backends=["UCX"]
    ),
)
registrations = {}
buffers = {}
descs = {}
pages = {}
if role == "prefill":
    evidence = json.loads((root / "kv.json").read_text())
    size = None
    for record in (evidence["cases"][0], evidence["cases"][2]):
        chosen = record["pages"][record["selected_page"]]
        n = str(chosen["native"])
        data = bytearray(
            (root / f"{record['name']}-{chosen['index']}.bin").read_bytes()
        )
        assert hashlib.sha256(data).hexdigest() == chosen["sha256"]
        buffers[n] = torch.frombuffer(data, dtype=torch.uint8)
        registrations[n] = agent.register_memory(
            buffers[n], mem_type="DRAM", backends=["UCX"]
        )
        assert registrations[n] is not None
        descs[n] = b64(
            agent.get_serialized_descs(
                agent.get_xfer_descs(buffers[n], mem_type="DRAM")
            )
        )
        pages[record["name"]] = chosen
        size = len(data)
    tell("metadata", agent=b64(agent.get_agent_metadata()), descs=descs, pages=pages)
else:
    size = int(sys.argv[2])
    buffer = torch.zeros(size, dtype=torch.uint8)
    registered = agent.register_memory(buffer, mem_type="DRAM", backends=["UCX"])
    assert registered is not None
    local = agent.get_xfer_descs(buffer, mem_type="DRAM")
    tell("metadata", agent=b64(agent.get_agent_metadata()))
peer = command()
remote = agent.add_remote_agent(base64.b64decode(peer["agent"]))
remote = remote.decode() if isinstance(remote, bytes) else remote
assert remote == "mm_alias_" + (
    "decode" if role == "prefill" else "prefill"
) and agent.check_remote_metadata(remote)
if role == "decode":
    descs = {
        n: agent.deserialize_descs(base64.b64decode(d))
        for n, d in peer["descs"].items()
    }
tell("ready", nixl=version("nixl"))
while True:
    op = command()
    if op["op"] == "close":
        break
    if role == "prefill":
        assert op["op"] == "evict"
        key = str(op["native"])
        agent.deregister_memory(registrations.pop(key))
        del buffers[key]
        tell("evicted", native=key)
        continue
    assert op["op"] == "read"
    buffer.fill_(17)
    before = sha(buffer)
    proof = op.get("proof")
    active = {str(n) for n in op["live"]}
    native = str(proof)
    if proof is None or native not in active or native not in descs:
        assert sha(buffer) == before
        tell("result", case=op["case"], status="no transfer", transfers=0, bytes=0)
        continue
    handle = agent.initialize_xfer(
        "READ", local, descs[native], remote, backends=["UCX"]
    )
    assert handle is not None
    try:
        status = agent.transfer(handle)
        until = time.monotonic() + 15
        while status not in ("ERR", "DONE") and time.monotonic() < until:
            time.sleep(0.002)
            status = agent.check_xfer_state(handle)
        assert status == "DONE", status
        digest = sha(buffer)
        assert digest == op["sha"] and digest != before
        tell(
            "result",
            case=op["case"],
            status="read verified",
            transfers=1,
            bytes=buffer.numel(),
            native=native,
            sha256=digest,
            backend=str(agent.query_xfer_backend(handle)),
        )
    finally:
        agent.release_xfer_handle(handle)
if role == "prefill":
    for reg in registrations.values():
        agent.deregister_memory(reg)
else:
    agent.deregister_memory(registered)
agent.remove_remote_agent(remote)
tell("closed")
