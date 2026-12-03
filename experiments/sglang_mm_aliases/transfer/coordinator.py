"""Drive two CPU peers; supply SSH aliases, a source fixture mount and a UCX rail."""

import argparse
import json
import shlex
import subprocess
import threading
from pathlib import Path
from queue import Queue

p = argparse.ArgumentParser()
p.add_argument("--source", required=True)
p.add_argument("--target", required=True)
p.add_argument("--ssh-config")
p.add_argument("--source-data", required=True)
p.add_argument("--device", required=True)
p.add_argument("--page-size-bytes", type=int, required=True)
p.add_argument("--image", required=True)
p.add_argument("--output", type=Path, required=True)
args = p.parse_args()
peer_code = Path(__file__).with_name("peer.py").read_text()
peers = {}
queues = {}
notes = {}


def reader(role, stream):
    for line in stream:
        if line.startswith("ALIAS_PEER "):
            queues[role].put(json.loads(line.split(" ", 1)[1]))
        else:
            notes[role].append(line.strip())
    queues[role].put(None)


def stage(role, expected):
    data = queues[role].get(timeout=45)
    if not data or data["stage"] != expected:
        raise RuntimeError((role, expected, notes[role][-5:]))
    return data


def send(role, payload):
    peers[role].stdin.write(json.dumps(payload) + "\n")
    peers[role].stdin.flush()


try:
    for role, host in [("prefill", args.source), ("decode", args.target)]:
        cmd = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6"]
        cmd += ["-F", args.ssh_config] if args.ssh_config else []
        job = [
            "docker",
            "run",
            "--rm",
            "--pull=never",
            "--runtime=runc",
            "--network=host",
            "-i",
            "--cpus=1",
            "--memory=1300m",
            "--ulimit=memlock=268435456:268435456",
            "--device=/dev/infiniband/uverbs0",
            "-e",
            "NVIDIA_VISIBLE_DEVICES=void",
            "-e",
            "CUDA_VISIBLE_DEVICES=",
            "-e",
            "OMP_NUM_THREADS=1",
            "-e",
            "UCX_TLS=rc",
            "-e",
            "UCX_NET_DEVICES=" + args.device,
            "-e",
            "UCX_LOG_LEVEL=info",
            "-e",
            "UCX_PROTO_INFO=y",
        ]
        if role == "prefill":
            job += ["-v", args.source_data + ":/kv-data:ro"]
        job += [
            "--entrypoint",
            "timeout",
            args.image,
            "90s",
            "python",
            "-u",
            "-c",
            peer_code,
            role,
            str(args.page_size_bytes),
        ]
        queues[role] = Queue()
        notes[role] = []
        proc = subprocess.Popen(
            cmd + [host, shlex.join(job)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        peers[role] = proc
        threading.Thread(target=reader, args=(role, proc.stdout), daemon=True).start()
    src = stage("prefill", "metadata")
    dst = stage("decode", "metadata")
    send("prefill", dst)
    send("decode", src)
    versions = [stage(role, "ready")["nixl"] for role in ("prefill", "decode")]
    assert versions[0] == versions[1]
    old = src["pages"]["a"]
    new = src["pages"]["updated-b"]
    assert (
        old["bytes"] == new["bytes"] == args.page_size_bytes
        and old["sha256"] != new["sha256"]
        and old["native"] != new["native"]
    )
    outcomes = []

    def attempt(name, record, live, ok):
        send(
            "decode",
            {
                "op": "read",
                "case": name,
                "proof": None if record is None else record["native"],
                "sha": None if record is None else record["sha256"],
                "live": [p["native"] for p in live],
            },
        )
        result = stage("decode", "result")
        assert result["transfers"] == int(ok)
        outcomes.append(result)

    attempt("same bytes under second URL", old, [old], True)
    attempt("new pixels while only old page is live", new, [old], False)
    attempt("two physical variants with only routing label", None, [old, new], False)
    send("prefill", {"op": "evict", "native": old["native"]})
    assert stage("prefill", "evicted")["native"] == str(old["native"])
    attempt("old generation after physical deregistration", old, [new], False)
    attempt("updated pixels with live native identity", new, [new], True)
    send("prefill", {"op": "evict", "native": new["native"]})
    stage("prefill", "evicted")
    attempt("source has cleared all pages", new, [], False)
    for role in peers:
        send(role, {"op": "close"})
    for role in peers:
        stage(role, "closed")
        assert peers[role].wait(timeout=15) == 0
    transport = {
        role: any("rc_mlx5/" + args.device in l for l in lines)
        for role, lines in notes.items()
    }
    assert all(transport.values()), transport
    receipt = {
        "nixl": versions[0],
        "transport": "UCX RC",
        "both_peers_confirm_transport": transport,
        "outcomes": outcomes,
    }
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)
finally:
    for proc in peers.values():
        if not proc.stdin.closed:
            proc.stdin.close()
    for proc in peers.values():
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.terminate()
