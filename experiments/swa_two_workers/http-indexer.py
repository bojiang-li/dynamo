"""Send genuine SWA-tree events to single-threaded and concurrent Dynamo services."""

from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import msgspec
from sglang.srt.disaggregation.kv_events import EventBatch, ZmqEventPublisher

root = Path(__file__).resolve().parent
captures = [Path(x) for x in sys.argv[1:]]
indexers = {1: 32971, 4: 32974}


def call(port, route, data=None):
    req = Request(
        f"http://127.0.0.1:{port}/{route}",
        data=json.dumps(data).encode() if data is not None else None,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(req, timeout=4) as response:
            payload = response.read()
            return (
                json.loads(payload)
                if payload.startswith((b"[", b"{"))
                else payload.decode()
            )
    except HTTPError as error:
        raise RuntimeError((route, error.code, error.read())) from error


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


class Source:
    def __init__(self, worker, number, group):
        self.worker = worker
        self.group = group
        self.endpoint = f"tcp://127.0.0.1:{number}"
        self.replay = f"tcp://127.0.0.1:{number + 1}"
        self.pub = ZmqEventPublisher(
            attn_dp_rank=0,
            endpoint=self.endpoint,
            replay_endpoint=self.replay,
            topic="kv-events",
            buffer_steps=24,
            bind=True,
        )

    def register(self):
        for port in indexers.values():
            call(
                port,
                "register",
                {
                    "model_name": "swa-model",
                    "routing_group": self.group,
                    "instance_id": self.worker,
                    "dp_rank": 0,
                    "endpoint": self.endpoint,
                    "replay_endpoint": self.replay,
                    "block_size": 16,
                    "idempotent_stores": True,
                },
            )

    def send(self, folder, name):
        batch = msgspec.msgpack.decode(
            (folder / (name + ".msgpack")).read_bytes(), type=EventBatch
        )
        self.pub.publish(batch)

    def close(self):
        self.pub.shutdown()


def query(port, group, tokens):
    data = call(
        port,
        "query",
        {"model_name": "swa-model", "routing_group": group, "token_ids": tokens},
    )
    return [data["instances"].get(str(worker), {}).get("gpu", 0) for worker in (41, 42)]


def probe(folder, engine, group, stage):
    deadline = time.monotonic() + 10
    observed = {}
    while time.monotonic() < deadline:
        observed = {
            str(threads): {
                name: query(port, group, path)
                for name, path in engine["queries"].items()
            }
            for threads, port in indexers.items()
        }
        expected = {
            name: [entry["a"]["full"], entry["b"]["full"]]
            for name, entry in engine[stage].items()
        }
        if all(scores == expected for scores in observed.values()):
            break
        time.sleep(0.05)
    else:
        raise AssertionError((stage, observed, expected))
    print(folder.name, stage, observed, flush=True)
    return {"native_indexers": observed, "engine": engine[stage]}


with ExitStack() as cleanup:
    for threads, port in indexers.items():
        log = cleanup.enter_context((root / f"indexer-{threads}.log").open("w"))
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "dynamo.indexer",
                "--port",
                str(port),
                "--threads",
                str(threads),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        cleanup.callback(stop, proc)
        until = time.monotonic() + 20
        while time.monotonic() < until:
            assert proc.poll() is None
            try:
                call(port, "health")
                break
            except URLError:
                time.sleep(0.1)
        else:
            raise TimeoutError("indexer readiness")
    for index, folder in enumerate(captures):
        if not folder.is_absolute():
            folder = root / folder
        engine = json.loads((folder / "engine.json").read_text())
        group = folder.name
        a = Source(41, 32800 + index * 10, group)
        b = Source(42, 32804 + index * 10, group)
        cleanup.callback(a.close)
        cleanup.callback(b.close)
        a.register()
        b.register()
        time.sleep(0.4)
        a.send(folder, "a-init")
        b.send(folder, "b-init")
        a.send(folder, "a-warm")
        b.send(folder, "b-warm")
        data = {"warm": probe(folder, engine, group, "warm")}
        a.send(folder, "a-evicted")
        b.send(folder, "b-unchanged")
        data["after"] = probe(folder, engine, group, "after")
        (folder / "router.json").write_text(json.dumps(data, indent=2) + "\n")
        for port in indexers.values():
            for source in (a, b):
                call(
                    port,
                    "unregister",
                    {
                        "model_name": "swa-model",
                        "routing_group": group,
                        "instance_id": source.worker,
                        "dp_rank": 0,
                    },
                )
