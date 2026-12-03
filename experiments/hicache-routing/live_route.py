"""Observe the native router, SGLang engine events and Mooncake on two GPUs."""

import argparse
import asyncio
import hashlib
import json
import os
import struct
import tempfile
import time
import traceback
from importlib.metadata import version
from urllib.request import Request, urlopen

import msgpack
import zmq
import zmq.asyncio
from dynamo._core import (
    DistributedRuntime, KvEventPublisher, KvRouter, KvRouterConfig, ModelInput,
    ModelRuntimeConfig, ModelType, RoutingConstraints, WorkerType, register_model,
)


def emit(kind, **kwargs):
    print("RESULT " + json.dumps({"kind": kind, **kwargs}, sort_keys=True), flush=True)


def token_hash(tokens):
    return hashlib.sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()


def physical_keys(tokens):
    previous = b""
    keys = []
    for index in range(len(tokens) // 64):
        block = tokens[index * 64:(index + 1) * 64]
        previous = hashlib.sha256(previous + struct.pack("<64I", *block)).digest()
        keys.extend(f"{previous.hex()}_0_{part}" for part in ("k", "v"))
    return keys


def http(base, path, data):
    req = Request(base + "/" + path, data=json.dumps(data).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=150) as response:
        body = response.read()
        if response.headers.get_content_type() == "application/json":
            return json.loads(body)
        return body.decode()


async def call_engine(url, tokens):
    result = await asyncio.to_thread(http, url, "generate", {
        "input_ids": tokens, "sampling_params": {"max_new_tokens": 1, "temperature": 0},
        "stream": False,
    })
    meta = result["meta_info"]
    return {
        "engine_response_id": meta["id"], "prompt_tokens": meta["prompt_tokens"],
        "completion_tokens": meta["completion_tokens"], "cached_tokens": meta["cached_tokens"],
        "details": meta.get("cached_tokens_details"), "output_ids": result.get("output_ids"),
    }


async def run(args):
    model = args.model
    os.environ.update(DYN_FILE_KV=tempfile.mkdtemp(prefix="dynamo-route-"), DYN_EVENT_PLANE="zmq",
                      DYN_ROUTER_MIN_INITIAL_WORKERS="2", DYN_REQUEST_PLANE="tcp")
    loop = asyncio.get_running_loop()
    routers = []
    endpoints = []
    tasks = []
    relays = []
    monitors = []
    receipts = []
    native_blocks = {}
    event_counts = {}
    model_endpoint = "spark-hicache.worker.generate"
    workers = {}
    sources = {"A": (args.a_http, args.a_events), "B": (args.b_http, args.b_events)}

    async def monitor(label, endpoint):
        socket = zmq.asyncio.Context.instance().socket(zmq.SUB)
        socket.setsockopt(zmq.SUBSCRIBE, b"")
        socket.connect(endpoint)
        try:
            while True:
                frames = await socket.recv_multipart()
                body = msgpack.unpackb(frames[-1], raw=False, strict_map_key=False)
                sequence = int.from_bytes(frames[1], "big")
                event_counts[label] = event_counts.get(label, 0) + 1
                if label == "master":
                    raw = body[1] if isinstance(body, list) else body["events"]
                    for event in raw:
                        if isinstance(event, dict):
                            key = event.get("object_key")
                            if key:
                                native_blocks[key] = [event["event_type"], sequence]
                    if event_counts[label] == 1:
                        emit("moon_batch_sample", record=raw[:1], sequence=sequence)
                elif event_counts[label] <= 3:
                    # Native frames can contain many token IDs. Store a short sample
                    # and the hash of the full payload for wire-level diagnostics.
                    emit("engine_batch_sample", label=label, sequence=sequence,
                         data=str(body)[:320], sha256=hashlib.sha256(frames[-1]).hexdigest())
        finally:
            socket.close(linger=0)

    def bind_handler(label, url, worker_id):
        async def handle(req, context):
            tokens = req["token_ids"]
            result = await call_engine(url, tokens)
            receipt = {"label": label, "worker_id": worker_id, "dp_rank": 0,
                       "request_id": context.id(), "tokens_sha256": token_hash(tokens), **result}
            receipts.append(receipt)
            emit("ingress_receipt", **receipt)
            yield {"token_ids": result["output_ids"] or [], "finish_reason": "length",
                   "engine_data": {"cache_receipt": receipt}}
        return handle

    try:
        monitors.append(asyncio.create_task(monitor("master", args.master_events)))
        for label, (url, local_events) in sources.items():
            monitors.append(asyncio.create_task(monitor(label, local_events)))
            runtime = DistributedRuntime(loop, "file", "tcp")
            routers.append(runtime)
            endpoint = runtime.endpoint(model_endpoint)
            endpoints.append(endpoint)
            worker_id = endpoint.connection_id()
            workers[label] = worker_id
            cfg = ModelRuntimeConfig()
            cfg.kv_event_publishing_enabled = True
            cfg.data_parallel_size = 1
            cfg.context_length = 2048
            cfg.max_num_seqs = 16
            cfg.total_kv_blocks = 36
            cfg.taints = {label}
            cfg.set_engine_specific("sglang_hicache_mooncake", json.dumps({
                "backend": "mooncake", "tenant_id": "default", "page_size": 64,
                "tp_size": 1, "pp_size": 1, "is_mla_model": False, "is_eagle": False,
                "should_split_heads": False, "prefetch_threshold": 256,
                "kv_events_endpoint": args.master_events,
            }))
            await register_model(ModelInput.Tensor, ModelType.TensorBased, endpoint, model,
                                 worker_type=WorkerType.Aggregated, kv_cache_block_size=64,
                                 runtime_config=cfg,
                                 tensor_model_config={"name": model, "inputs": [], "outputs": []})
            relays.append(KvEventPublisher(endpoint, worker_id=worker_id, kv_block_size=64,
                                           dp_rank=0, enable_local_indexer=False,
                                           zmq_endpoint=local_events, zmq_topic="",
                                           idempotent_stores=True))
            tasks.append(asyncio.ensure_future(endpoint.serve_endpoint(bind_handler(label, url, worker_id))))
        runtime = DistributedRuntime(loop, "file", "tcp")
        routers.append(runtime)
        endpoint = runtime.endpoint(model_endpoint)
        client = await endpoint.client()
        await asyncio.wait_for(client.wait_for_instances(), 30)
        for _ in range(100):
            if set(client.instance_ids()) == set(workers.values()):
                break
            await asyncio.sleep(.1)
        assert set(client.instance_ids()) == set(workers.values()), (client.instance_ids(), workers)
        router = KvRouter(endpoint, 64, KvRouterConfig(
            use_kv_events=True, shared_cache_type="hicache", shared_cache_multiplier=.5,
            overlap_score_credit=1., router_temperature=0.))
        emit("registry", workers=workers, runtime_version=version("ai-dynamo-runtime"),
             shared_cache_multiplier=.5, overlap_score_credit=1., router_temperature=0., page=64)
        await asyncio.sleep(2)

        async def wait_scores(tokens, device, shared, phase):
            previous = None
            deadline = time.monotonic() + args.event_timeout
            while time.monotonic() < deadline:
                result = await router.get_overlap_scores(tokens, include_shared=True)
                seen = {row["worker_id"]: row["device_blocks"] for row in result["workers"]}
                if (seen == {workers[k]: n for k, n in device.items()}
                        and result["shared_cache"].get("enabled")
                        and result["shared_cache"]["total_hit_blocks"] == shared):
                    return result
                if previous != result:
                    emit("converging", phase=phase, raw=result, native_batch_counts=event_counts)
                    previous = result
                for monitor_task in monitors:
                    if monitor_task.done():
                        monitor_task.result()
                await asyncio.sleep(.25)
            raise RuntimeError(f"{phase} expected {device} / {shared}, last {previous}, "
                               f"wire batches {event_counts}, observed objects {len(native_blocks)}")

        for case_index, case in enumerate(args.cases.split(",")):
            prime = "B" if case.startswith("B_") else "A"
            other = "A" if prime == "B" else "B"
            crossover = case.endswith("crossover")
            mixed = case.endswith("mixed") or crossover
            base = args.token_base if args.same_prompt else args.token_base + case_index * 600
            tokens = list(range(base, base + 512)) + [101]
            keys = physical_keys(tokens)
            emit("starting", case=case, start_token=base)
            full_owner = other if mixed else prime
            reuse_shared = args.same_prompt and case_index > 0
            if reuse_shared:
                for url, _ in sources.values():
                    await asyncio.to_thread(http, url, "flush_cache?timeout=20", {})
                await wait_scores(tokens, {"A": 0, "B": 0}, 8, f"{case}/swap_on_same_prompt")
            else:
                await wait_scores(tokens, {"A": 0, "B": 0}, 0, f"{case}/start")
                prime_result = await call_engine(sources[full_owner][0], tokens)
                emit("prime", case=case, label=full_owner, **prime_result)
                await wait_scores(tokens, {full_owner: 8, ("B" if full_owner == "A" else "A"): 0},
                                  8, f"{case}/prime")
            device = {"A": 0, "B": 0}
            if case == "cold" or mixed:
                if not reuse_shared:
                    await asyncio.to_thread(http, sources[full_owner][0], "flush_cache?timeout=20", {})
                    await wait_scores(tokens, {"A": 0, "B": 0}, 8, f"{case}/flushed")
                if crossover:
                    short = await call_engine(sources[other][0], tokens[:321])
                    emit("short_prime", case=case, label=other, **short)
                    device[other] = 5
                if mixed:
                    short = await call_engine(sources[prime][0], tokens[:257])
                    emit("short_prime", case=case, label=prime, **short)
                    device[prime] = 4
            else:
                device[prime] = 8
            scores = await wait_scores(tokens, device, 8, f"{case}/routable")
            # Explicitly identify all 16 native master object creation events.
            objects = {key: native_blocks.get(key) for key in keys}
            loads = await router.get_potential_loads(tokens)
            idle_loads = await router.get_potential_loads([])
            if crossover:
                # Eligibility-only queries reveal each native scorer cost in its
                # trace line; neither query dispatches or updates load state.
                for label in sources:
                    emit("candidate_query", case=case, label=label)
                    candidate = await router.best_worker(tokens, routing_constraints=RoutingConstraints(
                        required_taints={label}))
                    assert candidate[0] == workers[label], (label, candidate)
                emit("candidate_queries_complete", case=case)
            preview = await router.best_worker(tokens)
            emit("before_dispatch", case=case, start_token=base, tokens_sha256=token_hash(tokens),
                 scores=scores, loads=loads, idle_loads=idle_loads, preview=preview, objects=objects)
            n = len(receipts)
            stream = await router.generate(tokens, model)
            frames = [row async for row in stream]
            assert len(receipts) == n + 1 and frames, (len(receipts), frames)
            result = receipts[-1]
            emit("routed", case=case, start_token=base, tokens_sha256=token_hash(tokens),
                 scores=scores, loads=loads, idle_loads=idle_loads, preview=preview, emitted=event_counts,
                 object_events=objects, receipt=result, response=frames)
            assert all(v and v[0] == "stored" for v in objects.values()), objects
            assert all(row["active_requests"] == 0 for row in loads), loads
            assert result["tokens_sha256"] == token_hash(tokens) and result["prompt_tokens"] == 513
            if case != "cold":
                assert result["label"] == prime and preview[0] == workers[prime], (case, preview, result)
            assert result["cached_tokens"] == 512, result
            detail = result["details"]
            expected_device = device[result["label"]] * 64
            assert detail["device"] == expected_device and detail["host"] == 0, detail
            assert detail["storage"] == 512 - expected_device, detail
            if crossover:
                forced = await call_engine(sources[other][0], tokens)
                emit("forced_control", case=case, label=other, worker_id=workers[other],
                     tokens_sha256=token_hash(tokens), **forced)
                assert forced["cached_tokens"] == 320 and forced["prompt_tokens"] == 513, forced
                assert forced["details"]["device"] == 320 and forced["details"]["host"] == 0, forced
                assert forced["details"]["storage"] == 0, forced
        emit("complete", cases=args.cases, native_batch_counts=event_counts)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        for monitor_task in monitors:
            monitor_task.cancel()
        await asyncio.gather(*monitors, return_exceptions=True)
        for runtime in reversed(routers):
            runtime.shutdown()
        await asyncio.gather(*tasks, return_exceptions=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--a-http", default="http://127.0.0.1:31001")
    parser.add_argument("--b-http", default="http://127.0.0.1:31002")
    parser.add_argument("--a-events", default="tcp://127.0.0.1:35681")
    parser.add_argument("--b-events", default="tcp://127.0.0.1:35682")
    parser.add_argument("--master-events", default="tcp://127.0.0.1:35557")
    parser.add_argument("--model", default="test-router-worker")
    parser.add_argument("--cases", default="A_full,B_full,cold,A_mixed,B_mixed")
    parser.add_argument("--token-base", default=10000, type=int)
    parser.add_argument("--event-timeout", default=35, type=int)
    parser.add_argument("--same-prompt", action="store_true",
                        help="Keep shared objects while swapping device locality for crossover cases")
    args = parser.parse_args()
    if args.same_prompt and not all(case.endswith("crossover") for case in args.cases.split(",")):
        parser.error("--same-prompt requires crossover cases")
    asyncio.run(run(args))
