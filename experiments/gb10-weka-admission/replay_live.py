"""Finite, counterbalanced live replay of held-out Weka request-length profiles."""
import argparse
import asyncio
import collections
import csv
import hashlib
import itertools
import json
import math
import os
import random
import statistics
import time
from pathlib import Path

import aiohttp

ROOT = Path(os.environ.get("REPLAY_DIR", "/job"))
ARMS = ("fcfs", "history", "anonymous")
ORDERS = list(itertools.permutations(ARMS))
ORIGIN = os.environ.get("REPLAY_ROUTER_URL", "http://router-{}:8000")

def choose():
    with (ROOT / "prepared/requests.tsv").open() as f:
        grouped = collections.defaultdict(list)
        for row in csv.DictReader(f, delimiter="\t"):
            if row["fold"] == "held_out":
                grouped[int(row["episode"])].append(row)
    strata = {False: [], True: []}
    for episode, rows in sorted(grouped.items()):
        if len(rows) < 64:
            continue
        rows.sort(key=lambda r: (int(r["arrival_us"]), int(r["id"])))
        multi = len({r["session"] for r in rows}) > 1
        if len(strata[multi]) >= 4:
            continue
        start = 0
        if multi:
            first_new = next(i for i, r in enumerate(rows) if r["session"] != rows[0]["session"])
            start = min(len(rows)-64, max(0,first_new-16))
        rows = rows[start:start+64]
        last = int(rows[0]["arrival_us"])
        planned = 0.
        output = []
        for r in rows:
            arrival = int(r["arrival_us"])
            planned += min(2., (arrival-last)/1e6/12)
            last = arrival
            original_in, original_out = int(r["input_tokens"]), int(r["output_tokens"])
            output.append(dict(id=int(r["id"]), session=int(r["session"]), strand=r["strand"], episode=episode,
                               in_tokens=min(8192,max(64,math.ceil(original_in/32))),
                               out_tokens=min(2048,max(1,original_out)), original_in=original_in,
                               original_out=original_out, offset=round(planned,6)))
        strata[multi].append(output)
    return [group for pair in zip(strata[False],strata[True]) for group in pair]

def prompt(r):
    rng = random.Random(r["session"])
    ids = [rng.randrange(1600,16000) for _ in range(r["in_tokens"])]
    ids[-4:] = [1000 + ((r["id"] >> shift) & 255) for shift in (0,8,16,24)]
    return ids

def quantile(seq, f):
    return sorted(seq)[max(0, math.ceil(len(seq)*f)-1)]

async def run_request(http, arm, r, origin_time):
    target = origin_time+r["offset"]
    ids = prompt(r)
    payload = {"model":"qwen", "prompt":ids, "temperature":0, "max_tokens":r["out_tokens"],
               "ignore_eos":True, "stream":True, "stream_options":{"include_usage":True}}
    headers = {"X-Request-ID":f"weka-{arm}-{r['id']}"}
    if arm != "anonymous":
        headers["x-dynamo-session-id"] = f"weka-{r['session']}"
    await asyncio.sleep(max(0,target-time.monotonic()))
    sent = time.monotonic()
    first = None
    usage = {}
    id_ = None
    ended = False
    terminal = None
    async with http.post(ORIGIN.format(arm)+"/v1/completions",json=payload,headers=headers) as resp:
        if resp.status != 200:
            raise RuntimeError(f"{resp.status}: {(await resp.text())[:350]}")
        async for line in resp.content:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                ended = True
                break
            chunk = json.loads(data)
            if "error" in chunk:
                raise RuntimeError(str(chunk["error"])[:350])
            id_ = chunk.get("id",id_)
            if chunk.get("usage"):
                usage = chunk["usage"]
            for item in chunk.get("choices",[]):
                if item.get("text") and first is None:
                    first = time.monotonic()
                terminal = item.get("finish_reason") or terminal
    done = time.monotonic()
    if not ended or first is None or usage.get("completion_tokens")!=r["out_tokens"] or usage.get("prompt_tokens")!=r["in_tokens"]:
        raise ValueError((r["id"], ended, first, usage, terminal))
    return {**r,"arm":arm,"request_id":id_,"sent_offset":sent-origin_time,"send_lag":sent-target,
            "ttft":first-sent,"elapsed":done-sent,"end_offset":done-origin_time,"finish_reason":terminal}

async def sample(http, arm, start, done, destination):
    while not done.is_set():
        async with http.get(ORIGIN.format(arm)+"/metrics") as resp:
            lines = (await resp.text()).splitlines()
        wanted = {line.rsplit(" ",1)[0]:float(line.rsplit(" ",1)[1]) for line in lines
                  if not line.startswith("#") and any(k in line.split("{",1)[0] for k in
                  ("pending_queue","router_queue","frontend_queued_requests","inflight_requests","active_requests"))
                  and "_bucket" not in line and "_created" not in line}
        print(json.dumps({"t":time.monotonic()-start,"metrics":wanted}),file=destination,flush=True)
        try:
            await asyncio.wait_for(done.wait(),timeout=2)
        except asyncio.TimeoutError:
            pass

async def cohort(http, path, arm, n, rows):
    origin_time = time.monotonic()+1
    done = asyncio.Event()
    target = path/f"{n:02d}-{arm}"
    with target.with_suffix(".metrics").open("x") as telemetry, target.with_suffix(".jsonl").open("x") as receipt:
        monitor = asyncio.create_task(sample(http,arm,origin_time,done,telemetry))
        tasks = [asyncio.create_task(run_request(http,arm,r,origin_time)) for r in rows]
        results = []
        try:
            for task in asyncio.as_completed(tasks):
                r = await task
                print(json.dumps(r),file=receipt,flush=True)
                results.append(r)
        finally:
            done.set()
            await monitor
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)
    times=[r["ttft"] for r in results]
    summary={"episode":rows[0]["episode"],"arm":arm,"requests":len(results),"output":sum(r["out_tokens"] for r in results),
             "p50":statistics.median(times),"p95":quantile(times,.95),"max_send_lag":max(r["send_lag"] for r in results),
             "elapsed":max(r["end_offset"] for r in results)}
    print(json.dumps(summary),flush=True)
    target.with_suffix(".json").write_text(json.dumps(summary,indent=2)+"\n")

async def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("run")
    args=parser.parse_args()
    out=ROOT/"live"/args.run
    out.mkdir(exist_ok=False,parents=True)
    groups=choose()
    manifest=json.dumps(groups,separators=(",",":"))
    (out/"cases.json").write_text(manifest+"\n")
    print(json.dumps({"cohort_sha256":hashlib.sha256(manifest.encode()).hexdigest(),"policy_order":ORDERS,
                      "episodes":[g[0]["episode"] for g in groups],"output_per_arm":sum(r["out_tokens"] for g in groups for r in g)}),flush=True)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=2400),
                                     connector=aiohttp.TCPConnector(limit=100)) as http:
        for n,group in enumerate(groups,1):
            for arm in ORDERS[(n-1)%len(ORDERS)]:
                await cohort(http,out,arm,n,group)

if __name__=="__main__":
    asyncio.run(main())
