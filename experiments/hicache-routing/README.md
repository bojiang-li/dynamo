# Reproducing HiCache routing across two GPUs

Two idle SGLang workers served the same 513-token prompt. Both could reach eight 64-token pages in one event-enabled Mooncake store. The worker with four pages on the GPU reused 512 tokens. The one with five pages reused 320. Its remaining three pages fell below SGLang's 256-token prefetch threshold.

The native Dynamo router picked the four-page worker in both directions. We also repeated the decision four times using exactly the same token IDs and swapped the caches between physical machines each time. This exercises the live GPU path identified in [Dynamo #18176](https://github.com/ai-dynamo/dynamo/pull/18176).

| State before routing | Actual recipient | Tokens reused on device | Tokens read from Mooncake |
| --- | --- | ---: | ---: |
| Eight pages on A only, then on B only | Worker holding eight pages | 512 | 0 |
| Both device caches empty | Either worker, B in the captured run | 0 | 512 |
| Four pages on A only, then on B only | Worker holding four pages | 256 | 256 |
| Four pages on one GPU, five on the other | Worker holding four pages | 256 | 256 |
| Direct replay on the five-page worker | Five-page worker | 320 | 0 |

Host hits were zero throughout. In the last two rows, querying each candidate on the same idle state produced native selection costs of 10.015625 and 11.015625 respectively. The two eligibility queries only inspected costs. A subsequent unrestricted `KvRouter.generate` made the routing decision and dispatched the request. The direct control then replayed the identical input on the other GPU.

## Check the captured requests

The three extracts preserve structured measurements and selector log lines. Control-plane addresses and engine startup logs are outside the extracts. The offline checker uses the Python standard library.

```sh
python3 check_trace.py traces/live.log traces/crossover.log traces/same-prompt.log
```

Each routed request has an input digest, 16 native Mooncake object events for its eight K/V pairs, both workers' overlap and load snapshots, the native prefill and decode recipient, and a response from the physical engine. The five baseline cases, two fresh-prompt crossover cases and four fixed-prompt reversals ran on two DGX Sparks. The test measures cache accounting and routing correctness. Latency comparisons require a separate benchmark.

For an independent data-plane check, run `python3 sample_pages.py --node A --base 15000` in the first engine's network namespace and the same command with `--node B` in the second. Run it while the five baseline prompts are still in the store. Both clients checked all 80 object keys and obtained matching SHA-256 digests for 20 sampled K/V objects, each 3,670,016 bytes.

## Run against two isolated engines

Use dedicated test workers. The driver flushes their device and host caches to create specific initial conditions. The system used Qwen/Qwen3-0.6B at revision `c1899de289a04d12100db370d81485cdf75e47ca`, SGLang 0.5.16 and PyTorch 2.11.0+cu130 on each GB10. Both engine clients and the master used Mooncake 0.3.14. The router process used `ai-dynamo-runtime==1.8.0.dev20261202`, PyZMQ and msgpack. Run the driver with ordinary Python assertions enabled.

1. Start one Mooncake master on the private test network. Enable native KV events, set the model name to `test-router-worker`, and use a distinct backend ID. The command below shows the addresses as seen inside the master's private network namespace.

   ```sh
   mooncake_master --enable_kv_events=true \
       --kv_events_bind_endpoint=tcp://127.0.0.1:35557 \
       --kv_events_model_name=test-router-worker --kv_events_backend_id=dgx-integrated \
       --rpc_address=127.0.0.1 --rpc_port=35451 --enable_metric_reporting=false
   ```

2. Give each GPU its own SGLang engine and network namespace. Point both store clients at that master and make their advertised transfer endpoints reachable. The capture used private forwarding between the nodes for the RPC and dynamically assigned transfer ports. Worker A contributed a 512 MiB segment. B contributed zero bytes. The writer served its segment throughout the run. The store config on A was as follows. Use the same config with `global_segment_size` set to zero on B. Adjust the advertised hostnames and ports for your private network.

   ```json
   {"local_hostname":"127.0.0.1","metadata_server":"P2PHANDSHAKE","protocol":"tcp","global_segment_size":536870912,"device_name":"","master_server_address":"127.0.0.1:35451","check_server":false}
   ```

3. Set `SGLANG_HICACHE_MOONCAKE_CONFIG_PATH` on each worker to its store config. The capture used `MC_FORCE_TCP=1` and `MC_TCP_BIND_ADDRESS=127.0.0.1` inside each forwarded namespace. Start the engines with these arguments and the same model weights. The wildcard for device events below is inside the worker's private namespace.

   ```sh
   python3 -m sglang.launch_server --model-path /model --host 127.0.0.1 --port 31001 \
       --dtype bfloat16 --tp-size 1 --page-size 64 --context-length 2048 --max-total-tokens 2304 \
       --mem-fraction-static 0.18 --disable-cuda-graph --attention-backend triton \
       --sampling-backend pytorch --enable-hierarchical-cache --hicache-size 1 \
       --hicache-io-backend direct --hicache-mem-layout page_first_direct \
       --hicache-write-policy write_through --hicache-storage-backend mooncake \
       --hicache-storage-prefetch-policy wait_complete --enable-cache-report --enable-metrics \
       --kv-events-config '{"publisher":"zmq","endpoint":"tcp://*:35681"}' \
       --hicache-storage-backend-extra-config '{"prefetch_threshold":256}'
   ```

4. Point the driver's `--a-http`, `--b-http`, `--a-events`, `--b-events` and `--master-events` options at the two engine APIs, their native device-event streams and the shared master. The defaults match the private forwards used in the capture. Use fresh token ranges within the model vocabulary for each invocation so that subscribers witness the first writes. Start the driver before priming the engines. Allow sufficient space in the shared segment for all active prompts.

   ```sh
   RUST_LOG=info python3 -u live_route.py --token-base 15000 > baseline.log 2>&1
   RUST_LOG=info python3 -u live_route.py --token-base 24000 \
       --cases A_crossover,B_crossover > cross.log 2>&1
   RUST_LOG=info python3 -u live_route.py --token-base 30000 --same-prompt \
       --cases A_crossover,B_crossover,A_crossover,B_crossover > reverse.log 2>&1
   python3 check_trace.py baseline.log cross.log reverse.log
   ```

The driver registers two equal-capacity endpoints and forwards each incoming request to one specific physical SGLang engine. Its configuration supplies the TP1 model metadata. Dynamo ingests the native device events through its KV publishers and the physical object events directly from Mooncake. Its native response identifies the selected worker. SGLang reports the actual device, host and storage token counts. This fixture covers the path from those event streams through dispatch to inference. Production frontend startup, automatic discovery from a deployment and throughput under concurrent load have separate coverage requirements.
