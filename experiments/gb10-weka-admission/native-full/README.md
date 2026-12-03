# Two native Weka replays through a Dynamo admission router

These measurements use the [slot-level admission implementation](https://github.com/ai-dynamo/dynamo/pull/19115) and three complete held-out episodes from the [published Weka trace](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-with-subagents-060526/tree/8a5df339ba3c31a48dd79a2f5ceb81e08679266b). The source preserves arrival times, length and prefix-reuse information. AIPerf reconstructed the input text. The Qwen-generated replies are benchmark output.

## Setup

The native [AIPerf Weka reader](https://github.com/ai-dynamo/aiperf/tree/e41f08e36b83d51bb63ce7855ee0909a0b558a87) replayed episodes 24, 159 and 234 with their original inter-arrival times and nested agent timestamps. The episode numbers count lines starting at one in the published JSONL. The seven sessions contain 134 requests with 9,387,840 recorded input tokens and 62,571 recorded output tokens. The experiment retains entire episodes, including long generations. These selected source records carry no input-type or stop-reason fields, so the replay did not reconstruct original tool message roles. The requests used greedy sampling with EOS ignored to reach the recorded output lengths.

One GB10 hosted two independent BF16 Qwen3-8B workers. Both shared the same physical GPU. Each worker had one active request slot, a 13 GiB FP8 KV cache with 16-token blocks, 4,096-token prefill chunks, and prefix caching enabled. Both ran vLLM 0.34.0 and initialized [the same five weight shards](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218). YaRN used factor four, original context 32768, theta 1000000, and effective context 131072. The Dynamo worker package came from the 20261202 nightly. The native frontend and its Rust binding were built from `04f3f414f315c92d6c09f0bc9d64f39faa0f4105`.

Each policy used KV routing, cache-overlap weight 1.0, session headers, the output-length request classifier, a single policy class and busy threshold 1.0. The policies were `wspt` and `fcfs`. We ran WSPT first. Both GPU processes and the target frontend were restarted before FCFS. Each arm used a distinct tenant tag. AIPerf client records were joined to Dynamo request-end events by their request IDs. The two runs were then paired by original trace, outer request index, inner request index and request kind.

## Results

| Queue policy | Requests | Actual input tokens | Cached input tokens | TTFT p50, s | TTFT p95, s | Wall duration, s | Peak sampled waiting | Peak sampled decoding |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FCFS | 134 | 9,403,351 | 8,077,360 | 6.40 | 222.06 | 7472.9 | 1.0 | 2.0 |
| WSPT | 134 | 9,403,351 | 8,563,280 | 3.47 | 143.93 | 6932.9 | 1.0 | 2.0 |

Across 134 matched source requests, the median WSPT-minus-FCFS first-token difference was -1.22 ms. WSPT was lower on 68 requests and higher on 66. All 268 client and request-end prompt and output counts matched. The cached token counts matched for 267 requests. In episode 159, outer request 11 on FCFS, the client reported 21,200 and the router request-end record reported 21,216. The table uses client cache counts. The [per-field usage reconciliation](usage-comparison.json) preserves the 16-token difference. All recorded source output lengths were met. In the WSPT arm the median absolute difference between the original input count and the reconstructed input count was 87.5 tokens. The range of signed input differences was -23 to 422.

| Episode | Source requests | FCFS TTFT p50, s | WSPT TTFT p50, s | Paired median difference, ms |
| --- | ---: | ---: | ---: | ---: |
| episode-024 | 23 | 81.88 | 40.86 | -7692.49 |
| episode-159 | 70 | 2.38 | 2.17 | +5.47 |
| episode-234 | 41 | 3.48 | 3.45 | +9.18 |

| Original output tokens | Requests | FCFS TTFT p50, s | WSPT TTFT p50, s | Paired median difference, ms |
| --- | ---: | ---: | ---: | ---: |
| 1-64 | 17 | 3.23 | 3.22 | +32.28 |
| 65-256 | 58 | 11.55 | 9.07 | +9.57 |
| 257-1024 | 41 | 34.74 | 25.94 | -21.35 |
| 1025+ | 18 | 2.38 | 2.40 | -1.60 |

## Prefix reuse and worker placement

| Queue | Consecutive turns in a conversation | Requests | Cached / input tokens | Cache fraction |
| --- | --- | ---: | ---: | ---: |
| FCFS | first observed turn | 7 | 0 / 107,731 | 0.0% |
| FCFS | same worker | 97 | 7,056,176 / 7,451,978 | 94.7% |
| FCFS | worker changed | 30 | 1,021,200 / 1,843,642 | 55.4% |
| WSPT | first observed turn | 7 | 0 / 107,731 | 0.0% |
| WSPT | same worker | 101 | 7,594,160 / 7,900,596 | 96.1% |
| WSPT | worker changed | 26 | 969,120 / 1,395,024 | 69.5% |

This placement table uses request-end cache counts. The grouping compares successive source turn indices within the same conversation. The measured fractions also depend on which prefixes each worker saw earlier.

## Queue contention

| Policy | Peak sampled pending | Sampled seconds with any waiting | Overlapping arrival pairs | Strictly later arrivals selected first | Arrival to selection p50, s | Arrival to selection p95, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FCFS | 1 | 2691.7 | 57 | 4 | 0.228 | 116.221 |
| WSPT | 1 | 2264.8 | 50 | 1 | 0.209 | 87.217 |

The Dynamo token-sequence fingerprints matched between arms for every paired source request, covering 587,775 input hash blocks per arm, including final partial blocks. See the [frontend fingerprint implementation](https://github.com/ai-dynamo/dynamo/blob/04f3f414f315c92d6c09f0bc9d64f39faa0f4105/lib/llm/src/request_trace/replay.rs).

All seven source conversations kept one distinct router session ID throughout each arm. The server session ID matched the client correlation ID on all 268 requests. The pending gauge was sampled about every five seconds and can miss short peaks. An overlapping pair has distinct arrival milliseconds and the second request arrived before the first was selected. The last ordering count requires the later arrival to be selected strictly earlier, excluding ties. Arrival to selection includes frontend work before worker selection. These timestamps alone cannot attribute a pair’s order to the policy queue.

These are two runs of three episodes with one physical GPU and a fixed policy order. Worker placement, the realized arrival schedule after child joins, and the online predictor history can all affect latency. The host also ran small CPU-only checks during the collection window, including a bounded Mooncake experiment early in the FCFS run. The GPU was reserved for the two Weka workers throughout each replay. The [per-policy measurements](wspt.json), [FCFS measurements](fcfs.json) and [paired results](paired.json) include the serving and cache counters.

## Reproduction

Prepare the original `traces.jsonl` and `prepared/requests.tsv` with the [upstream benchmark instructions](https://github.com/ai-dynamo/dynamo/blob/79aeab75cd06cd1d37f178499166ab24c4860b94/benchmarks/router/README.md). Put `prepare_native_corpus.py` beside them and run it to select the named complete episodes and validate the source SHA256. Expose a fresh pair of workers and a single-policy frontend with the settings above. Replace the local tokenizer and URL in the following command.

```sh
AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true aiperf profile \
  --model qwen8 --tokenizer /models/qwen3-8b --endpoint-type chat --streaming \
  --url "$FRONTEND" --input-file full-corpus --custom-dataset-type weka_trace \
  --fixed-schedule --weka-nested-timestamp-basis absolute --random-seed 20261203 \
  --header "x-tenant-id:weka-$ARM-01" --extra-inputs '{"ignore_eos":true,"temperature":0}' \
  --workers-max 2 --request-timeout-seconds 3600 --artifact-dir "native-$ARM-01" \
  --export-level records --no-gpu-telemetry --ui-type none
```

Use `ARM=cache` for WSPT and `ARM=fifo` for FCFS. After both runs, `python3 paired_native.py . cache fifo paired.json --complete` checks all 134 original identities and writes the per-episode comparison.
