# Held-out Weka request lengths on a live Dynamo router

This run uses the [published offline benchmark](https://github.com/ai-dynamo/dynamo/pull/19662) to select requests and the [request-slot admission implementation](https://github.com/ai-dynamo/dynamo/pull/19115) to serve them. Every timed sample is an actual streamed completion from Qwen3-0.6B on one NVIDIA GB10.

## Reproduction

1. Follow the [trace preparation, native replay and scoring instructions](https://github.com/ai-dynamo/dynamo/blob/79aeab75cd06cd1d37f178499166ab24c4860b94/benchmarks/router/README.md) at `79aeab75`. Save `requests.tsv` and `manifest.json` in `$REPLAY_DIR/prepared` and save `score.json` in `$REPLAY_DIR`.
2. Start a Dynamo vLLM worker serving the name `qwen`. Use BF16, a 10,240-token context, four active sequences, 4,096 batched tokens, an explicit 3 GiB KV budget, 16-token blocks, the Triton attention backend, and disable prefix caching. This run used vLLM 0.34.0 ARM64 image digest `e40eb98263fa13418dda684147d73e8ec4a2b0e056a37e955dc189cd1b11dd16`, Dynamo Python workers `1.8.0.dev20261202`, and Qwen3-0.6B weights with SHA256 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`.
3. Run three independent frontends on the same worker, using the native admission implementation at `04f3f414`, block size 16, `--router-mode kv`, and `--router-kv-overlap-score-weight 0`. Configure the single policy class shown below. Use `fcfs` for the first frontend and `wspt` for the other two. Each frontend starts with fresh predictor state and keeps it across windows. The client sends the session header to the FCFS and history arms. It omits the header on the anonymous WSPT arm.
4. With Python and aiohttp available, use the commands below. `REPLAY_ROUTER_URL` must contain one `{}` placeholder which is replaced by `fcfs`, `history`, or `anonymous`. Each frontend needs a reachable `/v1/completions` and `/metrics` endpoint. Start with an unused `live/heldout-01` directory name. The client refuses to overwrite a completed run.

```yaml
default_policy_class: standard
policy_classes:
  - name: standard
    quantum: 1
    queue_policy: wspt
    slo_ttft_ms: 60000
    request_busy_threshold_frac: 1.0
request_classifier:
  type: output_length_prediction
```

```sh
export REPLAY_DIR=/job
export REPLAY_ROUTER_URL='http://router-{}:8000'
python3 replay_live.py heldout-01
python3 summarize_live.py
```

## What is measured

The fixed cohort has eight 64-request windows. It alternates four eligible single-session and four multi-session held-out episodes in file order. Multi-session windows include a session change. The recorded output lengths are clamped to 1–2,048 tokens and generated with `ignore_eos`. The input length is the original divided by 32 and rounded up, clamped to 64–8,192. Token IDs are synthetic. Gaps are divided by 12 and capped at two seconds. Across windows the client cycles through the six permutations of the three policies. It runs one policy at a time on the same four worker slots and verifies prompt and completion usage for every response.

TTFT is measured at the first nonempty streamed content. The aggregate output rate uses the sum of measured window durations. Queue depth and active worker occupancy come from the router's Prometheus endpoint, sampled every two seconds. The common-wait analysis uses request pairs with different output lengths that both arrived before either returned its first content in every arm. It compares first visible content and includes prefill time.

The offline score uses the full trace and a pre-trained predictor. The live measurement starts with an empty online predictor. The two predictors see different histories. Each live policy sees 512 completions, below the 1,000-sample minimum for fitting the tree model. The short, compressed, cache-disabled workload isolates admission and does not measure the performance of the original agent application. Single observations per episode and frontend order can affect timings.

## Observed results

All 1,536 requests finished with their requested input and output counts. Each arm generated 357,627 tokens. The worker reached all four active slots and the router accumulated as many as 58 pending requests.

| Queue and classifier input | TTFT p50, s | TTFT p95, s | Mean TTFT, s | Generated tokens per active second |
| --- | ---: | ---: | ---: | ---: |
| FCFS with session ID | 40.25 | 183.32 | 59.33 | 247.57 |
| WSPT with session ID | 27.62 | 191.55 | 55.91 | 248.49 |
| WSPT without session ID | 31.22 | 182.71 | 55.05 | 248.54 |

On the 8,966 common-wait pairs, the shorter reply produced first content first in 4,011 FCFS pairs, 4,343 WSPT pairs with session IDs, and 4,290 WSPT pairs without them. This is a paired first-content result, not a measurement of the scheduler's internal dispatch order.

The per-episode medians have different directions. In the four-session episode 61, FCFS measured 99.97 s and WSPT with session IDs measured 29.10 s. In the single-session episode 15, those figures were 61.29 s and 92.37 s. Across the full sample the history arm reduced pooled median TTFT, raised pooled p95, and had slightly higher mean TTFT than anonymous WSPT. The three output rates differed by less than 0.4%. See [the complete per-episode summary](summary-live-01.json).
