# Two physical SGLang video workers behind Dynamo

Two independently registered SGLang workers each loaded Qwen3-VL-4B-Instruct on one NVIDIA GB10. Two Dynamo HTTP frontends shared service discovery and worker events. Both workers used 16-token pages and frontend decoding. The workload used synthetic videos, deterministic decoding, SSE worker IDs, router hit telemetry, SGLang's reported cached tokens, and a raw ZMQ subscription to each engine.

The Dynamo stack used `63e1ca84878178ff9c48f6bb75d6aea5a4850510` from [#17082](https://github.com/ai-dynamo/dynamo/pull/17082). The revised clock implementation combines [#18246](https://github.com/ai-dynamo/dynamo/pull/18246) with the [clip-relative rational timebase change](https://github.com/bojiang-li/dynamo/commit/ab2c631ec84bb38d374f7bd63acd61325f01cbf5). The baseline engine was SGLang `303484f3da5789f0a405bc8cfc158dff6d3791b8`. The model snapshot was `ebb281ec70b05090aa6165b016eac8ec08e71b17`.

| Control | Observed behavior |
| --- | --- |
| Distinct red and blue, pinned to A and B | Automatic replay chose the corresponding worker, credited 19 of 20 pages, and reused 304 of 319 prompt tokens. |
| Different tenant or different frame count | First execution was cold. A repeat in the warmed tenant reused 304 tokens on its own worker. |
| Equivalent 8 fps clip remuxed to MP4 with different clocks | With the revised decoder on both frontend and workers, both MP4 versions returned to warm A and reused 304 tokens with a 0.95 router hit rate. |
| Actual duration increased by 50 ns, lossy transcode, or reversed video | Each produced a distinct frontend hash and zero cached engine tokens. |
| Seven-frame 25 fps WebM and MP4 | Both generated output. The remux reused 304 tokens on the worker that had served the WebM. |

The immediate session shows a startup and observation boundary. Service discovery had registered both backends before the model's HTTP route was available. The first two pinned warmups received HTTP 404. The synchronized session waited for the model catalog and a successful selection-only request. All 20 subsequent generations returned HTTP 200. The measured overlap comes from real generation telemetry. Selection-only probes returned the worker selected without executing model inference.

## Worker label ownership

The revised frontend assigned `c18038746665ee77` to the 8 fps red video and its equivalent remuxes. With an older decoder on the workers, their emitted labels still included `9cef6da2ee437dee`. Updating both ends restored the eight-frame, 8 fps routing matches.

A separate eight-frame 25 fps input has the same sampled pixels but a different timeline and a different frontend label, `7e7aa1e02207866c`. On the baseline SGLang registry, worker A reported the label from its earlier red clip. Worker B reported the label of its earlier 50 ns longer clip. Both events carried the correct new request namespace. Sending the remux to a worker that happened to have served it could yield 304 engine tokens while the external router still reported zero overlap.

The independent Qwen processor replay verified exact FFmpeg-decoded RGB. The eight-frame variants shared the same native feature identity on CPU, the seven-frame control differed, and the baseline reproduced each worker's earlier label. CPU and GPU feature pad values differed in independently initialized processors. A second replay used the **actual GPU tokens, complete physical block hashes, internal cache namespace and caller namespace** from each worker. It reproduced five captured records exactly on the baseline. With [SGLang #55039](https://github.com/sgl-project/sglang/pull/55039), both 25 fps records carried the expected label while every physical block hash stayed the same.

The final session kept the revised Dynamo decoder on both sides and applied the four changed SGLang worker files from `e22cfac05fb082cb8c0451f0a3ec965eee204473`. The two independent workers were primed with different timelines that shared the same visual features. Each worker then emitted `7e7aa1e02207866c` when it received the eight-frame 25 fps clip under a new namespace. Three automatically routed requests (90 kHz remux, shifted timestamps, and a 90 kHz remux in the second namespace) reached A, A and B, respectively. Each reported 0.95 router overlap and 304 of 319 tokens cached. All four pinned cold namespace requests reported zero cached tokens. All seven requests generated “red” and all 18 checks passed.

## Files

`gpu-observations.json` records requests and outcomes with A/B role labels. `worker-events.tar.gz` contains the actual MessagePack events, per-worker stream manifests, and mappings from frontend request names to media hashes. `base-exact.json` and `fixed-exact.json` record the native publisher replay. The [fixture collection](https://github.com/bojiang-li/dynamo/tree/2b501b79795db5f4b911136dbfdd2d51045e9017/experiments/video_clock_identity) includes the encoded videos and their temporal and pixel comparisons.

To replay the five captured publisher records on CPU, extract `worker-events.tar.gz` beside `publisher_replay.py`. In an environment with the corresponding SGLang source and its dependencies, use `CUDA_VISIBLE_DEVICES="" python publisher_replay.py base` at `303484f3`, then `CUDA_VISIBLE_DEVICES="" python publisher_replay.py fixed` at `e22cfac0`. The script verifies all 304 physical tokens and every native block hash in each event before comparing routing labels.
