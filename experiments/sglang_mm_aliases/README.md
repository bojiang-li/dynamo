# SGLang multimodal cache alias experiment

This branch accompanies [Dynamo issue 19942](https://github.com/ai-dynamo/dynamo/issues/19942). It tests how two routing labels can point to the same native SGLang cache entries. Protocol field names and the Python reference state in this directory are experimental.

## Replay the captured inputs

From the root of this branch, run the following commands with the normal Dynamo Rust build dependencies installed. Python 3.10 or later and its standard library are sufficient for replay.

```sh
python3 experiments/sglang_mm_aliases/project.py
export ALIAS_V2_TAPE="$PWD/experiments/sglang_mm_aliases/tape"
cargo test --locked -p dynamo-kv-indexer --lib exercise_proposed_alias_observations_in_real_dynamo_indexes -- --ignored
python3 experiments/sglang_mm_aliases/verify.py
```

The checked-in inputs contain generated solid-color images represented by their resulting cache tokens and IDs. To regenerate the fixtures, use an environment with the dependencies of [SGLang commit e22cfac0](https://github.com/sgl-project/sglang/commit/e22cfac05fb082cb8c0451f0a3ec965eee204473) installed, add that checkout's `python` directory to `PYTHONPATH` and run `python3 experiments/sglang_mm_aliases/capture.py`. The fixture uses a short-lived loopback HTTP server on port 18942. It drives two CPU radix-cache instances with isolated label registries. Lower-tier rows use SGLang's store and removal recorders directly.

## What the experiment exercises

`capture.py` records regular SGLang events and a proposed request-local observation. It obtains native page IDs from the radix path the engine actually matched. The observation carries the routing namespace and page-local spans derived from the request's media offsets. This preserves distinct labels when the same image occurs twice in one request. Native stores alone emit no metadata on a complete cache hit.

`project.py` tracks physical residency by worker and tier. It projects a logical route only after its physical pages and ancestors are available. Its limits cover live physical entries and aliases. It keeps the originating engine's removal batch together for each route. In the same trace, splitting a batch into separate per-page removal events caused the single-threaded radix index to return `BlockNotFound` after its parent removal truncated a node. The reference restores a single worker from an authoritative checkpoint after dropping a genuine store event, while the other worker keeps serving. The mixed-capability fixture forwards the existing scoped salt to the legacy worker.

`index_ref.rs` decodes projected MessagePack events with Dynamo's existing Rust decoder and passes them through its native normalizer. It drives both `RadixTree` and `ThreadPoolIndexer<ConcurrentRadixTreeCompressed>` for each tier. It restores normalizer snapshots after each step and independently dumps and restores both index backends at five checkpoints. The index assertions compare workers and tiers separately. The reference exercises device and host event semantics on CPU. The separate [GPU serving validation](https://github.com/sgl-project/sglang/pull/55039) covers the narrower label-scoping fix.

| Case | Observed behavior |
| --- | --- |
| B after A, identical image | Native SGLang reuses 24 of 24 tokens with no new store. With the observation, both Dynamo indexes match B on all 3 pages. |
| One request with two copies of the same bytes at different URLs | `[A,B]` and `[B,A]` each match 4 of 4 logical pages after observation. The second order reuses all 32 native tokens. |
| Different caller or changed bytes at B | Both cold requests start at 0 of 24 native tokens. Removing the old physical variant leaves the new B at 3 of 3. |
| Delayed host copy and eviction | A and B stay at 3 of 3 on the host when their device pages are evicted. Removing the final host copies drops both to zero there. |
| Missed store followed by a peer checkpoint | The affected worker's scores return to zero on the next sequence gap. Recovery restores its device B extension to 4 of 4 and host prefix to 3 of 4. |
| Capacity of five physical entries and four aliases | A keeps 3 of 3. B records only its first page when the alias budget fills. |
| Transfer ID lookup | The existing transfer table cannot resolve the 3 native IDs for B after A has claimed the same 3 native IDs. It also misses all 4 for the reversed two-image request. A production extension needs to cover this lookup and transfer eligibility. |

The source checkout for the Rust replay is [Dynamo PR 17082 at 63e1ca84](https://github.com/ai-dynamo/dynamo/pull/17082). The fixture covers cache routing, event projection and recovery. A proposed production contract still needs to settle wire cost, bounded state ownership and native transfer selection with the engine and router maintainers.

A separate [two-host NIXL experiment](transfer/README.md) checks how a live native identity can gate a transfer of actual Qwen2-VL KV bytes.

The [long-context receiver comparison](compact/README.md) measures three warm-alias observations from 4K to 128K tokens and checks the reconstructed events against both Dynamo indexes.
