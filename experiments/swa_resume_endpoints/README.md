# Sliding window resume endpoints in Dynamo

This fork tests a candidate signal for [Dynamo #19023](https://github.com/ai-dynamo/dynamo/issues/19023) on the grouped checkpoint index in [#16875](https://github.com/ai-dynamo/dynamo/pull/16875). Its base is `f63ea2a45d070d6936379717cc598a74be0023c8`. The engine capture uses SGLang `303484f3` and its independent Python and Rust unified radix trees on CPU tensor pools.

## Wire contract

A worker that enforces sliding-window residency on prefix matching can declare one device group and publish the dense hash of each block-aligned prefix whose entire required window is present. The reference adapter derives this from the native tree's tombstone ranges independently of the `match_prefix` result used to check it. A store adds eligible endpoints. A removal withdraws them. Each update explicitly carries its group and `kv_cache_spec_kind="swa_resume_endpoint"`. Stores contain hashes and the index block size, an empty token list and no parent.

Dynamo opts in per worker with `with_swa_resume_endpoints(group)` at ingress and `declare_swa_resume_layout(worker)` at the index. Existing grouped matching caps both device overlap and transfer hints at the longest confirmed endpoint. An opted-in worker with no confirmed endpoint gets zero reuse credit. A legacy dense worker keeps its ordinary score. The receiver filters raw sliding-window device pages, undeclared endpoint updates, and endpoint updates on host or disk. A Mamba declaration cannot consume this new signal.

## Results

| Fork after A evicts only its shared window | A reusable tokens | B reusable tokens | Default prefill choice at equal load |
| --- | ---: | ---: | --- |
| SGLang `match_prefix` | 0 | 96 | |
| Legacy dense view | 128 | 96 | A |
| Both workers opt in | 0 | 96 | B |
| Only A opts in | 0 | 96 | B |

The capture exercises empty caches, warmed branches, a window-only eviction, branch recomputation, clearing one worker, and repopulation. The matrix covers 18 prefix probes, two engine implementations, the single and four-thread Dynamo indexers and five worker configurations. It checks 2,160 lookups and their transfer hints, 216 peer snapshot lookups, and 120 native default-scheduler decisions. `fence-results.json` separately records a deliberately missed removal. Clearing only A's endpoint credit immediately recovers the safe choice. The authoritative snapshot restores the intact A leaf to 224 tokens. Replaying it twice gives the same results.

The optional predict-on-route index introduces a second failure. After the engine reports the eviction, booking an unacknowledged 128-token request on A lifts its score from zero to 128 under a generic recurrent declaration. A worker that explicitly declares SWA drops any old predictions and requires engine confirmation for new endpoints. With a 60-second prediction overlay, both indexers then keep A at zero and B at 96 while the booking is pending. A separate unit test verifies that another Mamba worker keeps its ordinary predictions and reusing the retired worker ID for a new recurrent registration restores its usual behavior. See `predicted-results.json`.

## Cost and limits

The reference producer scans its dense inventory. With a 128-token window and 32 branches, evicting eight shared physical pages withdrew 232 of 328 endpoints in one 2,196-byte batch. With a 32-token window and two branches the same eviction withdrew ten. These measurements concern a small synthetic tree. A production producer would need an efficient invalidation mechanism or a different duration/position encoding. This prototype covers device-only SWA. Worker discovery negotiation, automatic publisher gap detection and resnapshot transport, combined Mamba/SWA layouts and host copies remain outside the implementation. The recovery probe injects the gap notification.

## Reproduce

Use a disposable checkout of this fork with Dynamo's Rust build dependencies installed. From this directory run `bash replay-native.sh`. The script loads the captured MessagePack batches, attaches the probes to private test modules, and reruns the receiver, indexer and scheduler. Other files contain the results previously observed on an ARM64 DGX Spark.

To regenerate the inputs, use a CPU environment with the SGLang revision above, PyTorch, its Rust unified tree extension and the checkout's test helpers available. Run `CUDA_VISIBLE_DEVICES='' python producer.py python`, `CUDA_VISIBLE_DEVICES='' python producer.py rust` and `CUDA_VISIBLE_DEVICES='' python fanout.py rust`. Each producer writes native dense batches, candidate endpoint deltas, authoritative snapshots and the independent per-query engine results.
