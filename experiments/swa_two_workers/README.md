# Two worker selection after sliding window eviction

Two independent SGLang UnifiedRadixCache instances used real CPU tensor pools, one Full layer, one SWA layer, 16-token pages and a 32-token window. A held two 224-token paths sharing 128 tokens. B held a different path sharing the first 96. Both leaves on A were locked with the tree's normal request locks. Evicting 128 SWA slots on A reclaimed zero Full slots and produced zero KV change events.

| Interior-fork observation | Before eviction | After eviction, paged SWA | After eviction, request window gate disabled |
| --- | --- | --- | --- |
| Dynamo cached tokens, A / B | 128 / 96 | 128 / 96 | 128 / 96 |
| SGLang reusable tokens, A / B | 128 / 96 | 0 / 96 | 128 / 96 |
| Default Dynamo scheduler selection under equal load | A | A | A |

The Python and Rust tree backends agreed for paged SWA. The request-window control uses the upstream fixture's gate configuration on the Python tree. A complete path on A remained a 224-token hit, the complete path on B remained a 176-token hit, and an unrelated path was cold on both workers.

A separate scan of all 14 page boundaries on the Rust tree found three forks where A had a strictly longer dense match but B had a strictly longer reusable match: 112, 128 and 144 tokens. At 160, two resident pages past the removed window, A matched all 160 again. The raw boundary records are in `endpoint-sweep.json`.

The original SGLang publishers sent the captured MessagePack events over ZMQ to two separate `dynamo.indexer` processes. One indexer used a single thread and the other used four. `selection.rs` feeds their measured scores into the scheduler's standard prefill selection policy with default configuration and equal load. This is a CPU cache, indexer and selection experiment. It does not run model inference or measure latency. Versions: SGLang `303484f3` and Dynamo `63e1ca84`.

## Replay

`measured-trees.tar.gz` contains the real emitted event batches, engine match results and indexer results. `scheduler.json` has all 48 selection records, including the cold and complete-path controls.

On a system with SGLang and the Dynamo Python bindings for those revisions, extract the capture beside the scripts. To regenerate the captures on CPU, run these commands from this directory:

```sh
python engine.py python paged
python engine.py rust paged
python engine.py python request_window
python sweep.py
python http-indexer.py python-paged rust-paged python-request_window
```

To replay the scheduler without the Python environments, extract the archive, set `SWA_EXPERIMENT` to this directory, and run the following from a disposable Dynamo checkout at the measured revision:

```sh
test_src=lib/router/scheduler/src/selector
cp "$SWA_EXPERIMENT/selection.rs" "$test_src/local_swa_results.rs"
printf '\ninclude!("local_swa_results.rs");\n' >> "$test_src/policy_tests.rs"
cargo test --locked -p dynamo-scheduler --lib select_worker_with_genuine_swa_events -- --ignored --nocapture
```
