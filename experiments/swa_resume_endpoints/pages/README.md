# Device page residency versus complete resume endpoints

This experiment asks whether independently reporting SWA page presence can reduce the number of withdrawals sent for a shared radix prefix. It uses the same two SGLang unified caches as the parent experiment. The query probe attaches to the existing Dynamo single-thread or concurrent attention-tree walk. It uses the external block hash actually visited at each position and the worker's real dense overlap limit.

For a candidate endpoint, scan back through the pages required by its sliding window. A missing page rules out every endpoint between that gap and the current candidate. Continue immediately before the gap. A short prefix checks every page back to the root. A partial final page in the window still requires the entire backing page. This probe counts membership checks and compares the result to native SGLang `match_prefix` at every sampled boundary.

| After the same physical eviction | Whole-window endpoint signal | Page-presence signal |
| --- | ---: | ---: |
| Logical hashes withdrawn | 232 | 8 |
| Encoded MessagePack batch | 2,196 bytes | 177 bytes |

That case uses a 128-token window, 16-token pages, 32 branches and no probe between insert and eviction. The ordinary dense batch was empty (12 bytes). Both SGLang implementations produced those packets. Across 58 worker lookups in the post-eviction stage, the per-worker page scan used a median of six membership checks and a maximum of 15. For a separate 4,096-token shared prefix with a 1,024-token window the maximum was 128 checks.

All 14,848 worker lookups matched SGLang across Python and Rust trees, the two Dynamo indexers, device clear and rebuild, branch recomputation, windows of 17, 32, 33, 127, 128 and 1,024 tokens, and 2 to 32 branches. Prior prefix probes change eviction behavior on the native tree. With the 32-branch/128-token case probed before eviction, the engine instead withdrew 174 complete endpoints for eight pages. Both cases are included.

The producer here determines physical page presence by querying native SWA tombstone ranges. The payload and query policy are reference code. Their correctness depends on complete, source-local page updates and stable hashes for a worker generation. Discovery, transport recovery, lower tiers, prediction overlays, multiple SWA groups, and operating GPU latency are outside this alternative's measured scope.

A second probe attaches directly to SGLang's `FreeComponentDeviceSlot` action and maintains a reverse table from canonical Full device page slots to logical block hashes. On both engines a single SWA action exposed exactly the eight pages withdrawn in the 328-page tree. On the 520-page tree a request to free 128 window tokens actually released a compressed subtree of 256 pages. The reverse table reported all 256, matching an independent window-state scan. If the Full tree frees a page, its ordinary `BlockRemoved` retires the mapping. Reusing all 12 slots for new tokens and evicting four windows then emitted four new hashes, zero stale ones. Reset emptied the mapping.

The direct probe binds slots at insert time and reads the native device-free tensors on CPU. Production integration would also need to account for registration cost, transient allocations, batched device-to-host transfers on GPU, and restoration signals. Run `python release-source.py rust` and `python release-source.py python` in the same CPU environment. The measured records are in `direct-source-results.json`.

From a disposable checkout of this fork use `bash replay-page-probe.sh` to attach the probe to the indexer test module and replay both captures. To regenerate, use the parent experiment's SGLang environment and run `python capture.py rust` and `python capture.py python`, followed by each command with a final `unprobed` argument. Run them on CPU with `CUDA_VISIBLE_DEVICES=''`.
