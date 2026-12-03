# Qwen3-VL video routing with frontend decoding

This capture covers seven VP9 video requests with the Qwen3-VL-4B-Instruct tokenizer and processor at `ebb281ec70b05090aa6165b016eac8ec08e71b17`. The Dynamo Rust frontend decoded the videos and constructed the routing prompts. SGLang processed those RGB frames, padded its own input IDs, inserted full 16-token pages into its native CPU radix cache, and produced the MessagePack store events. The test uses CPU tensor indices for allocated KV slots. It measures prompt agreement and cached prefix lengths. The separate HTTP generation check with real weights on a DGX Spark is recorded in [Dynamo #20007](https://github.com/ai-dynamo/dynamo/pull/20007).

The cases include every frame of a ten-frame video, a five-frame subset of the same video, shifted source timestamps, audio longer than the video stream, 29 frames at 7 fps, a wide 11-frame clip and 48 frames at 992 × 704. The latter three used the decoder fix in #20007. The prompt includes ordinary text on each side of a video placeholder. The fork's opt-in token-space contract uses the actual registered SGLang processor, reproduces its frame indices, and uses its final token-space resize dimensions.

| Worker and router | Default processor, seven cases | Opt-in token-space processor, seven cases |
| --- | --- | --- |
| SGLang 0.5.23 and [Dynamo main](https://github.com/ai-dynamo/dynamo/commit/252c8771dca76e52c1948c9125e9cb92df2bb251) | Router sees 0 pages. Worker reuses 15, 15, 21, 21, 30, 22, 755 pages. | Processor unavailable |
| [SGLang 1.0](https://github.com/sgl-project/sglang/commit/168f85b3a1d85935da845cef2dd7fdd777329db1) and [Dynamo #17082](https://github.com/ai-dynamo/dynamo/pull/17082) | 0 pages from labeled events | 0 pages from labeled events |
| [SGLang development](https://github.com/sgl-project/sglang/commit/303484f3da5789f0a405bc8cfc158dff6d3791b8) and [Dynamo #17082](https://github.com/ai-dynamo/dynamo/pull/17082) with both multimodal identity and request scope enabled | Router sees 15, 15, 21, 21, 30, 22, 755 pages | Router sees 19, 19, 29, 29, 38, 29, 1037 pages |

The SGLang 1.0 release emits the content label. Its event lacks the request cache namespace that #17082 requires. The newer worker emits both. For each eligible case, changing either the video label or the tenant scope yielded zero matches in both router index implementations. The full frontend and worker token arrays agreed in each captured configuration. On the largest video the default worker produced 12,080 prompt tokens and the opt-in worker produced 16,592.

## Replay the captured worker events

Set `capture` to this directory. Run the following from a Dynamo clone with the Rust workspace prerequisites installed. `mm_labels_tests.rs` provides the same event normalizer and two native indexes as #17082's own integration tests.

```sh
capture=$(pwd)/experiments/qwen_video_routing
checkout=$(mktemp -d)/dynamo
export VIDEO_FIXTURES=$(mktemp -d)
git fetch https://github.com/ai-dynamo/dynamo.git refs/pull/17082/head
git worktree add --detach "$checkout" 63e1ca84878178ff9c48f6bb75d6aea5a4850510
tar -xzf "$capture/events-and-queries.tar.gz" -C "$VIDEO_FIXTURES"
cp "$capture/replay.rs" "$checkout/lib/router/kv-indexer/src/qwen_video_replay.rs"
printf '\ninclude!("qwen_video_replay.rs");\n' >> "$checkout/lib/router/kv-indexer/src/mm_labels_tests.rs"
cd "$checkout"
cargo test --locked -p dynamo-kv-indexer --lib replay_qwen_video_events -- --ignored
```

`events-and-queries.tar.gz` has SHA256 `c8034e0babf63d0e5186fea1b5368d6335b7d50fdd95c353632dee9237ee9790`. It contains SGLang 1.0 and development captures, the token IDs, and two namespaces derived by Dynamo's `sglang_cache_scope::apply`. `results.json` records the per-case scores. Replay uses no model weights or GPU.
