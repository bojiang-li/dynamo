# Long-context reuse observations

This CPU experiment compares three encodings of a warm multimodal-alias observation. SGLang's native Python radix matches the entire prompt with a second set of labels and emits zero new physical store events. Sixteen tokens form a page. The 32K input repeats one image under two distinct labels. The 128K input contains four media spans, including a repeated image, with boundaries inside pages.

| Input tokens | Full page data | Tail and media ranges | Tail and frontend hashes | Matched pages in each Dynamo index |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 16,592 B | 122 B | 2,151 B | 256 / 256 |
| 16,384 | 64,544 B | 123 B | 8,295 B | 1,024 / 1,024 |
| 32,768 | 128,510 B | 144 B | 16,487 B | 2,048 / 2,048 |
| 131,072 | 510,618 B | 192 B | 65,641 B | 8,192 / 8,192 |

The first column of byte counts uses positional MessagePack records containing a native page ID, original tokens, and local media spans. The second sends the physical tail, page count, request routing namespace, and absolute media ranges. Its receiver retains the source worker's original page tokens and native parent links from physical store events. It walks from the confirmed tail and projects spans onto those pages. Removing one middle parent suppresses the entire projection at each tested length.

The third encodes eight little-endian bytes per request-side local block hash plus a small header. It requires authoritative matching between the actual physical tail and that request, and a native parent map. The Rust receiver independently assembles a complete placement event from those inputs. For both aliases the test compares that event, including each native-to-routing mapping, with the canonical normalizer event, and applies it to a separate pair of radix and compressed indexes.

At 128K, the Python history in the second option retained 7,929,014 bytes, measured with tracemalloc after decoding the physical MessagePack frame, dropping the outer representation and collecting garbage. The third option's 8,192-entry native parent map serialized to 147,451 bytes. These measurements describe different representations. The request-side hashes also need to reach the observer, and each option requires pairing the observation with the correct worker and placement lifetime. This fixture does not measure serving throughput.

The short timeline also reconstructs every full observation in the sibling fixtures, including removal, reordered aliases, and mixed-version workers. Across its 15 ordinary observations the original dictionary frames used 7,482 bytes and the compact frames used 1,822. The three mixed-worker observations used 1,407 and 354 bytes.

## Reproduce

Use the environment and source revisions in the [parent experiment](../README.md). The SGLang producer here used `e22cfac05fb082cb8c0451f0a3ec965eee204473`. It only needs CPU. The receiver uses this fork's Dynamo checkout based on `63e1ca84878178ff9c48f6bb75d6aea5a4850510`.

From the Dynamo checkout, with SGLang available in the Python environment:

```bash
python experiments/sglang_mm_aliases/compact/short_trace.py
python experiments/sglang_mm_aliases/compact/long_trace.py
export ALIAS_LONG_TAPE="$PWD/experiments/sglang_mm_aliases/compact/long-data"
cargo test --locked -p dynamo-kv-indexer --lib long_context_tail_observations_rebuild_the_canonical_index -- --ignored
```

The generator rebuilds the wire fixtures locally. [SGLang capture sizes](sizes.json) and [Dynamo index results](real-index-sizes.json) contain the recorded counts and diagnostic CPU timings.
