# VFR source frame evidence for Dynamo #20113

This experiment uses Dynamo commit `4a4c4b817c76b36a04319729f190b22da36f1b85` and FFmpeg 9.1 on an Apple Silicon Mac. It compares the existing Rust decoder with an instrumented copy of the same code. The FFmpeg demux, packet handling, frame receive and flush, selection, timestamps and RGB conversion come from the pinned decoder. The harness opens a file path directly and returns the RGB buffer to the test in place of Linux memfd staging and Dynamo tensor wrapping.

The six 32 × 32 VP9 clips comprise three timelines, each muxed as MP4 and WebM. Each source frame is a different shade. Independent full decodes with PyAV 19.0.2 give the complete sequence of colors, times and container counts in `fixtures/reference.jsonl`. The checked-in fixture generator can recreate these inputs.

| Input | Requested | Source ordinals | Presentation times in seconds | Container frame count |
| --- | --- | --- | --- | --- |
| Nonuniform MP4 | 3 | 0, 3, 4 | 0, 0.5, 0.9 | 5 |
| Same stream in WebM | 3 | 0, 3, 4 | 0, 0.5, 0.9 | unavailable |
| Nonuniform MP4 | 1 | 3 | 0.5 | 5 |
| Same stream in WebM | 1 | 3 | 0.5 | unavailable |

All 12 base and candidate comparisons preserved RGB bytes, presentation timestamps, source FPS and duration. The one-sample case stopped at ordinal 3 with a fifth frame still in the file. The probe counted each delivered frame before timestamp selection and recorded its ordinal only after successful RGB conversion. It exposed the container count only when positive and consistent with the observed prefix. The independent full decodes verified it for these fixtures. A missing count stays absent, including at early exit.

`decoder.patch` is the decoder-local experiment. It leaves integration with the wire format, router and worker for the design discussion. The separate `cache/` harness uses Dynamo's hash function and wire struct. Absent fields kept the old JSON and hash. Explicit nulls, changing the exact indices alone, and changing the count alone each changed the hash for identical RGB and timestamps. The old wire struct read the extended payload. The old worker normalizer kept its legacy output of indices [0, 5, 9] and total 10 for both supported metadata envelopes. This test exercised metadata handling only.

## Reproduce

From this directory in a checkout that includes the pinned commit, use Python 3, Rust and the FFmpeg 9.1 development libraries. Cargo uses pkg-config to locate FFmpeg.

```sh
python3 prepare_harness.py
cargo build --locked --manifest-path harness/Cargo.toml
python3 verify.py harness/target/debug/dynamo-source-frame-probe
cargo run --locked --manifest-path cache/Cargo.toml
python3 cache/check_legacy_worker.py ../../components/src/dynamo/common/multimodal/video_loader.py
```

The JSON outputs from this run are in `result.json` and `cache/results.json`.
