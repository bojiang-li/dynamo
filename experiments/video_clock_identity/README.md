# Video cache identity across track clocks

This experiment calls Dynamo's native FFmpeg decoder, hashes its output with `DecodedMediaData::compute_content_hash(true)`, and checks the RGB buffers byte for byte. All video files are synthetic VP9 clips. The same compressed video packets were copied into MP4 files with different track clocks or presentation starts.

| 25 fps input pair | At `4c1c6cc9` | With the follow-up |
| --- | --- | --- |
| 1 kHz and 90 kHz MP4 clocks | Same pixels, different content hashes | Same hash |
| Starts at 0 and 5 s on a 1 kHz clock | Same pixels, different content hashes | Same hash |
| Seven frames, packet-derived versus declared duration | Four samples hash differently. A strict request for all seven fails on the WebM | Same hash at four and seven samples |

For eight-fps video, the original PR already matches WebM and MP4. Both revisions distinguish a genuine extra 50 ns at the end of an MP4, even though the pixels and all sampled timestamps are identical. A lossy encode and a reversed frame sequence produce distinct RGB and distinct hashes. Each comparison checks four samples and the full clip.

## Reproduce

Check out either the original pull request head or the follow-up commit in a separate working tree. Set `cases` to the absolute path to this directory and run the following commands at the working tree root. The test requires the development dependencies for the `media-ffmpeg` and `mm-routing` features, including the FFmpeg VP9 decoder.

```sh
experiment=$(mktemp -d)
tar -xzf "$cases/media.tar.gz" -C "$experiment"
decoder=lib/frontend/preprocessor/src/media/decoders
cp "$cases/compare.rs" "$decoder/video_clock_comparison.rs"
cat >> "$decoder/video.rs" <<'RUST'

#[cfg(test)]
mod video_clock_comparison { include!("video_clock_comparison.rs"); }
RUST
PRECISION_ROOT="$experiment" PRECISION_VARIANT=local cargo test --locked \
  -p dynamo-preprocessor --lib --features media-ffmpeg,mm-routing \
  compare_native_precision_media -- --ignored --nocapture
```

The test writes `local-native.json` in the temporary directory. Each media record includes the content hash, RGB checksum, timestamps and duration, or the complete decoder error. Each pair records direct equality of both RGB buffers. The recorded runs use FFmpeg 9.1 on an ARM64 DGX Spark.
