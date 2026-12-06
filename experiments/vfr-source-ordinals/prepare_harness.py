"""Materialize the two runnable decoder modules from a pinned Dynamo checkout."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parent
base_ref = "4a4c4b817c76b36a04319729f190b22da36f1b85"
decoder_path = "lib/frontend/preprocessor/src/media/decoders/video.rs"
source = subprocess.check_output(["git", "show", f"{base_ref}:{decoder_path}"], cwd=root).decode()
with tempfile.TemporaryDirectory() as scratch:
    original = Path(scratch) / "original.rs"
    patched = Path(scratch) / "patched.rs"
    original.write_text(source)
    subprocess.run(["patch", "-s", "-o", str(patched), str(original)], cwd=scratch,
                   input=(root / "decoder.patch").read_bytes(), check=True)
    candidate = patched.read_text()

# Use file input on macOS instead of Linux memfd. All production sampling,
# FFmpeg packet handling, timestamps, conversion and RGB copies remain intact.
for name, code in [("base", source), ("candidate", candidate)]:
    funcs = code[code.index("/// Small time buffer"):code.index("impl Decoder for VideoDecoder")]
    start = funcs.index("    host_fault.then(|| {")
    end = funcs.index("    let mut input = ffmpeg_next::format::input(&fd_path)", start)
    imports = funcs[funcs.index("    use ffmpeg_next::codec::context::Context;"):funcs.index("    let mut mem_file")]
    funcs = funcs[:start] + """    host_fault.then(|| anyhow::anyhow!("FFmpeg failed to {action}: {error}"))
}
pub(crate) fn decode_video(config: &VideoDecoder, fd_path: &str) -> Result<(VideoMetadata, Vec<u8>)> {
""" + imports + funcs[end:]
    start = funcs.index("    let shape = (num_frames_decoded")
    meta = funcs.index("VideoMetadata {", start)
    funcs = funcs[:start] + "    Ok((" + funcs[meta:].replace("    }));\n    Ok(decoded)", "    }, all_frames))")
    # serde_json can serialize both modules without exposing extra methods.
    prefix = """use anyhow::Result;
use ffmpeg_next::Rational;
use serde::{Deserialize, Serialize};
use video_rs::Time;
use super::VideoDecoder;
"""
    (root / f"harness/src/{name}.rs").write_text(prefix + funcs)
