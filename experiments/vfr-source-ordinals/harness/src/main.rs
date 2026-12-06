mod base;
mod candidate;

use anyhow::Result;
use serde_json::json;

struct Limits {
    max_alloc: Option<u64>,
}

struct VideoDecoder {
    num_frames: Option<u64>,
    max_frames: Option<u64>,
    fps: Option<f64>,
    strict: bool,
    limits: Limits,
}

fn main() -> Result<()> {
    ffmpeg_next::init()?;
    let args: Vec<_> = std::env::args().collect();
    let samples = args[2].parse()?;
    let decoder = VideoDecoder {
        num_frames: Some(samples),
        max_frames: None,
        fps: None,
        strict: args.get(3).map(String::as_str) != Some("lenient"),
        limits: Limits { max_alloc: None },
    };
    let (original, base_rgb) = base::decode_video(&decoder, &args[1])?;
    let (exact, new_rgb) = candidate::decode_video(&decoder, &args[1])?;
    assert_eq!(base_rgb, new_rgb);
    assert_eq!(original.sampled_timestamps, exact.sampled_timestamps);
    assert_eq!(original.source_duration, exact.source_duration);
    assert_eq!(original.source_fps, exact.source_fps);
    let frame_size = new_rgb.len() / exact.sampled_timestamps.len();
    let colors: Vec<_> = new_rgb.chunks_exact(frame_size).map(|rgb| rgb[0]).collect();
    println!("{}", json!({"file":args[1],"samples":samples,"rgb_bytes_equal":base_rgb.len(),"colors":colors,"base":original,"candidate":exact}));
    Ok(())
}
