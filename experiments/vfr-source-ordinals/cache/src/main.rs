use anyhow::Result;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
struct Clock {
    source_fps: f64,
    source_duration: f64,
    sampled_timestamps: Vec<f64>,
}

#[derive(Serialize, Deserialize)]
struct Exact {
    #[serde(flatten)]
    clock: Clock,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    sampled_frame_indices: Option<Vec<u64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source_frame_count: Option<u64>,
}

#[derive(Serialize)]
struct ExplicitNulls {
    #[serde(flatten)]
    clock: Clock,
    sampled_frame_indices: Option<Vec<u64>>,
    source_frame_count: Option<u64>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Probe {
    Legacy(Clock),
    Candidate(Exact),
    Nulls(ExplicitNulls),
}

enum DecodedMediaMetadata {
    Video(Probe),
    #[allow(dead_code)]
    Image,
}

enum DataType {
    UINT8,
}

struct MediaTensorInfo {
    shape: Vec<usize>,
    dtype: DataType,
    metadata: Option<DecodedMediaMetadata>,
}

// These definitions come from the pinned Dynamo revision.
include!("hash.rs");
include!("wire.rs");

fn clock() -> Clock {
    Clock {
        source_fps: 10.0,
        source_duration: 1.0,
        sampled_timestamps: vec![0.0, 0.5, 0.9],
    }
}

fn candidate(indices: Option<Vec<u64>>, count: Option<u64>) -> Probe {
    Probe::Candidate(Exact {
        clock: clock(),
        sampled_frame_indices: indices,
        source_frame_count: count,
    })
}

fn key(probe: Probe, pixels: &[u8]) -> Result<u64> {
    let info = MediaTensorInfo {
        shape: vec![3, 32, 32, 3],
        dtype: DataType::UINT8,
        metadata: Some(DecodedMediaMetadata::Video(probe)),
    };
    hash_video_content(&info, pixels)
}

fn main() -> Result<()> {
    let pixels: Vec<u8> = (0..3 * 32 * 32 * 3).map(|i| (i % 127) as u8).collect();
    let original_wire = DecodedVideoMetadata {
        source_fps: 10.0,
        source_duration: 1.0,
        sampled_timestamps: vec![0.0, 0.5, 0.9],
    };
    let legacy_bytes = serde_json::to_vec(&original_wire)?;
    let parsed: Exact = serde_json::from_slice(&legacy_bytes)?;
    assert!(parsed.sampled_frame_indices.is_none() && parsed.source_frame_count.is_none());
    assert_eq!(legacy_bytes, serde_json::to_vec(&parsed)?);

    let old = key(Probe::Legacy(clock()), &pixels)?;
    let absent = key(Probe::Candidate(parsed), &pixels)?;
    let null = key(Probe::Nulls(ExplicitNulls {
        clock: clock(),
        sampled_frame_indices: None,
        source_frame_count: None,
    }), &pixels)?;
    let exact = key(candidate(Some(vec![0, 3, 4]), Some(5)), &pixels)?;
    let indices_only = key(candidate(Some(vec![0, 3, 4]), None), &pixels)?;
    let other_indices = key(candidate(Some(vec![0, 2, 4]), Some(5)), &pixels)?;
    let other_count = key(candidate(Some(vec![0, 3, 4]), Some(6)), &pixels)?;

    let new_bytes = serde_json::to_vec(&candidate(Some(vec![0, 3, 4]), Some(5)))?;
    let parsed_by_old: DecodedVideoMetadata = serde_json::from_slice(&new_bytes)?;
    assert_eq!(serde_json::to_vec(&parsed_by_old)?, legacy_bytes);
    assert_eq!(old, absent);
    let distinct = std::collections::HashSet::from([old, null, exact, indices_only, other_indices, other_count]);
    assert_eq!(distinct.len(), 6);
    println!("legacy={old:016x} absent={absent:016x} null={null:016x} exact={exact:016x} changed_indices={other_indices:016x} changed_count={other_count:016x} indices_without_count={indices_only:016x}");
    Ok(())
}
