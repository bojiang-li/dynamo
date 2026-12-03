#[test]
#[ignore = "reads VP9 video precision and content controls for real cache hashing"]
fn compare_native_precision_media() {
    use crate::media::{Decoder, EncodedMediaData};
    use dynamo_memory::actions::Slice;
    use dynamo_model_card::media_config::VideoDecoder;
    use std::{collections::BTreeMap, fs, path::PathBuf};
    use xxhash_rust::xxh3::xxh3_64;
    let root = PathBuf::from(std::env::var("PRECISION_ROOT").unwrap());
    let variant = std::env::var("PRECISION_VARIANT").unwrap();
    let files = [
        ("red.webm", 8),
        ("red-1k.mp4", 8),
        ("red-20m.mp4", 8),
        ("red-20m-longer.mp4", 8),
        ("lowquality.webm", 8),
        ("reverse.webm", 8),
        ("25fps.webm", 8),
        ("25fps-1k.mp4", 8),
        ("25fps-90k.mp4", 8),
        ("25fps-shift5.mp4", 8),
        ("25fps7.webm", 7),
        ("25fps7-1k.mp4", 7),
    ];
    let mut pixels = BTreeMap::new();
    let mut records = BTreeMap::new();
    for (name, all) in files {
        for samples in [4, all] {
            let decoder = VideoDecoder {
                num_frames: Some(samples),
                strict: true,
                ..Default::default()
            };
            let raw = fs::read(root.join("media").join(name)).unwrap();
            let id = format!("{name}-{samples}");
            let mut decoded = match decoder.decode(EncodedMediaData::from_bytes(raw)) {
                Ok(decoded) => decoded,
                Err(error) => {
                    records.insert(id,serde_json::json!({"source":name,"samples":samples,"error":format!("{error:#}")}));
                    continue;
                }
            };
            decoded.compute_content_hash(true);
            let metadata =
                serde_json::to_value(decoded.tensor_info.metadata.as_ref().unwrap()).unwrap();
            // DecodedMediaData owns the host allocation and stays alive through the copy.
            let rgb = unsafe { decoded.data.as_slice().unwrap() }.to_vec();
            records.insert(id.clone(),serde_json::json!({"source":name,"samples":samples,"hash":format!("{:016x}",decoded.content_hash.unwrap()),"rgb_xxh3":format!("{:016x}",xxh3_64(&rgb)),"metadata":metadata["Video"],"shape":decoded.tensor_info.shape}));
            pixels.insert(id, rgb);
        }
    }
    let pairs = [
        ("8fps remux", "red.webm", "red-1k.mp4", 8),
        ("different MP4 clocks", "red-1k.mp4", "red-20m.mp4", 8),
        (
            "one 50ns clock tick longer",
            "red-20m.mp4",
            "red-20m-longer.mp4",
            8,
        ),
        ("low-quality transcode", "red.webm", "lowquality.webm", 8),
        ("reversed frames", "red.webm", "reverse.webm", 8),
        ("25fps MP4 remux", "25fps-1k.mp4", "25fps-90k.mp4", 8),
        (
            "25fps positive stream offset",
            "25fps-1k.mp4",
            "25fps-shift5.mp4",
            8,
        ),
        (
            "25fps 8-frame estimated vs declared duration",
            "25fps.webm",
            "25fps-1k.mp4",
            8,
        ),
        (
            "25fps 7-frame estimated vs declared duration",
            "25fps7.webm",
            "25fps7-1k.mp4",
            7,
        ),
    ];
    let mut comparisons = Vec::new();
    for (category, left, right, all) in pairs {
        for n in [4, all] {
            let a = format!("{left}-{n}");
            let b = format!("{right}-{n}");
            let x = &records[&a];
            let y = &records[&b];
            if x.get("error").is_some() || y.get("error").is_some() {
                comparisons.push(serde_json::json!({"category":category,"left":a,"right":b,"left_error":x.get("error"),"right_error":y.get("error")}));
                continue;
            }
            let item = serde_json::json!({"category":category,"left":a,"right":b,"same_pixels":pixels[&a]==pixels[&b],
                "same_duration":x["metadata"]["source_duration"]==y["metadata"]["source_duration"],
                "same_timestamps":x["metadata"]["sampled_timestamps"]==y["metadata"]["sampled_timestamps"],
                "same_hash":x["hash"]==y["hash"]});
            println!("{variant}: {item}");
            comparisons.push(item);
        }
    }
    fs::write(
        root.join(format!("{variant}-native.json")),
        serde_json::to_vec_pretty(&serde_json::json!({"media":records,"pairs":comparisons}))
            .unwrap(),
    )
    .unwrap();
}
