// SPDX-FileCopyrightText: Copyright (c) 2026 Bojiang Li
// SPDX-License-Identifier: Apache-2.0

#[tokio::test]
#[ignore = "replays an external SGLang Qwen3-VL capture"]
async fn replay_qwen_video_events() {
    use serde_json::Value;
    use std::path::PathBuf;

    let root = PathBuf::from(std::env::var("VIDEO_FIXTURES").expect("extracted capture"));
    for mode in [
        "labels100",
        "token-labels100",
        "scoped-dev-labels100",
        "scoped-dev-token-labels100",
    ] {
        for case in [
            "triangle-full",
            "triangle-sparse",
            "shifted-time",
            "audio-longer",
            "uneven-seven",
            "wide-short",
            "volume-cap",
        ] {
            let dir = root.join(case);
            let spec: Value = serde_json::from_slice(
                &std::fs::read(dir.join(format!("{mode}-tokens.json"))).unwrap(),
            )
            .unwrap();
            let wire = std::fs::read(dir.join(format!("{mode}-native.msgpack"))).unwrap();
            let marker = spec["video_token_id"].as_u64().unwrap() as u32;
            let label = u64::from_str_radix(spec["routing_label"].as_str().unwrap(), 16).unwrap();
            let tokens = spec["router"].as_array().unwrap();
            let namespace = spec["request_scopes"].get(0).and_then(Value::as_str);
            let other_namespace = spec["request_scopes"].get(1).and_then(Value::as_str);
            let query = |label: u64, namespace: Option<&str>| {
                let ids: Vec<_> = tokens
                    .iter()
                    .map(|value| {
                        let token = u32::try_from(value.as_u64().unwrap()).unwrap();
                        if token == marker {
                            pad_value_for_mm_hash(label)
                        } else {
                            token
                        }
                    })
                    .collect();
                compute_block_hash_for_seq(
                    &ids,
                    BLOCK as u32,
                    BlockHashOptions {
                        cache_namespace: namespace,
                        ..Default::default()
                    },
                )
            };
            let expected = u32::try_from(tokens.len() / BLOCK).unwrap();
            for (engine_owned, scoped) in [(false, false), (true, false), (true, true)] {
                let mut normalizer = ZmqEventNormalizer::new(BLOCK as u32)
                    .with_video_token_id(Some(marker))
                    .with_engine_owned_mm_identity(engine_owned)
                    .with_mm_request_cache_scope(scoped);
                let mut indexes = Indexes::new();
                for (i, raw) in decode_event_batch(&wire)
                    .unwrap()
                    .events
                    .into_iter()
                    .enumerate()
                {
                    if let Some(event) = normalizer.normalize(raw, i as u64 + 1, worker(42)) {
                        indexes.apply(42, &event).await;
                    }
                }
                // Indexes::scores checks the single-threaded radix tree and the concurrent index agree.
                let got = indexes.scores(&query(label, namespace), &[42]).await[0];
                let eligible = mode.starts_with("scoped-dev-") && engine_owned && scoped;
                assert_eq!(got, if eligible { expected } else { 0 }, "{mode}, {case}");
                assert_eq!(
                    indexes
                        .scores(&query(label ^ 0x01ab_cdef, namespace), &[42])
                        .await[0],
                    0
                );
                if other_namespace.is_some() {
                    assert_eq!(
                        indexes.scores(&query(label, other_namespace), &[42]).await[0],
                        0
                    );
                }
            }
        }
    }
}
