#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "measures three ways of scoring the same real SGLang radix walks"]
async fn measure_local_swa_score_paths() {
    use std::time::Instant;
    let root = PathBuf::from(std::env::var("SWA_PAGES").unwrap());
    let mut summary = Vec::new();
    for label in [
        "w32-b2-s128",
        "w128-b32-s128-unprobed",
        "w128-b4-s512",
        "w1024-b4-s4096",
    ] {
        let dir = root.join("captures-rust").join(label);
        let data: Value =
            serde_json::from_slice(&fs::read(dir.join("expected.json")).unwrap()).unwrap();
        let workers = [WorkerWithDpRank::new(41, 0), WorkerWithDpRank::new(42, 0)];
        let windows = data["window"].as_u64().unwrap().div_ceil(16) as usize;
        let probes: Vec<_> = data["queries"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(name, value)| {
                let tokens: Vec<u32> = serde_json::from_value(value.clone()).unwrap();
                (
                    name.clone(),
                    compute_block_hash_for_seq(&tokens, 16, BlockHashOptions::default()),
                )
            })
            .collect();
        for threads in [1, 4] {
            let dense = create_indexer(16, threads);
            let indexed = create_indexer(16, threads);
            let mut dense_src = [ZmqEventNormalizer::new(16), ZmqEventNormalizer::new(16)];
            let mut point_src: Vec<_> = workers
                .iter()
                .map(|&w| {
                    indexed.declare_swa_resume_layout(w);
                    ZmqEventNormalizer::new(16).with_swa_resume_endpoints(1)
                })
                .collect();
            let mut pages = [HashSet::new(), HashSet::new()];
            let mut dense_ids = [0, 0];
            let mut point_ids = [0, 0];
            for state in ["empty", "warm", "evicted"] {
                for (i, name) in ["a", "b"].iter().enumerate() {
                    ingest(
                        &dense,
                        &mut dense_src[i],
                        &dir,
                        state,
                        name,
                        workers[i],
                        &mut dense_ids[i],
                        &mut pages[i],
                    )
                    .await;
                    let batch = decode_event_batch(
                        &fs::read(dir.join(format!("{state}-{name}-full.msgpack"))).unwrap(),
                    )
                    .unwrap();
                    for raw in batch.events {
                        let Ok(raw) = point_src[i].preprocess_with_reason(raw, workers[i]) else {
                            continue;
                        };
                        point_ids[i] += 1;
                        if let Some(event) = point_src[i]
                            .normalize_preprocessed(raw, point_ids[i], workers[i])
                            .and_then(|x| x.into_router_event())
                        {
                            indexed.apply_event_routed(event).await.unwrap();
                        }
                    }
                }
            }
            dense.flush().await;
            indexed.flush().await;
            let oracle = &data["stages"][2]["expected"];
            let mut times = [Vec::new(), Vec::new(), Vec::new()];
            for round in 0..33 {
                for j in 0..probes.len() {
                    let (name, keys) = &probes[(j + 11 * round) % probes.len()];
                    for k in 0..3 {
                        let variant = (k + round + j) % 3;
                        let input = keys.clone();
                        let start = Instant::now();
                        let scores: Vec<usize> = match variant {
                            0 | 1 => {
                                let id = if variant == 0 { &dense } else { &indexed };
                                let raw = id.find_match_details(input).await.unwrap();
                                workers
                                    .iter()
                                    .map(|w| {
                                        raw.overlap_scores.scores.get(w).copied().unwrap_or(0)
                                            as usize
                                    })
                                    .collect()
                            }
                            _ => {
                                let mut walk = Visited::default();
                                let (raw, walk) = match &dense {
                                    Indexer::Single { primary, .. } => primary
                                        .find_match_details_with_observer(input, false, walk)
                                        .await
                                        .unwrap(),
                                    Indexer::Concurrent { primary, .. } => {
                                        let raw = primary
                                            .backend()
                                            .find_match_details_impl_with_observer(
                                                &input, false, false, &mut walk,
                                            );
                                        (raw, walk)
                                    }
                                    _ => unreachable!(),
                                };
                                workers
                                    .iter()
                                    .enumerate()
                                    .map(|(i, w)| {
                                        let end =
                                            raw.overlap_scores.scores.get(w).copied().unwrap_or(0)
                                                as usize;
                                        latest_confirmed(&walk.0, end, windows, &pages[i]).0
                                    })
                                    .collect()
                            }
                        };
                        let nanos = start.elapsed().as_nanos() as u64;
                        for i in 0..2 {
                            let expected = oracle[name][i]
                                [if variant == 0 { "full" } else { "usable" }]
                            .as_u64()
                            .unwrap();
                            assert_eq!(
                                scores[i] * 16,
                                expected as usize,
                                "{label} {name} {variant}"
                            );
                        }
                        if round >= 3 {
                            times[variant].push(nanos);
                        }
                        std::hint::black_box(scores);
                    }
                }
            }
            for (i, items) in times.iter_mut().enumerate() {
                items.sort_unstable();
                let method = ["dense", "indexed_endpoints", "scan_page_presence"][i];
                summary.push(json!({"case":label,"indexer_threads":threads,"method":method,
                    "requests":items.len(),"p50_ns":items[items.len()/2],"p95_ns":items[items.len()*95/100],"p99_ns":items[items.len()*99/100]}));
            }
        }
    }
    fs::write(
        root.join("score-path-latency.json"),
        serde_json::to_vec_pretty(&summary).unwrap(),
    )
    .unwrap();
}
