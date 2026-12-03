#[tokio::test]
#[ignore = "requires the captured alias-observation fixture"]
async fn exercise_proposed_alias_observations_in_real_dynamo_indexes() {
    use crate::kv_hints::KvTransferCandidateSource;
    use crate::native_block_ids::NativeBlockIds;
    use serde_json::{Value, json};
    use std::collections::HashMap;
    use std::path::PathBuf;

    fn fresh() -> Indexes {
        Indexes {
            radix: crate::RadixTree::new(),
            crtc: ThreadPoolIndexer::new(ConcurrentRadixTreeCompressed::new(), 2, 8),
        }
    }
    fn query(spec: &Value) -> Vec<LocalBlockHash> {
        let mut tokens: Vec<u32> = (10..18).collect();
        for label in spec["labels"].as_array().unwrap() {
            let hash = u64::from_str_radix(label.as_str().unwrap(), 16).unwrap();
            tokens.extend([pad_value_for_mm_hash(hash); 8]);
        }
        tokens.extend(
            spec["tail"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32),
        );
        compute_block_hash_for_seq(
            &tokens,
            8,
            BlockHashOptions {
                cache_namespace: spec["scope"].as_str(),
                ..Default::default()
            },
        )
    }
    async fn restore_indexes(idx: &Indexes) -> Indexes {
        let mut restored = fresh();
        let radix = idx.radix.dump_tree_as_events();
        let crtc = KvIndexerInterface::dump_events(&idx.crtc).await.unwrap();
        for event in round_trip(radix) {
            restored.radix.apply_event(event).unwrap();
        }
        for event in round_trip(crtc) {
            restored.crtc.apply_event_and_wait(event).await.unwrap();
        }
        restored
    }
    fn round_trip(snapshot: Vec<RouterEvent>) -> Vec<RouterEvent> {
        serde_json::from_slice(&serde_json::to_vec(&snapshot).unwrap()).unwrap()
    }
    async fn scores(gpu: &Indexes, host: &Indexes, q: &[LocalBlockHash]) -> [u32; 4] {
        let device = gpu.scores(q, &[42, 43]).await;
        let cpu = host.scores(q, &[42, 43]).await;
        [device[0], device[1], cpu[0], cpu[1]]
    }
    let root = PathBuf::from(std::env::var("ALIAS_V2_TAPE").unwrap());
    for mode in [
        "normal",
        "bounded",
        "gap",
        "unsupported",
        "recovered",
        "mixed",
    ] {
        let input: Value =
            serde_json::from_slice(&std::fs::read(root.join(format!("{mode}.json"))).unwrap())
                .unwrap();
        let mut gpu = fresh();
        let mut host = fresh();
        let mut normalizers = HashMap::new();
        let mut seq = 0u64;
        let mut report = Vec::new();
        let legacy_ids = NativeBlockIds::default();
        let queries: Vec<_> = input["queries"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), query(v)))
            .collect();
        for row in input["steps"].as_array().unwrap() {
            let step = row["step"].as_str().unwrap();
            let mut mismatches = Vec::new();
            for action in row["actions"].as_array().unwrap() {
                let owner = action["worker"].as_u64().unwrap();
                let route = action["route"].as_str().unwrap();
                let raw = &action["wire"];
                let bytes = rmp_serde::to_vec_named(&(0.0, vec![raw], None::<i32>)).unwrap();
                let wire = decode_event_batch(&bytes).unwrap().events.remove(0);
                let normalizer =
                    normalizers
                        .entry((owner, route.to_owned()))
                        .or_insert_with(|| {
                            ZmqEventNormalizer::new(8)
                                .with_engine_owned_mm_identity(true)
                                .with_mm_request_cache_scope(true)
                        });
                seq += 1;
                if let Some(event) = normalizer.normalize(wire, seq, worker(owner)) {
                    if raw["type"] == "AllBlocksCleared" {
                        gpu.apply(owner, &event).await;
                        host.apply(owner, &event).await;
                    } else if event.placement.tier == StorageTier::Device {
                        gpu.apply(owner, &event).await;
                        let routed = router_event(owner, &event);
                        legacy_ids.observe(&routed);
                        if let Some(update) = &event.block_id_mapping {
                            for pair in &update.stored {
                                let mut actual = None;
                                legacy_ids.resolve_into(
                                    KvTransferCandidateSource::Worker(worker(owner)),
                                    &[pair.routing],
                                    &mut actual,
                                );
                                let actual = actual.and_then(|mut x| x.remove(0));
                                if actual != Some(pair.native) {
                                    mismatches.push(json!({"expected_native":pair.native,"actual":actual,"route":pair.routing}));
                                }
                            }
                        }
                    } else {
                        host.apply(owner, &event).await;
                    }
                }
            }
            let mut before = serde_json::Map::new();
            for (name, q) in &queries {
                before.insert(name.to_owned(), json!(scores(&gpu, &host, q).await));
            }
            if [
                "b-warm",
                "host-after-request",
                "changed-content-same-url",
                "remove-old-physical-variant",
                "device-evict",
            ]
            .contains(&step)
            {
                gpu = restore_indexes(&gpu).await;
                host = restore_indexes(&host).await;
                for (name, q) in &queries {
                    assert_eq!(
                        before[name],
                        json!(scores(&gpu, &host, q).await),
                        "{mode}/{step}/{name}"
                    );
                }
            }
            for norm in normalizers.values_mut() {
                let snap = norm.snapshot().unwrap();
                *norm = ZmqEventNormalizer::restore_snapshot(&snap, 8, true, true).unwrap();
            }
            report.push(
                json!({"step":step,"scores":before,"old_transfer_mapping_misses":mismatches}),
            );
        }
        std::fs::write(
            root.join(format!("{mode}-native.json")),
            serde_json::to_vec_pretty(&report).unwrap(),
        )
        .unwrap();
    }
}
