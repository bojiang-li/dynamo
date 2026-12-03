#[tokio::test]
#[ignore = "requires the generated long-context fixtures"]
async fn long_context_tail_observations_rebuild_the_canonical_index() {
    use dynamo_kv_events::event::{
        BlockIdMapping, BlockIdMappingUpdate, KvCacheEvent, KvCacheStoredBlockData,
    };
    use dynamo_kv_hashing::ExternalSequenceBlockHash;
    use serde_json::Value;
    use std::collections::HashMap;
    use std::path::PathBuf;
    struct PackedHashBytes<'a>(&'a [u8]);
    impl serde::Serialize for PackedHashBytes<'_> {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            serializer.serialize_bytes(self.0)
        }
    }
    fn path_from_tail(
        history: &HashMap<u64, Option<u64>>,
        tail: u64,
        n: usize,
    ) -> Option<Vec<u64>> {
        let mut current = Some(tail);
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let key = current?;
            let parent = *history.get(&key)?;
            out.push(key);
            current = parent;
        }
        if current.is_some() {
            return None;
        }
        out.reverse();
        Some(out)
    }
    use std::time::Instant;
    let root = PathBuf::from(std::env::var("ALIAS_LONG_TAPE").unwrap());
    let mut results = Vec::new();
    for n in [4096usize, 16384, 32768, 131072] {
        let mut indexes = Indexes {
            radix: crate::RadixTree::new(),
            crtc: ThreadPoolIndexer::new(ConcurrentRadixTreeCompressed::new(), 2, 16),
        };
        let mut queries = Vec::new();
        let mut parents = HashMap::<u64, Option<u64>>::new();
        let mut front_index = Indexes {
            radix: crate::RadixTree::new(),
            crtc: ThreadPoolIndexer::new(ConcurrentRadixTreeCompressed::new(), 2, 16),
        };
        for (i, alias) in ["a", "b"].into_iter().enumerate() {
            let case = root.join(n.to_string());
            let req: Value = serde_json::from_slice(
                &std::fs::read(case.join(format!("{alias}-query.json"))).unwrap(),
            )
            .unwrap();
            let mut tokens: Vec<_> = (0..n).map(|pos| 1000 + (pos as u32 * 37) % 51001).collect();
            for run in req["runs"].as_array().unwrap() {
                let start = run[0].as_u64().unwrap() as usize;
                let len = run[1].as_u64().unwrap() as usize;
                let label = u64::from_str_radix(run[2].as_str().unwrap(), 16).unwrap();
                tokens[start..start + len].fill(pad_value_for_mm_hash(label));
            }
            let q = compute_block_hash_for_seq(
                &tokens,
                16,
                BlockHashOptions {
                    cache_namespace: req["scope"].as_str(),
                    ..Default::default()
                },
            );
            assert_eq!(indexes.scores(&q, &[42]).await[0], 0);
            let mut decoder = ZmqEventNormalizer::new(16)
                .with_engine_owned_mm_identity(true)
                .with_mm_request_cache_scope(true);
            let raw = std::fs::read(case.join(format!("{alias}.msgpack"))).unwrap();
            let start = Instant::now();
            let batch = decode_event_batch(&raw).unwrap();
            assert_eq!(batch.events.len(), 1);
            let mut blocks = 0;
            let mut witness_bytes = 0;
            let mut parent_snapshot_bytes = 0;
            for raw in batch.events {
                let RawKvEvent::BlockStored {
                    ref block_hashes,
                    parent_block_hash,
                    ..
                } = raw
                else {
                    panic!("expected a store")
                };
                let native: Vec<u64> = block_hashes.iter().map(|h| h.into_u64()).collect();
                if alias == "a" {
                    let mut parent = parent_block_hash.map(|b| b.into_u64());
                    for &id in &native {
                        parents.insert(id, parent);
                        parent = Some(id);
                    }
                }
                let tail = *native.last().unwrap();
                let actor = path_from_tail(&parents, tail, n / 16).unwrap();
                assert_eq!(actor, native);
                let packed: Vec<u8> = q.iter().flat_map(|h| h.0.to_le_bytes()).collect();
                let message = rmp_serde::to_vec(&(
                    req["scope"].as_str().unwrap(),
                    tail,
                    16u32,
                    n / 16,
                    PackedHashBytes(&packed),
                ))
                .unwrap();
                witness_bytes = message.len();
                parent_snapshot_bytes = rmp_serde::to_vec(&parents).unwrap().len();
                let (
                    embedded_scope,
                    received_tail,
                    received_stride,
                    received_blocks,
                    received_bytes,
                ): (String, u64, u32, usize, Vec<u8>) = rmp_serde::from_slice(&message).unwrap();
                assert_eq!(embedded_scope, req["scope"].as_str().unwrap());
                assert_eq!(received_tail, tail);
                assert_eq!(received_stride, 16);
                assert_eq!(received_blocks, actor.len());
                assert_eq!(received_bytes.len(), 8 * received_blocks);
                let local: Vec<_> = received_bytes
                    .chunks_exact(8)
                    .map(|b| LocalBlockHash(u64::from_le_bytes(b.try_into().unwrap())))
                    .collect();
                let reference = decoder.normalize(raw, 1 + i as u64, worker(42)).unwrap();
                indexes.apply(42, &reference).await;
                let mut previous = 0x6d6d_5f72_6f6f_7421;
                let generated = local
                    .into_iter()
                    .map(|tokens_hash| {
                        previous = compute_next_seq_hash(previous, tokens_hash);
                        KvCacheStoredBlockData {
                            block_hash: ExternalSequenceBlockHash(previous),
                            tokens_hash,
                            mm_extra_info: None,
                        }
                    })
                    .collect::<Vec<_>>();
                blocks = generated.len();
                let mapped = actor
                    .into_iter()
                    .zip(&generated)
                    .map(|(native, canonical)| BlockIdMapping {
                        native: ExternalSequenceBlockHash(native),
                        routing: canonical.block_hash,
                    })
                    .collect();
                let mut reconstructed = PlacementEvent::local_gpu(
                    42,
                    KvCacheEvent {
                        event_id: 1 + i as u64,
                        dp_rank: 0,
                        data: KvCacheEventData::Stored(KvCacheStoreData {
                            parent_hash: None,
                            start_position: None,
                            blocks: generated,
                        }),
                    },
                );
                reconstructed.block_id_mapping = Some(BlockIdMappingUpdate {
                    stored: mapped,
                    removed: vec![],
                });
                assert_eq!(reconstructed, reference);
                front_index.apply(42, &reconstructed).await;
            }
            let elapsed = start.elapsed().as_secs_f64() * 1000.;
            assert_eq!(blocks, n / 16);
            queries.push(q);
            for q in &queries {
                assert_eq!(indexes.scores(q, &[42]).await[0] as usize, n / 16);
                assert_eq!(front_index.scores(q, &[42]).await[0] as usize, n / 16);
            }
            results.push(serde_json::json!({"tokens":n,"alias":alias,"matched_blocks":blocks,"two_reference_validations_ms":elapsed,"packed_frontend_hash_bytes":witness_bytes,"serialized_native_parent_map_bytes":parent_snapshot_bytes}));
        }
    }
    std::fs::write(
        root.join("real-index-sizes.json"),
        serde_json::to_vec_pretty(&results).unwrap(),
    )
    .unwrap();
}
