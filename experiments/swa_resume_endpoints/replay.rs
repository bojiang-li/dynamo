use super::*;

#[tokio::test]
#[ignore = "checks predict-on-route against captured SWA eviction"]
async fn routed_prompt_is_not_proof_of_a_resident_window() {
    let root = PathBuf::from(std::env::var("SWA_EXPERIMENT").unwrap());
    let src = root.join("captures-rust");
    let engine: Value =
        serde_json::from_slice(&fs::read(src.join("expected.json")).unwrap()).unwrap();
    let fork: Vec<u32> = serde_json::from_value(engine["queries"]["fork"].clone()).unwrap();
    let mut rows = Vec::new();
    for threads in [1, 4] {
        let index = create_indexer_with_policy(
            SIZE,
            threads,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            &IndexerPolicy {
                primary: PrimaryRetention::EventDriven,
                side_ttl: Some(Duration::from_secs(60)),
            },
        );
        let mut sources: Vec<_> = [41, 42]
            .into_iter()
            .map(|id| {
                index.declare_swa_resume_layout(WorkerWithDpRank::new(id, 0));
                ZmqEventNormalizer::new(SIZE)
                    .with_idempotent_stores(true)
                    .with_swa_resume_endpoints(1)
            })
            .collect();
        let mut sequence = [0, 0];
        for stage in ["empty", "warm", "evicted"] {
            for (i, name) in ["a", "b"].into_iter().enumerate() {
                feed(
                    &index,
                    &mut sources[i],
                    &src.join(format!("{stage}-{name}-full.msgpack")),
                    41 + i as u64,
                    &mut sequence[i],
                )
                .await;
            }
        }
        index.flush().await;
        let before = lookup(&index, &fork).await;
        assert_eq!(before.0, [0, 96]);
        assert_eq!(before.1[0], 0);
        let blocks = compute_block_hash_for_seq(&fork[..128], SIZE, BlockHashOptions::default());
        let hashes = crate::prelude::compute_seq_hash_for_block(&blocks);
        index
            .record_hashed_routing_decision(WorkerWithDpRank::new(41, 0), blocks, hashes)
            .await
            .unwrap();
        index.flush().await;
        let after = lookup(&index, &fork).await;
        assert_eq!(
            after.0,
            [0, 96],
            "a route decision has no engine acknowledgement"
        );
        assert_eq!(
            after.1, before.1,
            "unacknowledged work cannot provide a transfer source"
        );
        rows.push(json!({"threads":threads, "before":before, "after_unacknowledged_route":after}));
    }
    fs::write(
        root.join("predicted-results.json"),
        serde_json::to_vec_pretty(&rows).unwrap(),
    )
    .unwrap();
}
use crate::prelude::{BlockHashOptions, compute_block_hash_for_seq};
use dynamo_kv_events::zmq_wire::{ZmqEventNormalizer, decode_event_batch};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

const SIZE: u32 = 16;

async fn feed(
    index: &Indexer,
    normalizer: &mut ZmqEventNormalizer,
    file: &Path,
    id: u64,
    sequence: &mut u64,
) {
    let worker = WorkerWithDpRank::new(id, 0);
    let raw = decode_event_batch(&fs::read(file).unwrap()).unwrap();
    for item in raw.events {
        if let Ok(accepted) = normalizer.preprocess_with_reason(item, worker) {
            *sequence += 1;
            if let Some(event) = normalizer
                .normalize_preprocessed(accepted, *sequence, worker)
                .and_then(|p| p.into_router_event())
            {
                index.apply_event_routed(event).await.unwrap();
            }
        }
    }
}

async fn lookup(index: &Indexer, tokens: &[u32]) -> ([usize; 2], [usize; 2]) {
    let blocks = compute_block_hash_for_seq(tokens, SIZE, BlockHashOptions::default());
    let detail = index
        .find_tiered_matches_with_options(
            blocks,
            LowerTierQueryOptions {
                retain_kv_transfer_chain: true,
            },
        )
        .await
        .unwrap();
    let mut scores = [0, 0];
    let mut hints = [0, 0];
    for (i, id) in [41, 42].into_iter().enumerate() {
        let worker = WorkerWithDpRank::new(id, 0);
        scores[i] = detail
            .device
            .overlap_scores
            .scores
            .get(&worker)
            .copied()
            .unwrap_or(0) as usize
            * SIZE as usize;
        hints[i] = detail
            .device
            .kv_transfer_candidates
            .as_ref()
            .into_iter()
            .flat_map(|c| c.owner_prefix_blocks.iter())
            .filter(|(source, _)| {
                *source == crate::kv_hints::KvTransferCandidateSource::Worker(worker)
            })
            .map(|(_, blocks)| blocks * SIZE as usize)
            .max()
            .unwrap_or(0);
    }
    (scores, hints)
}

async fn verify_queries(
    index: &Indexer,
    mode: &str,
    stage: &str,
    engine: &Value,
    queries: &Value,
) -> usize {
    let mut checks = 0;
    for (name, tokens) in queries.as_object().unwrap() {
        let tokens: Vec<u32> = serde_json::from_value(tokens.clone()).unwrap();
        let expected: [usize; 2] = std::array::from_fn(|i| {
            let worker = if i == 0 { "a" } else { "b" };
            match mode {
                "declared-no-signal" | "declared-mamba" => 0,
                "legacy" => engine[name][worker]["full"].as_u64().unwrap() as usize,
                "mixed" if i == 1 => engine[name][worker]["full"].as_u64().unwrap() as usize,
                _ => engine[name][worker]["usable"].as_u64().unwrap() as usize,
            }
        });
        let (scores, hints) = lookup(index, &tokens).await;
        assert_eq!(scores, expected, "overlap {mode} {stage} {name}");
        assert_eq!(hints, expected, "transfer hints {mode} {stage} {name}");
        checks += 1;
    }
    checks
}

fn declared(mode: &str, i: usize) -> bool {
    mode != "legacy" && !(mode == "mixed" && i == 1)
}

#[tokio::test]
#[ignore = "reads real SGLang dense events, window endpoint deltas and native tree results"]
async fn replay_swa_endpoints_from_native_engines() {
    let root = PathBuf::from(std::env::var("SWA_EXPERIMENT").unwrap());
    let mut results = vec![];
    for backend in ["python", "rust"] {
        let src = root.join(format!("captures-{backend}"));
        let expected: Value =
            serde_json::from_slice(&fs::read(src.join("expected.json")).unwrap()).unwrap();
        for threads in [1, 4] {
            for mode in [
                "swa",
                "legacy",
                "declared-no-signal",
                "declared-mamba",
                "mixed",
            ] {
                let index = create_indexer(SIZE, threads);
                let mut normalizers: Vec<_> = (0..2)
                    .map(|i| {
                        let base = ZmqEventNormalizer::new(SIZE).with_idempotent_stores(true);
                        if !declared(mode, i) {
                            return base;
                        }
                        let worker = WorkerWithDpRank::new(41 + i as u64, 0);
                        if mode == "declared-mamba" {
                            index.declare_recurrent_layout(worker);
                            base.with_recurrent_groups(Some(vec![1]))
                        } else {
                            index.declare_swa_resume_layout(worker);
                            base.with_swa_resume_endpoints(1)
                        }
                    })
                    .collect();
                let mut sequences = [0, 0];
                for stage in expected["stages"].as_array().unwrap() {
                    let name = stage["stage"].as_str().unwrap();
                    for (i, worker) in ["a", "b"].into_iter().enumerate() {
                        let suffix = if mode == "declared-no-signal" {
                            "dense"
                        } else {
                            "full"
                        };
                        let file = src.join(format!("{name}-{worker}-{suffix}.msgpack"));
                        feed(
                            &index,
                            &mut normalizers[i],
                            &file,
                            41 + i as u64,
                            &mut sequences[i],
                        )
                        .await;
                    }
                    index.flush().await;
                    let n =
                        verify_queries(&index, mode, name, &stage["queries"], &expected["queries"])
                            .await;
                    let fork: Vec<u32> =
                        serde_json::from_value(expected["queries"]["fork"].clone()).unwrap();
                    let (scores, hints) = lookup(&index, &fork).await;
                    let mut peer = false;
                    if mode == "swa" && ["evicted", "restored", "clear-a"].contains(&name) {
                        let recovered = create_indexer(SIZE, threads);
                        for id in [41, 42] {
                            recovered.declare_swa_resume_layout(WorkerWithDpRank::new(id, 0));
                        }
                        for event in index.dump_events().await.unwrap() {
                            recovered.apply_event_routed(event).await.unwrap();
                        }
                        recovered.flush().await;
                        verify_queries(
                            &recovered,
                            mode,
                            name,
                            &stage["queries"],
                            &expected["queries"],
                        )
                        .await;
                        peer = true;
                    }
                    results.push(json!({"engine":backend,"threads":threads,"mode":mode,"stage":name,"queries":n,
                        "fork_scores":scores,"fork_transfer_hints":hints,"peer_snapshot_verified":peer}));
                }
            }
        }
    }
    fs::write(
        root.join("prototype-results.json"),
        serde_json::to_vec_pretty(&results).unwrap(),
    )
    .unwrap();
}

#[tokio::test]
#[ignore = "consumes authoritative SGLang snapshots after an intentionally missed checkpoint batch"]
async fn fence_lost_swa_endpoint_delta_until_snapshot() {
    let root = PathBuf::from(std::env::var("SWA_EXPERIMENT").unwrap());
    let mut reports = vec![];
    for threads in [1, 4] {
        let src = root.join("captures-rust");
        let engine: Value =
            serde_json::from_slice(&fs::read(src.join("expected.json")).unwrap()).unwrap();
        let fork: Vec<u32> = serde_json::from_value(engine["queries"]["fork"].clone()).unwrap();
        let leaf: Vec<u32> = serde_json::from_value(engine["queries"]["a-leaf"].clone()).unwrap();
        let mut sources: Vec<_> = (0..2)
            .map(|_| {
                ZmqEventNormalizer::new(SIZE)
                    .with_idempotent_stores(true)
                    .with_swa_resume_endpoints(1)
            })
            .collect();
        let index = create_indexer(SIZE, threads);
        let mut sequence = [0, 0];
        for (i, id) in [41, 42].into_iter().enumerate() {
            index.declare_swa_resume_layout(WorkerWithDpRank::new(id, 0));
            for stage in ["empty", "warm"] {
                let name = if i == 0 { "a" } else { "b" };
                feed(
                    &index,
                    &mut sources[i],
                    &src.join(format!("{stage}-{name}-full.msgpack")),
                    id,
                    &mut sequence[i],
                )
                .await;
            }
        }
        index.flush().await;
        // The A removal was lost. The dense stream contains no evidence of it.
        assert_eq!(lookup(&index, &fork).await, ([128, 96], [128, 96]));
        match &index {
            Indexer::Single { lower_tier, .. } | Indexer::Concurrent { lower_tier, .. } => {
                lower_tier
                    .group_residency()
                    .clear_worker(WorkerWithDpRank::new(41, 0));
            }
            _ => unreachable!(),
        }
        assert_eq!(lookup(&index, &fork).await, ([0, 96], [0, 96]));
        assert_eq!(lookup(&index, &leaf).await, ([0, 96], [0, 96]));
        // Reset the source's duplicate tracker before accepting an authoritative
        // full endpoint snapshot. Dense placement remains independently valid.
        sources[0] = ZmqEventNormalizer::new(SIZE)
            .with_idempotent_stores(true)
            .with_swa_resume_endpoints(1);
        let snapshot = src.join("evicted-a-snapshot.msgpack");
        feed(&index, &mut sources[0], &snapshot, 41, &mut sequence[0]).await;
        let n = verify_queries(
            &index,
            "swa",
            "gap-resnapshot",
            &engine["stages"][2]["queries"],
            &engine["queries"],
        )
        .await;
        assert_eq!(lookup(&index, &leaf).await, ([224, 96], [224, 96]));
        feed(&index, &mut sources[0], &snapshot, 41, &mut sequence[0]).await;
        verify_queries(
            &index,
            "swa",
            "duplicate-snapshot",
            &engine["stages"][2]["queries"],
            &engine["queries"],
        )
        .await;
        reports.push(json!({"index_threads":threads,"missed_removal_fork":[128,96],"fenced_fork":[0,96],
           "fenced_unaffected_a_leaf":[0,96],"after_snapshot_a_leaf":[224,96],"snapshot_queries":n,"duplicate_checked":true}));
    }
    fs::write(
        root.join("fence-results.json"),
        serde_json::to_vec_pretty(&reports).unwrap(),
    )
    .unwrap();
}
