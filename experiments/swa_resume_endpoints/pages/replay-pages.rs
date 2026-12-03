use super::*;
use crate::MatchObserver;
use crate::prelude::{BlockHashOptions, ExternalSequenceBlockHash, compute_block_hash_for_seq};
use dynamo_kv_events::zmq_wire::{RawKvEvent, ZmqEventNormalizer, decode_event_batch};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Default)]
struct Visited(Vec<Option<ExternalSequenceBlockHash>>);

impl MatchObserver for Visited {
    fn observe_worker(&mut self, _: WorkerWithDpRank) {}

    fn observe_block(&mut self, position: usize, hash: ExternalSequenceBlockHash) {
        if self.0.len() < position {
            self.0.resize(position, None);
        }
        if let Some(old) = self.0[position - 1] {
            assert_eq!(old, hash);
        }
        self.0[position - 1] = Some(hash);
    }
}

async fn original_walk(
    index: &Indexer,
    tokens: &[u32],
    size: u32,
) -> (crate::MatchDetails, Visited) {
    let keys = compute_block_hash_for_seq(tokens, size, BlockHashOptions::default());
    let mut observed = Visited::default();
    match index {
        Indexer::Single { primary, .. } => primary
            .find_match_details_with_observer(keys, true, observed)
            .await
            .unwrap(),
        Indexer::Concurrent { primary, .. } => {
            let raw = primary.backend().find_match_details_impl_with_observer(
                &keys,
                false,
                true,
                &mut observed,
            );
            (raw, observed)
        }
        _ => unreachable!(),
    }
}

fn latest_confirmed(
    chain: &[Option<ExternalSequenceBlockHash>],
    dense: usize,
    window_pages: usize,
    present: &HashSet<u64>,
) -> (usize, usize) {
    let mut end = dense;
    let mut membership_reads = 0;
    while end > 0 {
        let start = end.saturating_sub(window_pages);
        let mut first_gap = None;
        for i in (start..end).rev() {
            membership_reads += 1;
            if !chain
                .get(i)
                .and_then(|x| *x)
                .is_some_and(|h| present.contains(&h.0))
            {
                first_gap = Some(i);
                break;
            }
        }
        match first_gap {
            None => return (end, membership_reads),
            Some(gap) => end = gap,
        }
    }
    (0, membership_reads)
}

async fn ingest(
    index: &Indexer,
    source: &mut ZmqEventNormalizer,
    folder: &Path,
    stage: &str,
    name: &str,
    worker: WorkerWithDpRank,
    sequence: &mut u64,
    pages: &mut HashSet<u64>,
) {
    let events = |kind: &str| {
        decode_event_batch(
            &fs::read(folder.join(format!("{stage}-{name}-{kind}.msgpack"))).unwrap(),
        )
        .unwrap()
        .events
    };
    for item in events("dense") {
        let Ok(raw) = source.preprocess_with_reason(item, worker) else {
            continue;
        };
        *sequence += 1;
        if let Some(event) = source
            .normalize_preprocessed(raw, *sequence, worker)
            .and_then(|p| p.into_router_event())
        {
            index.apply_event_routed(event).await.unwrap();
        }
    }
    for item in events("pages") {
        match item {
            RawKvEvent::BlockStored { block_hashes, .. } => {
                for h in block_hashes {
                    assert!(pages.insert(h.into_u64()));
                }
            }
            RawKvEvent::BlockRemoved { block_hashes, .. } => {
                for h in block_hashes {
                    assert!(pages.remove(&h.into_u64()));
                }
            }
            other => panic!("unexpected page update {other:?}"),
        }
    }
}

#[tokio::test]
#[ignore = "replays separately signaled physical SWA pages through the actual dense tree walks"]
async fn compare_raw_pages_to_sglang_and_endpoint_publication() {
    let root = PathBuf::from(std::env::var("SWA_PAGES").unwrap());
    let mut results = Vec::new();
    let mut mismatches = Vec::new();
    for backend in ["rust", "python"] {
        let src = root.join(format!("captures-{backend}"));
        let manifest: Value =
            serde_json::from_slice(&fs::read(src.join("manifest.json")).unwrap()).unwrap();
        for case in manifest["complete"].as_array().unwrap() {
            let label = case.as_str().unwrap();
            let dir = src.join(label);
            let oracle: Value =
                serde_json::from_slice(&fs::read(dir.join("expected.json")).unwrap()).unwrap();
            let size = oracle["page_size"].as_u64().unwrap() as usize;
            let window = oracle["window"].as_u64().unwrap() as usize;
            let workers = [WorkerWithDpRank::new(41, 0), WorkerWithDpRank::new(42, 0)];
            for threads in [1, 4] {
                let index = create_indexer(size as u32, threads);
                let mut normalizers = [
                    ZmqEventNormalizer::new(size as u32),
                    ZmqEventNormalizer::new(size as u32),
                ];
                let mut sequences = [0, 0];
                let mut pages = [HashSet::new(), HashSet::new()];
                for stage in oracle["stages"].as_array().unwrap() {
                    let name = stage["name"].as_str().unwrap();
                    for (i, w) in ["a", "b"].iter().enumerate() {
                        ingest(
                            &index,
                            &mut normalizers[i],
                            &dir,
                            name,
                            w,
                            workers[i],
                            &mut sequences[i],
                            &mut pages[i],
                        )
                        .await;
                        assert_eq!(
                            pages[i].len(),
                            stage["signals"][w]["page_count"].as_u64().unwrap() as usize
                        );
                    }
                    index.flush().await;
                    if stage["expected"].as_object().unwrap().is_empty() {
                        continue;
                    }
                    let mut reads = Vec::new();
                    let mut mismatch_count = 0;
                    for (request, tokens) in oracle["queries"].as_object().unwrap() {
                        let tokens: Vec<u32> = serde_json::from_value(tokens.clone()).unwrap();
                        let (raw, visited) = original_walk(&index, &tokens, size as u32).await;
                        for (i, w) in workers.iter().enumerate() {
                            let expected = &stage["expected"][request][i];
                            let dense =
                                raw.overlap_scores.scores.get(w).copied().unwrap_or(0) as usize;
                            assert_eq!(
                                (dense * size) as u64,
                                expected["full"].as_u64().unwrap(),
                                "{backend} {label} {name} {request} dense {i}"
                            );
                            let (resume, looked) = latest_confirmed(
                                &visited.0,
                                dense,
                                window.div_ceil(size),
                                &pages[i],
                            );
                            reads.push(looked);
                            let real = expected["usable"].as_u64().unwrap();
                            if (resume * size) as u64 != real {
                                mismatch_count += 1;
                                if mismatches.len() < 40 {
                                    mismatches.push(json!({"backend":backend,"case":label,"threads":threads,"stage":name,"request":request,"worker":i,"page_policy":resume*size,"engine":real,"dense":dense*size}));
                                }
                            }
                        }
                    }
                    reads.sort_unstable();
                    results.push(json!({"backend":backend,"case":label,"threads":threads,"stage":name,"worker_queries":reads.len(),"mismatches":mismatch_count,
                        "membership_reads":reads.iter().sum::<usize>(),"p50":reads[reads.len()/2],"max":reads.last(),
                        "page_withdrawals":stage["signals"]["a"]["page_remove"].as_array().unwrap().len(),
                        "endpoint_withdrawals":stage["signals"]["a"]["endpoint_remove"],"page_packet_bytes":stage["signals"]["a"]["byte_count"],
                        "endpoint_incremental_bytes":stage["signals"]["a"]["endpoint_extra_bytes"]}));
                }
            }
        }
    }
    fs::write(
        root.join("page-protocol-results.json"),
        serde_json::to_vec_pretty(&json!({"runs":results,"mismatches":mismatches})).unwrap(),
    )
    .unwrap();
}
