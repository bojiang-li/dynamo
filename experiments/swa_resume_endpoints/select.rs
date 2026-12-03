#[test]
#[ignore = "consumes measured SWA and legacy indexer results"]
fn select_after_native_swa_endpoint_matches() {
    use std::{fs, path::PathBuf};
    let folder = PathBuf::from(std::env::var("SWA_EXPERIMENT").unwrap());
    let data: Vec<serde_json::Value> =
        serde_json::from_slice(&fs::read(folder.join("prototype-results.json")).unwrap()).unwrap();
    let policy = WorkerSelectionPolicy::reference(SelectionConfig::default(), "prefill");
    let workers = HashMap::from([
        (41, TaintedWorkerConfig::default()),
        (42, TaintedWorkerConfig::default()),
    ]);
    let mut rows = vec![];
    for mut row in data {
        let mut request = base_request(160);
        let scores: Vec<usize> = serde_json::from_value(row["fork_scores"].clone()).unwrap();
        for (i, tokens) in scores.iter().copied().enumerate() {
            let worker = WorkerWithDpRank::new(41 + i as u64, 0);
            request
                .overlap
                .tier_overlap_blocks
                .device
                .insert(worker, tokens / 16);
            request
                .overlap
                .effective_overlap_blocks
                .insert(worker, tokens as f64 / 16.);
            request
                .overlap
                .effective_cached_tokens
                .insert(worker, tokens);
        }
        let selected = policy
            .select_worker(WorkerSelectionInput::configured(
                &workers,
                &request,
                request.eligibility(),
                16,
            ))
            .unwrap()
            .worker
            .worker_id;
        if scores[0] != scores[1] {
            assert_eq!(selected, if scores[0] > scores[1] { 41 } else { 42 });
        }
        if row["stage"] == "evicted" {
            match row["mode"].as_str().unwrap() {
                "swa" | "mixed" => assert_eq!(selected, 42),
                "legacy" => assert_eq!(selected, 41),
                _ => assert_eq!(scores, [0, 0]),
            }
        }
        row["selected"] = serde_json::json!(selected);
        rows.push(row);
    }
    fs::write(
        folder.join("prototype-selection.json"),
        serde_json::to_vec_pretty(&rows).unwrap(),
    )
    .unwrap();
}
