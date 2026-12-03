#[test]
#[ignore = "reads per-worker overlap measured by the two live Dynamo indexers"]
fn select_worker_with_genuine_swa_events() {
    use std::fs;
    use std::path::PathBuf;
    let folder = PathBuf::from(std::env::var("SWA_EXPERIMENT").unwrap());
    let workers = HashMap::from([
        (41, TaintedWorkerConfig::default()),
        (42, TaintedWorkerConfig::default()),
    ]);
    let policy = WorkerSelectionPolicy::reference(SelectionConfig::default(), "prefill");
    let mut records = Vec::new();
    for mode in ["python-paged", "rust-paged", "python-request_window"] {
        let measured: serde_json::Value =
            serde_json::from_slice(&fs::read(folder.join(mode).join("router.json")).unwrap())
                .unwrap();
        let engine: serde_json::Value =
            serde_json::from_slice(&fs::read(folder.join(mode).join("engine.json")).unwrap())
                .unwrap();
        for stage in ["warm", "after"] {
            for (name, paths) in engine["queries"].as_object().unwrap() {
                let query_len = paths.as_array().unwrap().len();
                for threads in ["1", "4"] {
                    let scores = &measured[stage]["native_indexers"][threads][name];
                    let available = &engine[stage][name];
                    let mut request = base_request(query_len);
                    for (i, worker_id) in [41u64, 42u64].into_iter().enumerate() {
                        let tokens = scores[i].as_u64().unwrap() as usize;
                        let worker = WorkerWithDpRank::from_worker_id(worker_id);
                        request
                            .overlap
                            .tier_overlap_blocks
                            .device
                            .insert(worker, tokens / 16);
                        request
                            .overlap
                            .effective_overlap_blocks
                            .insert(worker, tokens as f64 / 16.0);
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
                        .unwrap();
                    let chosen = selected.worker.worker_id;
                    let chosen_name = if chosen == 41 { "a" } else { "b" };
                    let engine_tokens = available[chosen_name]["usable"].as_u64().unwrap();
                    let best_engine = ["a", "b"]
                        .iter()
                        .map(|id| available[id]["usable"].as_u64().unwrap())
                        .max()
                        .unwrap();
                    if name == "fork" {
                        assert_eq!(chosen, 41);
                        let expected_loss = if stage == "after" && mode.ends_with("paged") {
                            96
                        } else {
                            0
                        };
                        assert_eq!(best_engine - engine_tokens, expected_loss);
                    }
                    if name == "a_leaf" {
                        assert_eq!(chosen, 41);
                    }
                    if name == "b_leaf" {
                        assert_eq!(chosen, 42);
                    }
                    records.push(serde_json::json!({"backend_and_window":mode,"stage":stage,"query":name,"index_threads":threads,
                        "router_scores_tokens":scores,"scheduler_selected":chosen,"chosen_engine_tokens":engine_tokens,"best_engine_tokens":best_engine}));
                }
            }
        }
    }
    fs::write(
        folder.join("scheduler.json"),
        serde_json::to_vec_pretty(&records).unwrap(),
    )
    .unwrap();
}
