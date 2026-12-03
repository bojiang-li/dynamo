#!/usr/bin/env bash
set -euo pipefail
export SWA_PAGES="$(cd "$(dirname "$0")" && pwd)"
repo="$(git -C "$SWA_PAGES" rev-parse --show-toplevel)"
source="$SWA_PAGES/replay-pages.rs"
if ! grep -q 'bench-pages.rs' "$source"; then
    echo 'include!(concat!(env!("SWA_PAGES"), "/bench-pages.rs"));' >> "$source"
fi
cd "$repo"
cargo --config 'profile.test.package.dynamo-kv-indexer.opt-level=3' test --locked -p dynamo-kv-indexer --lib measure_local_swa_score_paths -- --ignored --nocapture
