#!/usr/bin/env bash
set -euo pipefail

# Use a disposable checkout of this fork. The probes use crate-private helpers.
export SWA_EXPERIMENT="$(cd "$(dirname "$0")" && pwd)"
repo="$(git -C "$SWA_EXPERIMENT" rev-parse --show-toplevel)"
index_dir="$repo/lib/router/kv-indexer/src"
policy_dir="$repo/lib/router/scheduler/src/selector"
tar -xzf "$SWA_EXPERIMENT/engine-events.tar.gz" -C "$SWA_EXPERIMENT"
if ! grep -q 'local_swa_endpoint_replay' "$index_dir/backend.rs"; then
    cat >> "$index_dir/backend.rs" <<'RUST'

#[cfg(test)]
mod local_swa_endpoint_replay {
    include!(concat!(env!("SWA_EXPERIMENT"), "/replay.rs"));
}
RUST
fi
if ! grep -q 'SWA_EXPERIMENT' "$policy_dir/policy_tests.rs"; then
    echo 'include!(concat!(env!("SWA_EXPERIMENT"), "/select.rs"));' >> "$policy_dir/policy_tests.rs"
fi
cd "$repo"
cargo test --locked -p dynamo-kv-events --lib
cargo test --locked -p dynamo-kv-indexer --lib
cargo test --locked -p dynamo-kv-indexer --lib local_swa_endpoint_replay -- --ignored
cargo test --locked -p dynamo-scheduler --lib select_after_native_swa_endpoint_matches -- --ignored
