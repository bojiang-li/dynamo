#!/usr/bin/env bash
set -euo pipefail
export SWA_PAGES="$(cd "$(dirname "$0")" && pwd)"
repo="$(git -C "$SWA_PAGES" rev-parse --show-toplevel)"
backend="$repo/lib/router/kv-indexer/src/backend.rs"
tar -xzf "$SWA_PAGES/page-captures.tar.gz" -C "$SWA_PAGES"
if ! grep -q 'local_swa_pages' "$backend"; then
    cat >> "$backend" <<'RUST'

#[cfg(test)]
mod local_swa_pages {
    include!(concat!(env!("SWA_PAGES"), "/replay-pages.rs"));
}
RUST
fi
cd "$repo"
cargo test --locked -p dynamo-kv-indexer --lib compare_raw_pages -- --ignored
