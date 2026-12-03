# Transferring native KV pages across two hosts

This optional experiment uses two DGX Spark hosts, NIXL 1.3.2 and UCX RC. Both endpoints register host DRAM. The selection rule in `peer.py` requires a live native ID verified for the request before it issues a NIXL read. The test exercises actual NIXL reads and deregistration. The SGLang and Dynamo prefill/decode service integration remains an open part of the protocol.

`model_kv.py` loads the trained visual tower and first two language decoder layers of Qwen2-VL-2B-Instruct at revision `895c3a49bc3fa70a340399125c650a463535e71c`. It uses the model's image processor, token embeddings and multimodal rotary positions. The two stages run separately on CPU. A SGLang radix fixture computes the corresponding native page IDs. Each transferred page contains eight tokens of BF16 keys and values from both layers, totaling 16,384 bytes.

| Request | Expected result | Observed |
| --- | --- | --- |
| Same image bytes under a second URL | Reuse A's native page | Source and target SHA-256 matched after a NIXL read. |
| Changed pixels at B while only A's page is live | No matching native ID | Zero read operations. |
| Both variants live and only a URL label supplied | Native selection remains ambiguous | Zero read operations. |
| Old native ID after its source registration is removed | Stale native ID is ineligible | Zero read operations. |
| Updated pixels with verified, live native ID | Read B's new page | Source and target SHA-256 matched after a NIXL read. |
| Both source registrations removed | No available page | Zero read operations. |

Both peers reported UCX `rc_mlx5` on the selected rail. `model-pages.json` contains the original model and SGLang page IDs and hashes, and `verified-transfer.json` records the six transfer outcomes.

## Reproduce

For tensor generation on the source host, use SGLang at `e22cfac0`, Transformers 5.12.1 and PyTorch 2.11.0. Set `VISION_MODEL` to the local model snapshot and `ALIAS_KV_OUT` to an experiment directory. From this directory, run the following with both variables exported.

```sh
python model_kv.py vision
python model_kv.py kv
```

The coordinator needs SSH access to both hosts, Docker on the hosts and an existing NIXL/UCX image installed on both. Specify the source host's absolute tensor directory and the UCX device and port. Use `--ssh-config` if the hosts use a dedicated SSH configuration. The experiment expects the selected UCX rail to be available through `/dev/infiniband/uverbs0`.

```sh
python coordinator.py --source "$SOURCE_HOST" --target "$TARGET_HOST" \
  --source-data "$ALIAS_KV_OUT" --device "$UCX_NET_DEVICES" \
  --image "$NIXL_IMAGE" --page-size-bytes 16384 --output transfer-result.json
```
