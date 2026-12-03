"""Produce small real Qwen2-VL KV pages for a cross-host alias transfer check."""

import collections
import hashlib
import json
import os
import sys
from pathlib import Path
from types import MethodType, SimpleNamespace

import torch
from PIL import Image
from safetensors import safe_open
from transformers import AutoConfig, AutoProcessor
from transformers.models.qwen2_vl.modeling_qwen2_vl import (
    Qwen2VisionTransformerPretrainedModel,
    Qwen2VLModel,
    Qwen2VLTextModel,
)

out = Path(os.environ["ALIAS_KV_OUT"])
out.mkdir(parents=True, exist_ok=True)
repo = Path(os.environ["VISION_MODEL"])
config = AutoConfig.from_pretrained(repo, local_files_only=True)
index = json.loads((repo / "model.safetensors.index.json").read_text())["weight_map"]
torch.set_num_threads(2)
torch.set_grad_enabled(False)


def weights(predicate):
    groups = collections.defaultdict(list)
    for key, file in index.items():
        if predicate(key):
            groups[file].append(key)
    result = {}
    for file, keys in groups.items():
        with safe_open(repo / file, framework="pt", device="cpu") as f:
            for key in keys:
                result[key] = f.get_tensor(key)
    return result


def digest(t):
    return hashlib.sha256(
        t.contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


names = ("a", "b", "updated-b")
if sys.argv[1] == "vision":
    config.vision_config._attn_implementation = "sdpa"
    torch.set_default_dtype(torch.bfloat16)
    model = Qwen2VisionTransformerPretrainedModel(config.vision_config).eval()
    state = {
        k.removeprefix("visual."): v
        for k, v in weights(lambda k: k.startswith("visual.")).items()
    }
    model.load_state_dict(state, strict=True, assign=True)
    del state
    model.to(torch.bfloat16)
    processor = AutoProcessor.from_pretrained(repo, local_files_only=True)
    prompt = "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>What is the dominant color?<|im_end|>\n<|im_start|>assistant\n"
    for name, color in [
        ("a", (200, 80, 30)),
        ("b", (200, 80, 30)),
        ("updated-b", (20, 33, 44)),
    ]:
        im = Image.new("RGB", (112, 112), color)
        d = processor(text=[prompt], images=[im], return_tensors="pt")
        feats = model(d.pixel_values.to(torch.bfloat16), d.image_grid_thw).pooler_output
        print(name, "vision", tuple(feats.shape), digest(feats), flush=True)
        toktypes = d.get(
            "mm_token_type_ids", (d.input_ids == config.image_token_id).int()
        )
        torch.save(
            {
                "ids": d.input_ids,
                "mm_types": toktypes,
                "grid": d.image_grid_thw,
                "pixels": d.pixel_values.float(),
                "vision": feats.cpu(),
            },
            out / (name + ".pt"),
        )
    sys.exit(0)

from array import array
from unittest.mock import Mock

from sglang.srt.disaggregation.kv_events import namespaced_block_hash
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.mem_cache.utils import hash_str_to_int64
from sglang.srt.multimodal.modality import Modality
from sglang.srt.sampling.sampling_params import SamplingParams

torch.set_default_dtype(torch.bfloat16)
tc = config.text_config
tc.num_hidden_layers = 2
tc.vocab_size = 16
tc._attn_implementation = "sdpa"
if getattr(tc, "layer_types", None):
    tc.layer_types = tc.layer_types[:2]
model = Qwen2VLTextModel(tc).eval()
state = {
    k.removeprefix("model."): v
    for k, v in weights(
        lambda k: k.startswith(("model.layers.0.", "model.layers.1.", "model.norm."))
    ).items()
}
missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
assert missing == ["embed_tokens.weight"] and not unexpected, (missing, unexpected)
del state
model.to(torch.bfloat16)
rope = SimpleNamespace(config=config)
rope.get_vision_position_ids = MethodType(Qwen2VLModel.get_vision_position_ids, rope)
allocator = Mock()
allocator.device = torch.device("cpu")
page = 8
cache = RadixCache.create_simulated(
    mock_allocator=allocator,
    page_size=page,
    enable_kv_cache_events=True,
    dynamo_kv_event_format=True,
)
cache.take_events()
records = []
for name in names:
    d = torch.load(out / (name + ".pt"), map_location="cpu", weights_only=True)
    ids = d["ids"]
    vision = d["vision"]
    pids = ids[0].tolist()
    with safe_open(
        repo / index["model.embed_tokens.weight"], framework="pt", device="cpu"
    ) as f:
        table = f.get_slice("model.embed_tokens.weight")
        lookup = {i: table[i : i + 1] for i in set(pids)}
        embed = torch.cat([lookup[i] for i in pids]).unsqueeze(0).to(torch.bfloat16)
    mask = ids == config.image_token_id
    assert int(mask.sum()) == len(vision)
    embed[mask] = vision.to(embed.dtype)
    pos, _ = Qwen2VLModel.get_rope_index(
        rope,
        input_ids=ids,
        mm_token_type_ids=d["mm_types"],
        image_grid_thw=d["grid"],
        attention_mask=torch.ones_like(ids),
    )
    result = model(
        inputs_embeds=embed,
        position_ids=pos,
        attention_mask=torch.ones_like(ids),
        use_cache=True,
    )
    rng = mask[0].nonzero().flatten().tolist()
    item = MultimodalDataItem(
        modality=Modality.IMAGE, feature=d["pixels"], offsets=[(rng[0], rng[-1])]
    )
    item.image_grid_thw = d["grid"]
    item.set_pad_value()
    mm = MultimodalInputs.from_processor_output(
        MultimodalProcessorOutput(mm_items=[item])
    )
    native_tokens = pids.copy()
    native_tokens[rng[0] : rng[-1] + 1] = item.padding_sequence(len(rng))
    req = Req(
        rid=name,
        origin_input_text=None,
        origin_input_ids=native_tokens,
        sampling_params=SamplingParams(),
        cache_salt="alias-fixture",
    )
    req.extend_image_inputs(mm)
    key = RadixKey.from_req(req, array("q", native_tokens))
    before = cache.match_prefix(MatchPrefixParams(key=key)).device_prefix_len
    n = len(pids) // page * page
    cache.insert(
        InsertParams(
            key=RadixKey.from_req(req, array("q", native_tokens[:n])),
            value=torch.arange(n),
        )
    )
    node = cache.match_prefix(MatchPrefixParams(key=key)).last_device_node
    chain = []
    while node.parent is not None:
        chain.append(node)
        node = node.parent
    native_ids = [
        namespaced_block_hash(
            hash_str_to_int64(h), namespace_seed=cache.kv_events._namespace_seed(x)
        )
        for x in reversed(chain)
        for h in cache.kv_events._node_event_hash_values(x)
    ]
    assert len(native_ids) == n // page
    media_page = (rng[0] + page - 1) // page
    assert (media_page + 1) * page <= rng[-1] + 1
    pages = []
    for j, nid in enumerate(native_ids):
        parts = [
            t[:, :, j * page : (j + 1) * page, :]
            .contiguous()
            .view(torch.uint8)
            .numpy()
            .tobytes()
            for layer in result.past_key_values.layers[:2]
            for t in (layer.keys, layer.values)
        ]
        data = b"".join(parts)
        tag = hashlib.sha256(data).hexdigest()
        pages.append({"index": j, "native": nid, "bytes": len(data), "sha256": tag})
        (out / f"{name}-{j}.bin").write_bytes(data)
    record = {
        "name": name,
        "prompt_tokens": len(pids),
        "matched_before": before,
        "image_range": rng[:: max(1, len(rng) - 1)],
        "selected_page": media_page,
        "vision_sha": digest(vision),
        "pages": pages,
    }
    records.append(record)
    print(name, "KV", before, len(pids), "selected", pages[media_page], flush=True)
assert (
    records[0]["pages"] == records[1]["pages"]
    and records[1]["matched_before"] == n
    and records[2]["matched_before"] == 0
)
sel = records[0]["selected_page"]
assert records[0]["pages"][sel]["sha256"] != records[2]["pages"][sel]["sha256"]
(out / "kv.json").write_text(
    json.dumps(
        {
            "revision": repo.name,
            "dtype": "bfloat16",
            "layers": [0, 1],
            "page_size": page,
            "cases": records,
        },
        indent=2,
    )
    + "\n"
)
