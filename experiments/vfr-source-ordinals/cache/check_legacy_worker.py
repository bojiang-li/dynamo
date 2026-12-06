"""Run the pinned worker's metadata conversion without loading a model."""

import ast
import json
import sys
from pathlib import Path
from typing import Any, Dict

source = Path(sys.argv[1])
tree = ast.parse(source.read_text())
normalizer, = [
    node for node in ast.walk(tree)
    if isinstance(node, ast.FunctionDef) and node.name == "_normalize_frontend_metadata"
]
normalizer.decorator_list = []
module = ast.fix_missing_locations(ast.Module(body=[normalizer], type_ignores=[]))
namespace = {"Any": Any, "Dict": Dict}
exec(compile(module, str(source), "exec"), namespace)
normalize = namespace[normalizer.name]

metadata = {
    "source_fps": 10.0,
    "source_duration": 1.0,
    "sampled_timestamps": [0.0, 0.5, 0.9],
}
options = [
    {},
    {"sampled_frame_indices": [0, 3, 4], "source_frame_count": 5},
    {"sampled_frame_indices": [0, 3, 4]},
]
for wrapped in (False, True):
    outputs = []
    for fields in options:
        item = metadata | fields
        outputs.append(normalize({"Video": item} if wrapped else item, 3))
    assert outputs[0] == outputs[1] == outputs[2]
    assert outputs[0]["frames_indices"] == [0, 5, 9]
    assert outputs[0]["total_num_frames"] == 10
    print(json.dumps({"wrapped": wrapped, "output": outputs[0]}))
