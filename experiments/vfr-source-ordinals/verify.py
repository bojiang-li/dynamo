import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
binary = Path(sys.argv[1]).resolve()
references = [json.loads(line) for line in (root / "fixtures/reference.jsonl").read_text().splitlines()]
results = []
for ref in references:
    for sample_count in (1, 3):
        filename = ref["file"]
        output = subprocess.check_output([str(binary), str(root / "fixtures" / filename), str(sample_count)])
        record = json.loads(output)
        base, candidate = record["base"], record["candidate"]
        actual_pts = candidate["sampled_timestamps"]
        # Identify the source independently by each frame's distinct flat color.
        # PyAV and the decoder use different FFmpeg/RGB scaler builds.
        expected = [min(range(len(ref["colors"])), key=lambda i: abs(ref["colors"][i] - color))
                    for color in record["colors"]]
        assert all(abs(color - ref["colors"][i]) <= 2 for color,i in zip(record["colors"],expected))
        assert expected == candidate["sampled_frame_indices"]
        assert len(expected) == sample_count and expected == sorted(set(expected))
        assert all(abs(actual - ref["pts"][i]) < 1e-5 for i,actual in zip(expected,actual_pts))
        assert base["sampled_timestamps"] == actual_pts and base["source_fps"] == candidate["source_fps"]
        assert base["source_duration"] == candidate["source_duration"]
        assert record["rgb_bytes_equal"] == sample_count * 32 * 32 * 3
        if ref["container_count"]:
            assert candidate["source_frame_count"] == len(ref["pts"])
        else:
            assert "source_frame_count" not in candidate
        results.append({"file":filename,"requested":sample_count,"indices":expected,
                        "sampled_seconds":[round(x,4) for x in actual_pts],
                        "source_count":candidate.get("source_frame_count"),"rgb_bytes_equal":record["rgb_bytes_equal"]})
print(json.dumps(results, indent=2))
