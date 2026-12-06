from fractions import Fraction
import json
from pathlib import Path
import av

root = Path(__file__).resolve().parent / "fixtures"
for name, pts_ms in {
    "nonuniform": [0, 100, 200, 500, 900],
    "uniform": [0, 100, 200, 300, 400],
    "adjacent": [0, 10, 20, 730, 740, 750, 1200],
}.items():
    mp4 = root / f"{name}.mp4"
    with av.open(str(mp4), "w") as container:
        stream = container.add_stream("libvpx-vp9", rate=10)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        stream.codec_context.time_base = Fraction(1, 1000)
        for idx, pts in enumerate(pts_ms):
            frame = av.VideoFrame(32, 32, "yuv420p")
            for plane_id, plane in enumerate(frame.planes):
                plane.update(bytes([32 + idx * 23 if plane_id == 0 else 128]) * plane.buffer_size)
            frame.pts, frame.time_base = pts, Fraction(1, 1000)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    with av.open(str(mp4)) as source, av.open(str(root / f"{name}.webm"), "w") as dest:
        stream = source.streams.video[0]
        output = dest.add_stream_from_template(stream)
        for packet in source.demux(stream):
            if packet.dts is not None:
                packet.stream = output
                dest.mux(packet)
    for ext in ["mp4", "webm"]:
        with av.open(str(root / f"{name}.{ext}")) as source:
            stream = source.streams.video[0]
            frames = list(source.decode(stream))
            pts = [round(float(f.pts * f.time_base), 3) for f in frames]
            assert pts == [n/1000 for n in pts_ms]
            colors = [bytes(f.reformat(format="rgb24").planes[0])[0] for f in frames]
            assert len(set(colors)) == len(frames)
            assert stream.frames == (len(frames) if ext == "mp4" else 0)
            print(json.dumps(dict(file=f"{name}.{ext}", container_count=stream.frames,
                                  pts=pts, colors=colors)))
