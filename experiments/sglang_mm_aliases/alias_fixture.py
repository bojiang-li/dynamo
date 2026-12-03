import io
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from struct import pack
from threading import Thread

import blake3
from PIL import Image


def png(color):
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buffer, format="PNG")
    return buffer.getvalue()


@contextmanager
def images():
    media = {
        "/a.png": png((200, 80, 30)),
        "/b.png": png((200, 80, 30)),
        "/c.png": png((30, 10, 200)),
    }

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            payload = media[self.path]
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 18942), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield media
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def v1_namespace(user, labels):
    # Byte-for-byte format of lib/preprocessor/src/sglang_cache_scope.rs.
    tag = b"dynamo-sglang-mm-v1:"
    data = (
        tag + pack("<Q", len(user.encode())) + user.encode() + pack("<Q", len(labels))
    )
    for label in labels:
        data += b"\0" + pack("<Q", int(label, 16))
    return tag.decode() + blake3.blake3(data).hexdigest()
