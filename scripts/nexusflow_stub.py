"""仅在回环地址运行的合成模型桩。"""
import json
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def vector(text):
    values = [0] * 16
    for char in text:
        values[ord(char) % len(values)] += 1
    return values


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append(self.path)
        if self.path == "/embeddings":
            items = data["input"]
            result = dict(data=[dict(index=i, embedding=vector(t)) for i, t in enumerate(items)],
                          usage={"total_tokens": len(items) * 3})
            if not self.server.report:
                result.pop("usage")
            self.server.tokens += len(items) * 3
        elif self.path == "/rerank":
            time.sleep(self.server.delay)
            result = dict(results=[dict(index=i, relevance_score=self.server.score(t))
                                   for i, t in enumerate(data["documents"])])
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.end_headers()
        try:
            self.wfile.write(json.dumps(result).encode())
        except BrokenPipeError:
            pass


@contextmanager
def stub():
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.url = f"http://127.0.0.1:{server.server_port}"
        server.calls = []
        server.report = True
        server.tokens = server.delay = 0
        server.score = lambda text: 0.91
        thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()
