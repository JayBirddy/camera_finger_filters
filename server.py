import json
import socket
import time
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

import control_panel
from tracker_util import get_producer, peek_stats


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass  # no per-request logging

    def do_GET(self):
        if control_panel.handle(self):
            return

        path = self.path.split("?")[0]

        if path == "/stats":
            body = json.dumps(peek_stats()).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/snapshot.jpg":
            # long-poll: waits for a frame newer than ?after=<seq>, returns it as one JPEG
            q = parse_qs(urlparse(self.path).query)
            try:
                after = int(q.get("after", ["-1"])[0])
            except ValueError:
                after = -1
            p = get_producer()  # also keeps the camera alive while the page is polling
            jpg, seq = p.wait(after)
            if jpg is None:
                self.send_error(503)
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Expose-Headers", "X-Seq")
            self.send_header("X-Seq", str(seq))
            self.send_header("Content-Length", str(len(jpg)))
            self.end_headers()
            self.wfile.write(jpg)
            return

        if path != "/stream":
            return super().do_GET()

        # MJPEG stream (still available for testing in its own tab)
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        p, seq = get_producer(), 0
        p.add()
        try:
            while p.running:
                jpg, new = p.wait(seq)
                if jpg is None or new == seq:
                    continue
                seq = new
                t = time.time()
                self.wfile.write(
                    b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n%b\r\n"
                    % (len(jpg), jpg))
                p.send_ms = (time.time() - t) * 1000
                p.sent += 1
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            p.remove()


ThreadingHTTPServer(("0.0.0.0", 8000), Handler).serve_forever()