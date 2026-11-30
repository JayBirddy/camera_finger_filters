from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler

from urllib.parse import urlparse, parse_qs
from tracker_util import frames, toggle, set_tip

class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/toggle":
            toggle()
            self.send_response(204)
            self.end_headers()
            return
        if u.path == "/set":
            q = parse_qs(u.query)
            set_tip(int(q["tip"][0]), q["on"][0] == "1")
            self.send_response(204)
            self.end_headers()
            return
        if u.path != "/stream":
            return super().do_GET()

        if self.path != "/stream":
            return super().do_GET()
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
        self.end_headers()

        try:
            for jpg in frames():
                self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg))
                self.wfile.write(jpg + b"\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            import traceback; traceback.print_exc()


ThreadingHTTPServer(("0.0.0.0", 8000), Handler).serve_forever()