"""Static server for the manual-play page.

The mGBA WASM core is thread-based, so the page must be cross-origin isolated
(COOP: same-origin + COEP: require-corp) or SharedArrayBuffer is unavailable
and the emulator will not start. Python's plain http.server does not send
those headers, hence this wrapper.

Everything runs locally - the ROM never leaves the machine.

    python tools/gba-play/serve.py
    -> http://localhost:8000
"""

import argparse
import http.server
import os
import socketserver
import webbrowser

DIRECTORY = os.path.dirname(os.path.abspath(__file__))


class IsolatedHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt, *args):
        pass  # quiet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()

    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", args.port), IsolatedHandler) as httpd:
        url = f"http://localhost:{args.port}/"
        print(f"Serving {DIRECTORY}")
        print(f"  -> {url}   (Ctrl+C to stop)")
        if not args.no_open:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nstopped")


if __name__ == "__main__":
    main()
