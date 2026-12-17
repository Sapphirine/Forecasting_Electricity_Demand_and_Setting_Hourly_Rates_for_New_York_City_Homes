"""Bounded loopback service for the same files as the offline website."""

import json
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import BoundedSemaphore
from urllib.parse import unquote, urlsplit

if not __package__:
    from _entrypoint import direct_script_package

    __package__ = direct_script_package()

from scripts.package_site import public_files
from .evidence import ROOT


class LocalServer(ThreadingHTTPServer):
    """Limit active handlers and slow connections independently of model use."""

    def __init__(self, port, handler, workers=12):
        self.slots = BoundedSemaphore(workers)
        super().__init__(("127.0.0.1", port), handler)
        self.host = f"127.0.0.1:{self.server_port}"

    def process_request(self, request, client_address):
        request.settimeout(5)
        if not self.slots.acquire(blocking=False):
            try:
                request.sendall(
                    b"HTTP/1.0 503 Busy\r\nRetry-After: 1\r\nContent-Length: 0\r\n\r\n"
                )
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


def make_server(port, search):
    published = frozenset(ROOT / item for item in public_files())

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *args):
            # Do not retain questions or request URLs.
            pass

        def end_headers(self):
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            super().end_headers()

        def json_reply(self, status, obj):
            body = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def trusted(self):
            return self.headers.get_all("Host") == [self.server.host] and (
                self.headers.get_all("Origin") in (None, ["http://" + self.server.host])
            )

        def send_head(self):
            if not self.trusted():
                self.send_error(403)
                return None
            try:
                url = urlsplit(self.path)
                path = unquote(url.path, errors="strict")
                if (
                    url.scheme
                    or url.netloc
                    or any(p.startswith(".") for p in path.split("/"))
                ):
                    raise ValueError
                if path == "/":
                    self.send_response(302)
                    self.send_header("Location", "/dashboard/demo.html?ask=1")
                    self.end_headers()
                    return None
                target = Path(self.translate_path(self.path))
                if (
                    target != target.resolve()
                    or target not in published
                    or not target.is_file()
                ):
                    raise ValueError
            except (ValueError, OSError, RuntimeError):
                self.send_error(404)
                return None
            return super().send_head()

        def do_POST(self):
            if not self.trusted() or self.headers.get_all("Sec-Fetch-Site") not in (
                None,
                ["same-origin"],
            ):
                self.send_error(403)
                return
            if self.path != "/api/ask":
                self.send_error(404)
                return
            if (
                len(self.headers.get_all("Content-Type", [])) != 1
                or self.headers.get_content_type() != "application/json"
            ):
                self.send_error(415)
                return
            lengths = self.headers.get_all("Content-Length", [])
            if (
                "Transfer-Encoding" in self.headers
                or len(lengths) != 1
                or not lengths[0].isascii()
                or not lengths[0].isdecimal()
            ):
                self.send_error(400)
                return
            if len(lengths[0]) > 4 or not 0 < int(lengths[0]) <= 4096:
                self.send_error(413)
                return
            try:
                length = int(lengths[0])
                raw = self.rfile.read(length)
                if len(raw) != length:
                    raise ValueError
                data = json.loads(raw.decode("utf-8"))
                if not isinstance(data, dict) or not isinstance(
                    data.get("question"), str
                ):
                    raise ValueError
                data["question"].encode("utf-8")
            except (ValueError, RecursionError, UnicodeError):
                self.json_reply(400, {"error": "A text question in JSON is required."})
                return
            except TimeoutError:
                self.send_error(408)
                return
            try:
                result = search.ask(data["question"], data.get("scope", "all"))
                self.json_reply(200, result)
            except ValueError:
                self.json_reply(
                    400, {"error": "Use 1–500 characters and a valid scope."}
                )
            except BlockingIOError:
                self.json_reply(
                    503, {"error": "The optional selector is busy. Retry shortly."}
                )

    return LocalServer(port, partial(Handler, directory=str(ROOT)))


def serve(port, search):
    with make_server(port, search) as server:
        print(f"Open http://{server.host}/dashboard/demo.html?ask=1", flush=True)
        server.serve_forever()
