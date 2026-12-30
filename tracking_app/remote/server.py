"""GPU inference service. Images are processed in memory and never written to disk.

    TRACKING_SERVER_TOKEN=... python -m tracking_app.remote.server

It listens on this computer only; reach it through an SSH tunnel: ssh -N -L 8765:127.0.0.1:8765 user@server
"""
from __future__ import annotations

import argparse
import hmac
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tracking_app.config import TUNING

from .service import ModelService

TOKEN_VARIABLE = "TRACKING_SERVER_TOKEN"


def make_server(host: str, port: int, token: str, device: str) -> ThreadingHTTPServer:
    minimum = TUNING.remote.min_token_length
    if len(token) < minimum:
        raise SystemExit(f"Set {TOKEN_VARIABLE} to a secret of at least {minimum} characters")
    service, expected = ModelService(device), f"Bearer {token}".encode()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True
        wbufsize = -1
        timeout = TUNING.remote.idle_timeout_s

        def _reply(self, status: HTTPStatus, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            if status != HTTPStatus.OK:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def do_POST(self) -> None:  # noqa: N802 - name required by http.server
            if not hmac.compare_digest(self.headers.get("Authorization", "").encode(), expected):
                return self._reply(HTTPStatus.UNAUTHORIZED, b"Wrong token")
            try:
                length = int(self.headers["Content-Length"])
                if not 0 < length <= TUNING.remote.max_message_bytes:
                    raise ValueError("Message size is not allowed")
                self._reply(HTTPStatus.OK, service.handle(self.path, self.rfile.read(length)))
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                self._reply(HTTPStatus.BAD_REQUEST, str(exc).encode())
            except Exception as exc:
                self._reply(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(exc).__name__}: {exc}".encode())

        def log_message(self, *_args) -> None:
            pass

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    defaults = TUNING.remote
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default=defaults.host)
    parser.add_argument("--port", type=int, default=defaults.port)
    parser.add_argument("--device", default=defaults.device, choices=("cuda", "cpu", "auto"))
    args = parser.parse_args()
    server = make_server(args.host, args.port, os.environ.get(TOKEN_VARIABLE, ""), args.device)
    print(f"Listening on {args.host}:{args.port}, device {args.device}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
