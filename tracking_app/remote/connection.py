"""One HTTP connection to the model server."""
from __future__ import annotations

import http.client
from collections.abc import Sequence
from dataclasses import asdict

from tracking_app.config import TUNING, Settings

from .protocol import SETTINGS, pack, unpack


class ServerError(RuntimeError):
    """The server answered, but refused or failed."""


class Connection:
    def __init__(self, address: str, token: str, settings: Settings, timeout: float = TUNING.remote.timeout_s) -> None:
        host, _separator, port = address.partition(":")
        self._address, self._timeout = (host, int(port or TUNING.remote.port)), timeout
        self._headers = {"Authorization": f"Bearer {token}"}
        self._settings = {key: value for key, value in asdict(settings).items() if key in SETTINGS}
        self._http: http.client.HTTPConnection | None = None

    def start(self) -> str:
        """Load the models on the server and return the device they run on."""
        device = self.ask("/start", timeout=max(self._timeout, TUNING.remote.start_timeout_s))["device"]
        self.close()  # Reopened with the short time limit.
        return device

    def ask(self, path: str, header: dict | None = None, images: Sequence[bytes] = (),
            timeout: float | None = None) -> dict:
        status, data = self._send(path, pack({**(header or {}), "settings": self._settings}, images),
                                  timeout or self._timeout)
        if status != http.client.OK:
            self.close()
            raise ServerError(data.decode(errors="replace"))
        return unpack(data)[0]

    def _send(self, path: str, body: bytes, timeout: float) -> tuple[int, bytes]:
        reused = self._http is not None
        try:
            if self._http is None:
                self._http = http.client.HTTPConnection(*self._address, timeout=timeout)
            self._http.request("POST", path, body, self._headers)
            response = self._http.getresponse()
            return response.status, response.read()
        except (OSError, http.client.HTTPException):
            self.close()
            if reused:  # An idle connection may have been closed, so try a fresh one once.
                return self._send(path, body, timeout)
            raise

    def close(self) -> None:
        if self._http is not None:
            self._http.close()
            self._http = None
