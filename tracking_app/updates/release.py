"""The list of published versions. A release counts only if it has a package for this system."""
from __future__ import annotations

import json
import re
import sys
import urllib.request
from dataclasses import dataclass

from tracking_app.config import TUNING, paths

_VERSION = re.compile(r"\d+(\.\d+)*")
_DIGEST = re.compile(r"sha256:([0-9a-f]{64})")


def version_key(version: str) -> tuple[int, ...]:
    """Sortable form, so that 1.10 is newer than 1.9 and 1.1 equals 1.1.0."""
    numbers = [int(part) for part in version.split(".")]
    while len(numbers) > 1 and numbers[-1] == 0:
        numbers.pop()
    return tuple(numbers)


@dataclass(frozen=True)
class Release:
    version: str
    page: str
    url: str
    size: int
    sha256: str


def open_url(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": paths.PACKAGE_NAME})
    return urllib.request.urlopen(request, timeout=TUNING.updates.timeout_s)


class ReleaseFeed:
    def __init__(self, url: str = TUNING.updates.releases_url, package: str | None = None) -> None:
        self._url = url
        self._package = package or TUNING.updates.packages.get(sys.platform)

    def newer_than(self, version: str) -> Release | None:
        """The newest release after ``version``, or None when that is the latest."""
        with open_url(self._url) as response:
            releases = [self._parse(item) for item in json.load(response)]
        newest = max(filter(None, releases), key=lambda release: version_key(release.version), default=None)
        return newest if newest and version_key(newest.version) > version_key(version) else None

    def _parse(self, item: dict) -> Release | None:
        prefix = TUNING.updates.tag_prefix
        version = item["tag_name"].removeprefix(prefix)
        if item["draft"] or item["prerelease"] or not item["tag_name"].startswith(prefix) \
                or not _VERSION.fullmatch(version):
            return None
        for asset in item["assets"]:
            digest = _DIGEST.fullmatch(asset.get("digest") or "")
            # Without a checksum the download cannot be verified, so that release is not offered.
            if asset["name"] == self._package and digest:
                return Release(version, item["html_url"], asset["browser_download_url"], asset["size"], digest[1])
        return None
