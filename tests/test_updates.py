"""Updates against a local server: no network and no packaged program needed."""
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from tracking_app.config import APP_VERSION, TUNING, paths
from tracking_app.updates import Installation, ReleaseFeed, UpdateError, Updater
from tracking_app.updates import installation as module
from tracking_app.updates.release import version_key

PACKAGE = "app.tar.gz"
EXECUTABLE = "program"


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *_args):
        pass


@pytest.fixture
def server(tmp_path):
    folder = tmp_path / "server"
    folder.mkdir()
    http = ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(folder)))
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield folder, f"http://127.0.0.1:{http.server_port}"
    http.shutdown()
    http.server_close()


def build_folder(folder, marker):
    (folder / "_internal").mkdir(parents=True)
    (folder / "_internal/data.txt").write_text(marker)
    (folder / EXECUTABLE).write_text(marker)
    return folder


def publish(server, tmp_path, tag="app-v9.0.0", marker="new", **changes):
    folder, url = server
    source = build_folder(tmp_path / f"build-{tag}" / paths.PACKAGE_NAME, marker)
    with tarfile.open(folder / PACKAGE, "w:gz") as package:
        package.add(source, paths.PACKAGE_NAME)
    data = (folder / PACKAGE).read_bytes()
    asset = {"name": PACKAGE, "size": len(data), "digest": f"sha256:{hashlib.sha256(data).hexdigest()}",
             "browser_download_url": f"{url}/{PACKAGE}"}
    return {"tag_name": tag, "draft": False, "prerelease": False, "html_url": url, "assets": [asset], **changes}


def feed(server, *releases):
    folder, url = server
    (folder / "releases.json").write_text(json.dumps(releases))
    return ReleaseFeed(f"{url}/releases.json", PACKAGE)


@pytest.fixture
def started(monkeypatch):
    """Commands the updater would have started."""
    commands = []
    monkeypatch.setattr(module, "subprocess", SimpleNamespace(
        DEVNULL=subprocess.DEVNULL, Popen=lambda command, **_options: commands.append(command)))
    return commands


@pytest.fixture
def program(tmp_path):
    folder = build_folder(tmp_path / "program folder", "old")
    (folder / "my results.txt").write_text("keep")
    return folder


def contents(folder):
    return {str(path.relative_to(folder)): path.read_text() for path in folder.rglob("*") if path.is_file()}


def test_versions_are_compared_as_numbers():
    assert version_key("1.10") > version_key("1.9.3") and version_key("1.1") == version_key("1.1.0")
    assert version_key(APP_VERSION)


def test_only_newer_app_releases_with_a_checked_package_are_offered(server, tmp_path):
    good = publish(server, tmp_path, "app-v1.10.0")
    unusable = [{**good, "tag_name": "models-v7"}, {**good, "tag_name": "app-v8.0.0", "prerelease": True},
                {**good, "tag_name": "app-v8.0.1", "draft": True}, {**good, "tag_name": "app-vnext"},
                {**good, "tag_name": "app-v8.0.2", "assets": []},
                {**good, "tag_name": "app-v8.0.3", "assets": [{**good["assets"][0], "digest": None}]}]
    releases = feed(server, *unusable, {**good, "tag_name": "app-v1.9.0"}, good)
    assert releases.newer_than("1.9.5").version == "1.10.0"
    assert releases.newer_than("1.10") is None


def wait(updater):
    updater._thread.join(20)
    return updater.state


def test_update_replaces_the_program_and_keeps_user_files(server, tmp_path, program, started):
    updater = Updater(feed(server, publish(server, tmp_path)), Installation(program, EXECUTABLE), "1.0.0")
    updater.check()
    assert wait(updater).status == "available"
    updater.download()
    assert wait(updater).status == "ready", updater.state.error
    assert (program / EXECUTABLE).read_text() == "old"  # Nothing changes before the restart.
    updater.restart()
    executable, argument, folder, process = started.pop()
    assert argument == module.FINISH and folder == str(program) and process == str(os.getpid())
    assert (program / ".update/new").resolve() in Path(executable).resolve().parents

    closed = subprocess.Popen([sys.executable, "-c", ""])
    closed.wait()
    Installation(program, EXECUTABLE).finish(closed.pid)
    assert started.pop()[:2] == [str(program / EXECUTABLE), module.UPDATED]
    Installation(program, EXECUTABLE).clean_after(closed.pid)
    assert contents(program) == {"_internal/data.txt": "new", EXECUTABLE: "new", "my results.txt": "keep"}


def test_a_failed_replacement_restores_the_old_program(program, started, monkeypatch):
    before = contents(program)
    build_folder(program / ".update/new" / paths.PACKAGE_NAME, "new")
    copy = module._copy

    def failing_copy(source, target):
        copy(source, target)
        if source.name == EXECUTABLE:
            raise OSError("disk full")

    monkeypatch.setattr(module, "_copy", failing_copy)
    closed = subprocess.Popen([sys.executable, "-c", ""])
    closed.wait()
    Installation(program, EXECUTABLE).finish(closed.pid)
    assert started.pop()[1] == module.FAILED
    Installation(program, EXECUTABLE).clean()
    assert contents(program) == before


def test_damaged_download_and_missing_server_leave_the_program_alone(server, tmp_path, program):
    before = contents(program)
    release = publish(server, tmp_path)
    release["assets"][0]["digest"] = "sha256:" + "0" * 64
    updater = Updater(feed(server, release), Installation(program, EXECUTABLE), "1.0.0")
    updater.check()
    wait(updater)
    updater.download()
    state = wait(updater)
    assert (state.status, state.error) == ("failed", "The downloaded update is damaged")
    assert contents(program) == before

    updater = Updater(ReleaseFeed("http://127.0.0.1:9/none", PACKAGE), None, "1.0.0")
    updater.check()
    assert wait(updater).error == "Could not reach the update server"
    assert not updater.can_install


def test_a_running_program_is_not_replaced(program, monkeypatch):
    monkeypatch.setattr(module, "wait_for_exit", lambda _process, _timeout: False)
    with pytest.raises(UpdateError):
        Installation(program, EXECUTABLE).finish(os.getpid())
    assert (program / EXECUTABLE).read_text() == "old"


def test_release_names_match_the_build():
    assert TUNING.updates.tag_prefix == "app-v"
    assert all(name.startswith(paths.PACKAGE_NAME) for name in TUNING.updates.packages.values())
