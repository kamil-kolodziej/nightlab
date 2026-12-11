"""The review page: the owner looks at the photos and decides which ones stay."""

import http.client
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from nightlab.config import load_config
from nightlab.engine import run
from nightlab.job import create_job
from nightlab.review import ReviewServer, collect, selection_step
from nightlab.selection import KEEP, REJECT, SELECTION_FILE, Selection
from tests.conftest import make_source_jpeg
from tests.fakes import make_registry
from tests.helpers import write_config


def make_job(tmp_path: Path) -> Path:
    """A job with two photos."""
    source = tmp_path / "in"
    source.mkdir(parents=True, exist_ok=True)
    for number, name in enumerate(("A1.JPG", "A2.JPG")):
        make_source_jpeg(source / name, size=(64, 48), taken=f"2026:01:02 03:{number:02d}:05")
    config_path = write_config(tmp_path / "cfg.toml", cull="reject_odd")
    config = load_config(config_path)
    job = create_job(tmp_path / "out", source, config_path, config, make_registry())
    return job.output


@contextmanager
def running(server: ReviewServer) -> Iterator[ReviewServer]:
    """The server, answering while it is inside the block."""
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def request(server: ReviewServer, path: str, body: bytes | None = None) -> tuple[int, bytes]:
    """One request to the review server."""
    host, port = server.server_address[0], server.server_address[1]
    connection = http.client.HTTPConnection(host, port, timeout=10)
    try:
        headers = {"Content-Type": "application/x-www-form-urlencoded"} if body else {}
        connection.request("POST" if body else "GET", path, body=body, headers=headers)
        answer = connection.getresponse()
        return answer.status, answer.read()
    finally:
        connection.close()


def test_the_step_of_the_review_is_the_selection_step(tmp_path: Path) -> None:
    job = make_job(tmp_path)
    from nightlab.job import open_job

    assert selection_step(open_job(job)) == "cull"


def test_the_page_shows_the_photos_and_their_state(tmp_path: Path) -> None:
    from nightlab.job import open_job

    job = open_job(make_job(tmp_path))
    items = collect(job, "cull")
    assert [item.stem for item in items] == ["A1", "A2"]
    server = ReviewServer(("127.0.0.1", 0), job, "cull")
    with running(server):
        status, body = request(server, "/")
    assert status == 200
    page = body.decode("utf-8")
    assert "A1" in page and "A2" in page
    assert "keep" in page and "reject" in page


def test_the_picture_of_a_photo_is_served(tmp_path: Path) -> None:
    from nightlab.job import open_job

    job = open_job(make_job(tmp_path))
    server = ReviewServer(("127.0.0.1", 0), job, "cull")
    with running(server):
        status, body = request(server, "/photo/A1")
    assert status == 200
    assert body[:2] == b"\xff\xd8"  # a JPEG


def test_a_click_is_saved_at_once(tmp_path: Path) -> None:
    from nightlab.job import open_job

    job = open_job(make_job(tmp_path))
    server = ReviewServer(("127.0.0.1", 0), job, "cull")
    with running(server):
        status, _ = request(server, "/decide", b"photo=A1&choice=keep")
    assert status == 303
    selection = Selection.load(job.root / SELECTION_FILE)
    assert selection.get("A1") == KEEP


def test_an_unknown_photo_is_refused(tmp_path: Path) -> None:
    from nightlab.job import open_job

    job = open_job(make_job(tmp_path))
    server = ReviewServer(("127.0.0.1", 0), job, "cull")
    with running(server):
        status, _ = request(server, "/decide", b"photo=../etc/passwd&choice=keep")
    assert status == 400
    assert not Selection.load(job.root / SELECTION_FILE).decisions


def test_the_review_shows_the_photos_that_are_not_delivered(tmp_path: Path) -> None:
    from nightlab.job import open_job

    output = make_job(tmp_path)
    job = open_job(output)
    config = load_config(job.config_path)
    run(job, config, make_registry())
    items = collect(open_job(output), "cull")
    # A1 was rejected by the judge, A2 was delivered: only A1 is left to look at
    assert [item.stem for item in items] == ["A1"]
    assert items[0].reason == "odd number"


def test_a_photo_in_the_pipeline_is_shown_with_its_developed_file(tmp_path: Path) -> None:
    from nightlab.job import open_job

    output = make_job(tmp_path)
    job = open_job(output)
    config = load_config(job.config_path)
    run(job, config, make_registry())
    # A2 was delivered: take it back into the pipeline, without the link of the import
    (job.output / "A2.JPG").unlink()
    for step in ("export", "crop", "retouch", "style", "local"):
        (job.step_dir(step) / "A2.JPG").unlink()
    items = collect(open_job(output), "cull")
    assert [item.stem for item in items] == ["A1", "A2"]
    # the picture of a photo is the most advanced file of it, not the original
    assert items[1].file == job.step_dir("develop") / "A2.JPG"
    assert items[1].state == "waiting"


def test_the_camera_jpeg_is_read_for_the_picture_of_a_raw(tmp_path: Path) -> None:
    from nightlab.job import open_job

    job = open_job(make_job(tmp_path))
    items = collect(job, "cull")
    assert items[0].file is not None
    assert items[0].sources  # the files the picture is read from


def test_the_decisions_of_the_owner_are_shown(tmp_path: Path) -> None:
    from nightlab.job import open_job

    job = open_job(make_job(tmp_path))
    selection = Selection(job.root / SELECTION_FILE)
    selection.set("A2", REJECT)
    selection.save()
    items = collect(job, "cull")
    assert items[1].decision == REJECT


def test_the_server_listens_on_the_loopback_address_only(tmp_path: Path) -> None:
    from nightlab.job import open_job

    job = open_job(make_job(tmp_path))
    server = ReviewServer(("127.0.0.1", 0), job, "cull")
    try:
        assert server.server_address[0] == "127.0.0.1"
        assert server.url.startswith("http://127.0.0.1:")
    finally:
        server.server_close()


def test_the_command_needs_a_job(tmp_path: Path) -> None:
    from nightlab.cli import main

    assert main(["review", "--job", str(tmp_path / "nothing")]) == 1


def test_the_command_refuses_a_bad_port(tmp_path: Path) -> None:
    from nightlab.cli import main

    output = make_job(tmp_path)
    assert main(["review", "--job", str(output), "--port", "0"]) == 1
