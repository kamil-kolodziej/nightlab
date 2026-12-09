"""Archive-backed catalogue entries: verify the archive, extract members, verify each member."""

import hashlib
import io
import stat
import zipfile
from pathlib import Path

import pytest

from nightlab import models
from nightlab.models import ArchiveMember, ModelError, ModelSpec, ensure_model, is_cached
from tests.unit.test_models import FakeFetch, leftovers

ENCODER = b"encoder-weights" * 50
DECODER = b"decoder-weights" * 20


def make_archive(entries: dict[str, bytes] | None = None) -> bytes:
    entries = (
        entries
        if entries is not None
        else {"pkg/encoder.onnx": ENCODER, "pkg/decoder.onnx": DECODER}
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("pkg/config.json", b"{}")
        for name, data in entries.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def make_spec(
    archive: bytes | None = None, members: tuple[ArchiveMember, ...] | None = None
) -> ModelSpec:
    archive = archive if archive is not None else make_archive()
    if members is None:
        members = (
            ArchiveMember("pkg/encoder.onnx", hashlib.sha256(ENCODER).hexdigest(), len(ENCODER)),
            ArchiveMember("pkg/decoder.onnx", hashlib.sha256(DECODER).hexdigest(), len(DECODER)),
        )
    return ModelSpec(
        name="packed",
        url="https://models.example.org/files/packed.dtmodel",
        sha256=hashlib.sha256(archive).hexdigest(),
        size=len(archive),
        license="MIT",
        license_url="https://example.org/license",
        source="https://example.org",
        members=members,
    )


@pytest.fixture(autouse=True)
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "cache"
    monkeypatch.setenv("NIGHTLAB_MODELS_DIR", str(path))
    return path


def test_members_are_extracted_and_the_archive_is_not_kept(cache: Path) -> None:
    archive = make_archive()
    spec = make_spec(archive)
    fetch = FakeFetch(data=archive)
    path = ensure_model(spec, fetch=fetch)
    folder = cache / "packed"
    assert path == folder / "encoder.onnx"  # the first member
    assert (folder / "encoder.onnx").read_bytes() == ENCODER
    assert (folder / "decoder.onnx").read_bytes() == DECODER
    assert sorted(p.name for p in folder.iterdir() if not p.name.startswith(".")) == [
        "decoder.onnx",
        "encoder.onnx",
    ]
    assert leftovers(cache) == []
    assert is_cached(spec)
    assert models.member_path(spec, "decoder.onnx") == folder / "decoder.onnx"


def test_second_call_downloads_nothing(cache: Path) -> None:
    archive = make_archive()
    spec = make_spec(archive)
    ensure_model(spec, fetch=FakeFetch(data=archive))
    fetch = FakeFetch(data=archive)
    ensure_model(spec, fetch=fetch)
    assert fetch.calls == []


def test_archive_checksum_mismatch_leaves_nothing(cache: Path) -> None:
    archive = make_archive()
    spec = make_spec(archive)
    other = bytearray(archive)
    other[-1] ^= 0xFF
    with pytest.raises(ModelError, match="checksum"):
        ensure_model(spec, fetch=FakeFetch(data=bytes(other)))
    assert not is_cached(spec)
    assert leftovers(cache) == []
    assert not (cache / "packed" / "encoder.onnx").exists()


def test_member_checksum_mismatch_is_an_error_and_leaves_nothing(cache: Path) -> None:
    archive = make_archive()
    wrong = (
        ArchiveMember("pkg/encoder.onnx", "0" * 64, len(ENCODER)),
        ArchiveMember("pkg/decoder.onnx", hashlib.sha256(DECODER).hexdigest(), len(DECODER)),
    )
    spec = make_spec(archive, wrong)
    with pytest.raises(ModelError, match=r"pkg/encoder\.onnx.*checksum"):
        ensure_model(spec, fetch=FakeFetch(data=archive))
    assert not is_cached(spec)
    assert leftovers(cache) == []
    assert [p for p in (cache / "packed").iterdir() if p.suffix == ".onnx"] == []


def test_missing_member_is_an_error(cache: Path) -> None:
    archive = make_archive({"pkg/encoder.onnx": ENCODER})
    spec = make_spec(archive)
    with pytest.raises(ModelError, match=r"pkg/decoder\.onnx.*not in the archive"):
        ensure_model(spec, fetch=FakeFetch(data=archive))
    assert leftovers(cache) == []


def test_member_larger_than_declared_is_rejected(cache: Path) -> None:
    archive = make_archive()
    small = (
        ArchiveMember("pkg/encoder.onnx", hashlib.sha256(ENCODER).hexdigest(), len(ENCODER) - 1),
        ArchiveMember("pkg/decoder.onnx", hashlib.sha256(DECODER).hexdigest(), len(DECODER)),
    )
    spec = make_spec(archive, small)
    with pytest.raises(ModelError, match="size"):
        ensure_model(spec, fetch=FakeFetch(data=archive))
    assert leftovers(cache) == []


def test_symlink_member_is_rejected(cache: Path) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        info = zipfile.ZipInfo("pkg/encoder.onnx")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(info, b"/etc/passwd")
        archive.writestr("pkg/decoder.onnx", DECODER)
    data = buffer.getvalue()
    members = (
        ArchiveMember("pkg/encoder.onnx", hashlib.sha256(b"/etc/passwd").hexdigest(), 11),
        ArchiveMember("pkg/decoder.onnx", hashlib.sha256(DECODER).hexdigest(), len(DECODER)),
    )
    spec = make_spec(data, members)
    with pytest.raises(ModelError, match="symbolic link"):
        ensure_model(spec, fetch=FakeFetch(data=data))
    assert leftovers(cache) == []


@pytest.mark.parametrize("evil", ["../escape.onnx", "/abs/escape.onnx", "pkg/../../escape.onnx"])
def test_archive_with_traversing_entry_is_rejected(cache: Path, evil: str, tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("pkg/encoder.onnx", ENCODER)
        archive.writestr("pkg/decoder.onnx", DECODER)
        archive.writestr(evil, b"owned")
    data = buffer.getvalue()
    spec = make_spec(data)
    with pytest.raises(ModelError, match="unsafe"):
        ensure_model(spec, fetch=FakeFetch(data=data))
    assert not (tmp_path / "escape.onnx").exists()
    assert not (cache / "escape.onnx").exists()
    assert leftovers(cache) == []


@pytest.mark.parametrize(
    "path",
    ["../x.onnx", "/x.onnx", "a/../x.onnx", "a//x.onnx", "a\\x.onnx", "", "a/", ".hidden"],
)
def test_unsafe_member_paths_are_rejected_in_the_spec(path: str) -> None:
    with pytest.raises(ValueError, match="member"):
        make_spec(members=(ArchiveMember(path, "0" * 64, 5),))


def test_members_must_have_distinct_file_names() -> None:
    members = (ArchiveMember("a/x.onnx", "0" * 64, 5), ArchiveMember("b/x.onnx", "1" * 64, 5))
    with pytest.raises(ValueError, match="same file name"):
        make_spec(members=members)


def test_member_checksum_must_be_hexadecimal() -> None:
    with pytest.raises(ValueError, match="sha256"):
        make_spec(members=(ArchiveMember("a/x.onnx", "nothex", 5),))


def test_cached_member_is_reverified(cache: Path) -> None:
    archive = make_archive()
    spec = make_spec(archive)
    ensure_model(spec, fetch=FakeFetch(data=archive))
    (cache / "packed" / "decoder.onnx").write_bytes(b"tampered")
    models._VERIFIED.clear()
    assert not is_cached(spec)
    fetch = FakeFetch(data=archive)
    ensure_model(spec, fetch=fetch)  # downloads again and repairs
    assert len(fetch.calls) == 1
    assert (cache / "packed" / "decoder.onnx").read_bytes() == DECODER


def test_plain_entries_are_unchanged() -> None:
    plain = ModelSpec(
        "plain", "https://models.example.org/m.onnx", "0" * 64, 5, "MIT", "https://x", "https://x"
    )
    assert plain.members == ()


def test_models_list_shows_archive_entries(
    cache: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from nightlab.cli import main

    archive = make_archive()
    spec = make_spec(archive)
    monkeypatch.setattr(models, "BUILTIN_MODELS", (spec,))
    assert main(["models", "list"]) == 0
    out = capsys.readouterr().out
    assert "packed" in out and "no" in out
    monkeypatch.setattr(models, "default_fetch", FakeFetch(data=archive))
    assert main(["models", "download", "packed"]) == 0
    assert (cache / "packed" / "decoder.onnx").is_file()
    assert main(["models", "list"]) == 0
    assert "yes" in capsys.readouterr().out
