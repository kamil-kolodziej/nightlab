from typing import Any

from nightlab.registry import Registry, UnknownToolError
from tests.fakes import FakeA, FakeDevelop, FakeExport


class Dual:
    name = "dual"
    steps = frozenset({"local", "style"})
    accepts = frozenset({"jpeg"})
    produces = None

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        return []


class DualDeliver(Dual):
    steps = frozenset({"deliver"})
    accepts = frozenset({"raw"})


class ImportToolFake:
    name = "imp"
    steps = frozenset({"import"})
    needs_input = True

    def run_import(self, *a: Any) -> list[Any]:
        return []

    def validate_options(self, options: dict[str, Any]) -> list[str]:
        return []


def test_lookup_by_step_and_name() -> None:
    reg = Registry([FakeDevelop, FakeExport])
    assert isinstance(reg.get("develop", "fake_develop"), FakeDevelop)
    assert reg.available("develop") == ["fake_develop"]
    assert reg.available("export") == ["fake_export"]


def test_unknown_raises() -> None:
    reg = Registry([FakeDevelop])
    try:
        reg.get("export", "fake_develop")
    except UnknownToolError as exc:
        assert "fake_develop" in str(exc)
    else:
        raise AssertionError("expected UnknownToolError")
    assert issubclass(UnknownToolError, KeyError)


def test_same_name_two_steps_two_tools() -> None:
    reg = Registry([Dual, DualDeliver])
    assert reg.get("local", "dual") is not reg.get("deliver", "dual")
    assert reg.get("local", "dual") is reg.get("style", "dual")


def test_all_listing() -> None:
    reg = Registry([FakeA, ImportToolFake])
    infos = {i.name: i for i in reg.all()}
    assert infos["imp"].steps == ("import",)
    assert infos["imp"].accepts == ()
    assert infos["fake_a"].accepts == ("jpeg", "tiff")
    assert infos["fake_a"].produces is None


def test_broken_entry_point_is_skipped(monkeypatch: Any) -> None:
    class GoodEP:
        name = "develop.fake"

        def load(self) -> type:
            return FakeDevelop

    class BadEP:
        name = "develop.bad"

        def load(self) -> type:
            raise ImportError("no such module")

    import nightlab.registry as mod

    monkeypatch.setattr(mod, "entry_points", lambda group: [BadEP(), GoodEP()])
    reg = Registry.from_entry_points()
    assert reg.has("develop", "fake_develop")
    assert len(reg.warnings) == 1
    assert "develop.bad" in reg.warnings[0]
