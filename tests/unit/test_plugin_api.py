"""Plugin API and registry de-duplication."""

from nightlab import engine
from nightlab.registry import Registry
from tests.fakes import FakeA


def test_registry_dedupes_same_class_and_warns_on_collision() -> None:
    reg = Registry([FakeA, FakeA])
    assert [i.name for i in reg.all()] == ["fake_a"]
    assert reg.warnings == []

    class Other(FakeA):
        pass

    reg.add(Other)
    assert len(reg.warnings) > 0
    assert "fake_a" in reg.warnings[0]
    assert isinstance(reg.get("local", "fake_a"), FakeA)
    assert not isinstance(reg.get("local", "fake_a"), Other)


def test_builtin_tools_list_has_no_duplicates() -> None:
    names = [(i.name, i.steps) for i in Registry.from_entry_points().all()]
    assert len(names) == len(set(names))


def test_plugin_api_and_py_typed() -> None:
    from importlib.resources import files

    import nightlab.plugin as plugin

    assert set(plugin.__all__) >= {"Tool", "ImportTool", "ToolContext", "PhotoError"}
    for name in plugin.__all__:
        assert hasattr(plugin, name)
    assert files("nightlab").joinpath("py.typed").is_file()
    assert engine.PhotoError is plugin.PhotoError
