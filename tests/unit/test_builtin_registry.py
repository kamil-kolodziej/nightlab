from nightlab.config import default_config_path, load_config, validate
from nightlab.registry import Registry


def test_entry_points_contain_all_builtins() -> None:
    reg = Registry.from_entry_points()
    assert reg.warnings == []
    for step, name in [
        ("import", "link"),
        ("import", "copy"),
        ("develop", "basic"),
        ("local", "clahe"),
        ("style", "clahe"),
        ("export", "jpeg"),
        ("deliver", "copy"),
        ("cull", "blur"),
        ("cull", "series"),
        ("cull", "exposure"),
        ("cull", "duplicates"),
        ("cull", "eyes"),
        ("cull", "aesthetic"),
        ("develop", "darktable"),
        ("local", "face_light"),
        ("local", "sky"),
        ("style", "lut"),
        ("crop", "level"),
        ("export", "webp"),
        ("export", "avif"),
    ]:
        assert reg.has(step, name), (step, name)
    assert reg.get("import", "copy") is not reg.get("deliver", "copy")


def test_tools_listing_has_metadata() -> None:
    infos = {(i.name, i.steps): i for i in Registry.from_entry_points().all()}
    basic = infos[("basic", ("develop",))]
    assert basic.accepts == ("raw",) and basic.produces == "tiff"
    jpeg = infos[("jpeg", ("export",))]
    assert jpeg.produces == "jpeg"
    assert ("clahe", ("local", "style")) in infos


def test_default_config_validates_with_real_registry() -> None:
    assert validate(load_config(default_config_path()), Registry.from_entry_points()) == []
