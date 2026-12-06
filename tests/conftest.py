import pytest

from dejaview.synth import ClipSpec, make_clip


@pytest.fixture(scope="session")
def clip_factory(tmp_path_factory):
    """Render (and cache) a synthetic clip for a ClipSpec; returns its path."""
    root = tmp_path_factory.mktemp("clips")
    cache: dict[str, str] = {}

    def make(name: str, spec: ClipSpec) -> str:
        if name not in cache:
            cache[name] = str(make_clip(spec, root / f"{name}.mp4"))
        return cache[name]

    return make
