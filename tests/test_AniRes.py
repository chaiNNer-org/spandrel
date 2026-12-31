from spandrel.architectures.AniRes import AniRes, AniResArch

from .util import (
    assert_loads_correctly,
    assert_size_requirements,
    skip_if_unchanged,
)

skip_if_unchanged(__file__)


def test_load():
    assert_loads_correctly(
        AniResArch(),
        lambda: AniRes(),
        lambda: AniRes(scale=2),
        lambda: AniRes(scale=3),
        lambda: AniRes(scale=4),
        lambda: AniRes(width=16),
        lambda: AniRes(width=64),
        lambda: AniRes(blocks=2),
        lambda: AniRes(blocks=5),
        lambda: AniRes(blocks=8),
        lambda: AniRes(gate="tanh"),
        lambda: AniRes(gate="none"),
        lambda: AniRes(in_nc=1),
        lambda: AniRes(in_nc=3),
        lambda: AniRes(in_nc=4),
    )


def test_size_requirements():
    arch = AniResArch()
    for scale in (2, 3, 4):
        model = AniRes(scale=scale)
        assert_size_requirements(arch.load(model.state_dict()))
