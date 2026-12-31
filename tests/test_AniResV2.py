from spandrel.architectures.AniResV2 import AniResV2, AniResV2Arch

from .util import (
    assert_loads_correctly,
    assert_size_requirements,
    skip_if_unchanged,
)

skip_if_unchanged(__file__)


def test_load():
    assert_loads_correctly(
        AniResV2Arch(),
        lambda: AniResV2(),
        lambda: AniResV2(scale=2, width=64, expand=128, blocks=4, gate="none"),
        lambda: AniResV2(scale=3, width=128, expand=192, blocks=3, gate="tanh"),
        lambda: AniResV2(scale=4, width=128, expand=256, blocks=4, gate="tanh"),
        lambda: AniResV2(in_nc=1),
        lambda: AniResV2(in_nc=3),
    )


def test_size_requirements():
    arch = AniResV2Arch()
    for scale in (2, 3, 4):
        model = AniResV2(scale=scale, width=32, expand=64, blocks=2, gate="none")
        assert_size_requirements(arch.load(model.state_dict()))
