from spandrel.architectures.NERVE import NERVE, NERVEArch

from .util import (
    ModelFile,
    TestImage,
    assert_image_inference,
    assert_loads_correctly,
    disallowed_props,
    skip_if_unchanged,
)

skip_if_unchanged(__file__)


def test_load():
    assert_loads_correctly(
        NERVEArch(),
        lambda: NERVE(),
        lambda: NERVE(in_ch=1, out_ch=1),
        lambda: NERVE(dim=8),
        lambda: NERVE(dim=32),
        lambda: NERVE(n_blocks=1),
        lambda: NERVE(n_blocks=4),
        lambda: NERVE(upscale=1),
        lambda: NERVE(upscale=2),
        lambda: NERVE(upscale=3),
    )


def test_NERVE_2x(snapshot):
    file = ModelFile.from_url(
        "https://huggingface.co/Phips/NERVE/resolve/main/models/2x_NERVE_release.safetensors",
        name="2x_NERVE_release.safetensors",
    )
    model = file.load_model()
    assert model == snapshot(exclude=disallowed_props)
    assert isinstance(model.model, NERVE)
    assert_image_inference(
        file,
        model,
        [TestImage.SR_16, TestImage.SR_32, TestImage.SR_64],
    )
