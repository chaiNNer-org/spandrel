from spandrel.architectures.HEART import HEART, HEARTArch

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
        HEARTArch(),
        lambda: HEART(),
        lambda: HEART(in_chans=1),
        lambda: HEART(embed_dim=60),
        lambda: HEART(depths=(2, 2, 2), num_heads=(6, 6, 6)),
        lambda: HEART(num_feat=32),
        lambda: HEART(upscale=2),
        lambda: HEART(rib_hidden_dim=16),
        lambda: HEART(mlp_ratio=4.0),
        lambda: HEART(ape=True),
        lambda: HEART(patch_norm=False),
        lambda: HEART(resi_connection="identity"),
        lambda: HEART(compress_ratio=6),
        lambda: HEART(squeeze_factor=15),
    )


def test_HEART_4x(snapshot):
    file = ModelFile.from_url(
        "https://huggingface.co/Phips/HEART/resolve/main/models/heart_4x_pretrain.safetensors",
        name="heart_4x_pretrain.safetensors",
    )
    model = file.load_model()
    assert model == snapshot(exclude=disallowed_props)
    assert isinstance(model.model, HEART)
    assert_image_inference(
        file,
        model,
        [TestImage.SR_16, TestImage.SR_32, TestImage.SR_64],
    )
