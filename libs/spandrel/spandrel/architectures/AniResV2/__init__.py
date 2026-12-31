from typing_extensions import override

from spandrel.util import KeyCondition, get_seq_len

from ...__helpers.model_descriptor import Architecture, ImageModelDescriptor, StateDict
from .__arch.AniResV2 import AniResV2

_SUPPORTED_SCALES = (2, 3, 4)


class AniResV2Arch(Architecture[AniResV2]):
    def __init__(self) -> None:
        super().__init__(
            id="AniResV2",
            name="AniRes v2",
            detect=KeyCondition.has_all(
                "stem.0.weight",
                "stem.0.bias",
                "body.0.body.0.weight",
                "body.0.body.2.weight",
                KeyCondition.has_any(*(f"heads.{s}.proj.weight" for s in _SUPPORTED_SCALES)),
                KeyCondition.has_any(*(f"heads.{s}.proj.bias" for s in _SUPPORTED_SCALES)),
            ),
        )

    @override
    def load(self, state_dict: StateDict) -> ImageModelDescriptor[AniResV2]:
        stem_in = state_dict["stem.0.weight"].shape[1]
        if stem_in % 4 != 0:
            raise ValueError(f"Expected AniResV2 stem input channels divisible by 4, got {stem_in}")
        in_nc = stem_in // 4
        width = state_dict["stem.0.weight"].shape[0]
        expand = state_dict["body.0.body.0.weight"].shape[0]
        blocks = get_seq_len(state_dict, "body")
        gate = "tanh" if "body.0.gate.weight" in state_dict else "none"

        scale: int | None = None
        for candidate in _SUPPORTED_SCALES:
            if f"heads.{candidate}.proj.weight" in state_dict:
                scale = candidate
                break
        if scale is None:
            raise ValueError("Could not determine AniResV2 scale from state dict")

        expected_out = in_nc * (2 * scale) ** 2
        actual_out = state_dict[f"heads.{scale}.proj.weight"].shape[0]
        if actual_out != expected_out:
            raise ValueError(
                f"Unexpected AniResV2 head output channels for {scale}x: "
                f"expected {expected_out}, got {actual_out}"
            )

        model = AniResV2(
            width=width,
            expand=expand,
            blocks=blocks,
            gate=gate,
            scale=scale,
            p=2,
            in_nc=in_nc,
        )

        return ImageModelDescriptor(
            model,
            state_dict,
            architecture=self,
            purpose="SR",
            tags=[f"{width}nf", f"{expand}ne", f"{blocks}nb", f"gate:{gate}"],
            supports_half=True,
            supports_bfloat16=True,
            scale=scale,
            input_channels=in_nc,
            output_channels=in_nc,
        )


__all__ = ["AniResV2", "AniResV2Arch"]
