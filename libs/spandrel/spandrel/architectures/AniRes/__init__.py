from typing_extensions import override

from spandrel.util import KeyCondition, get_seq_len

from ...__helpers.model_descriptor import Architecture, ImageModelDescriptor, StateDict
from .__arch.AniRes import AniRes

_SUPPORTED_SCALES = (2, 3, 4)


class AniResArch(Architecture[AniRes]):
    def __init__(self) -> None:
        super().__init__(
            id="AniRes",
            name="AniRes",
            detect=KeyCondition.has_all(
                "stem.0.weight",
                "stem.0.bias",
                "body.0.body.0.weight",
                "body.0.body.2.weight",
                "body.0.body.4.weight",
                KeyCondition.has_any(
                    *(f"heads.{s}.residual.weight" for s in _SUPPORTED_SCALES)
                ),
                KeyCondition.has_any(
                    *(f"heads.{s}.near.weight" for s in _SUPPORTED_SCALES)
                ),
            ),
        )

    @override
    def load(self, state_dict: StateDict) -> ImageModelDescriptor[AniRes]:
        in_nc = state_dict["stem.0.weight"].shape[1]
        width = state_dict["stem.0.weight"].shape[0]
        blocks = get_seq_len(state_dict, "body")
        gate = "tanh" if "body.0.gate.weight" in state_dict else "none"

        scale: int | None = None
        for candidate in _SUPPORTED_SCALES:
            if f"heads.{candidate}.residual.weight" in state_dict:
                scale = candidate
                break
        if scale is None:
            raise ValueError("Could not determine AniRes scale from state dict")

        expected_out = in_nc * scale * scale
        actual_out = state_dict[f"heads.{scale}.residual.weight"].shape[0]
        if actual_out != expected_out:
            raise ValueError(
                f"Unexpected AniRes head output channels for {scale}x: "
                f"expected {expected_out}, got {actual_out}"
            )

        model = AniRes(
            width=width,
            blocks=blocks,
            gate=gate,
            scale=scale,
            in_nc=in_nc,
        )

        return ImageModelDescriptor(
            model,
            state_dict,
            architecture=self,
            purpose="SR",
            tags=[f"{width}nf", f"{blocks}nb", f"gate:{gate}"],
            supports_half=True,
            supports_bfloat16=True,
            scale=scale,
            input_channels=in_nc,
            output_channels=in_nc,
        )


__all__ = ["AniRes", "AniResArch"]
