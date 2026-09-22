from typing_extensions import override

from spandrel.util import (
    KeyCondition,
    get_scale_and_output_channels,
    get_seq_len,
)

from ...__helpers.model_descriptor import Architecture, ImageModelDescriptor, StateDict
from .__arch.nerve_arch import NERVE


class NERVEArch(Architecture[NERVE]):
    def __init__(
        self,
    ) -> None:
        super().__init__(
            id="NERVE",
            name="NERVE",
            detect=KeyCondition.has_all(
                "stem.weight",
                "blocks.0.conv1.weight",
                "upsampler.0.weight",
            ),
        )

    @override
    def load(self, state_dict: StateDict) -> ImageModelDescriptor[NERVE]:
        state = state_dict

        in_ch = state["stem.weight"].shape[1]
        dim = state["stem.weight"].shape[0]
        n_blocks = get_seq_len(state, "blocks")
        scale, out_ch = get_scale_and_output_channels(
            state["upsampler.0.weight"].shape[0], in_ch
        )

        model = NERVE(
            in_ch=in_ch,
            out_ch=out_ch,
            dim=dim,
            n_blocks=n_blocks,
            upscale=scale,
        )

        return ImageModelDescriptor(
            model,
            state,
            architecture=self,
            purpose="Restoration" if scale == 1 else "SR",
            tags=[f"{dim}dim", f"{n_blocks}nb"],
            supports_half=True,
            supports_bfloat16=True,
            scale=scale,
            input_channels=in_ch,
            output_channels=out_ch,
        )


__all__ = ["NERVEArch", "NERVE"]
