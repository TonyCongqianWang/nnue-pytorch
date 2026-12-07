import torch

from ..config import ModelConfig, NNUEConfig
from ..model import NNUEModel
from ..modules.stack_table import use_checkpoint_stack_table
from .serialize import NNUEReader


def load_model(
    filename: str,
    feature_name: str,
    config: ModelConfig,
) -> NNUEModel:
    if filename.endswith(".pt"):
        model = torch.load(filename, weights_only=False)
        model.eval()
        return model.model

    elif filename.endswith(".ckpt"):
        from ..nnue import NNUE

        checkpoint = torch.load(filename, map_location="cpu", weights_only=False)
        nnue_config = NNUEConfig(model_config=config, features=feature_name)
        use_checkpoint_stack_table(nnue_config, checkpoint)
        model = NNUE(config=nnue_config)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        return model.model

    elif filename.endswith(".nnue"):
        with open(filename, "rb") as f:
            reader = NNUEReader(f, feature_name, config)
        return reader.model

    else:
        raise ValueError("Invalid filetype: " + str(filename))
