"""Append quantized potential heads to a legacy NNUE."""

import argparse
import shutil
import struct
from dataclasses import replace
from pathlib import Path

import torch

from model import NNUEReader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.resolve() in (args.base.resolve(), args.model.resolve()):
        parser.error("Use a separate output path.")

    trained = torch.load(args.model, map_location="cpu", weights_only=False)
    trained_stacks = trained.model.layer_stacks
    config = replace(trained.config.model_config, ft_hier_factors=False, ls_factors="")
    with args.base.open("rb") as stream:
        base = NNUEReader(stream, trained.config.features, config).model
        if stream.read(1):
            raise ValueError("Expected a legacy NNUE as the base network.")

    stacks = base.layer_stacks
    if not torch.equal(stacks.stack_fallback, trained_stacks.stack_fallback):
        raise ValueError("Head stack mapping does not match the base network.")

    linear = trained_stacks.potential.linear
    biases, weights = base.quantization.quantize_fc_layer(
        linear.bias.detach(), linear.weight.detach(), "ls_output"
    )
    weights = torch.nn.functional.pad(weights, (0, -weights.shape[1] % 32))

    with args.base.open("rb") as source, args.output.open("wb") as target:
        shutil.copyfileobj(source, target)
        # Two scalar readouts per stored stack, in upper/lower order.
        target.write(b"POT2")
        for bias, weight in zip(biases.tolist(), weights.numpy(), strict=True):
            target.write(struct.pack("<i", bias))
            target.write(weight.tobytes())


if __name__ == "__main__":
    main()
