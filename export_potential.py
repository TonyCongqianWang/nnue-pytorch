"""Append quantized potential heads and their calibration to a legacy NNUE."""

import argparse
import shutil
import struct
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from data_loader import SparseBatchProvider
from model import NNUEReader

# Wire format POT1, shared with Stockfish's nnue/network.cpp. First come two
# scalar affines per stored stack, then four floats per score knot:
# mean and inverse standard deviation for the upper head, then the lower.
SCORE_MIN = -2048
SCORE_STEP = 32
SCORE_KNOTS = 129
MIN_SAMPLES_PER_KNOT = 128
MIN_STDDEV = 1.0


@torch.inference_mode()
def calibrate(model, data, count, device):
    model = model.to(device).eval()
    samples = SparseBatchProvider(
        model.input_feature_name,
        [str(data)],
        batch_size=8192,
        cyclic=False,
        num_workers=4,
        device=device,
        ls_keys=model.ls_keys,
    )
    knots = np.arange(SCORE_KNOTS)
    counts = np.zeros(SCORE_KNOTS)
    sums = np.zeros((2, SCORE_KNOTS))
    squares = np.zeros_like(sums)
    remaining = count
    scale = model.quantization.nnue2score
    for us, them, white, black, _outcome, _score, stacks in samples:
        main, heads = model(us, them, white, black, stacks, return_potential=True)
        # Match the engine's truncation to an integer after removing the
        # trainer's extra output precision.
        precision = model.quantization.weight_scale_out
        main = ((main * (scale * precision)).round() / precision).trunc()
        main = main[:remaining, 0].cpu().numpy()
        residuals = (heads[:remaining] * scale).cpu().numpy().astype(np.float64)
        bins = np.rint((main - SCORE_MIN) / SCORE_STEP)
        bins = bins.clip(0, SCORE_KNOTS - 1).astype(np.int64)
        counts += np.bincount(bins, minlength=SCORE_KNOTS)
        for head in range(2):
            values = residuals[:, head]
            sums[head] += np.bincount(bins, values, minlength=SCORE_KNOTS)
            squares[head] += np.bincount(bins, values**2, minlength=SCORE_KNOTS)
        remaining -= len(main)
        if remaining == 0:
            break

    observed = counts >= MIN_SAMPLES_PER_KNOT
    if not observed.any():
        raise ValueError(f"Too few calibration positions ({int(counts.sum())})")

    # Pool the tails by using the nearest populated knot. Interpolate gaps
    # inside the observed range and floor the variance for nearly constant heads.
    means = sums[:, observed] / counts[observed]
    variances = squares[:, observed] / counts[observed] - means**2
    table = np.empty((SCORE_KNOTS, 4), dtype="<f4")
    for head in range(2):
        table[:, 2 * head] = np.interp(knots, knots[observed], means[head])
        variance = np.interp(knots, knots[observed], variances[head])
        table[:, 2 * head + 1] = 1.0 / np.sqrt(variance.clip(min=MIN_STDDEV**2))
    print(
        f"Calibrated on {int(counts.sum()):,} positions across "
        f"{int(observed.sum())} populated score bins."
    )
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1_000_000)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if (
        args.count < MIN_SAMPLES_PER_KNOT
        or args.base.resolve() == args.output.resolve()
    ):
        parser.error(
            "Use a separate output path and at least 128 calibration positions."
        )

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
    stacks.add_potential_heads()
    stacks.potential.load_state_dict(trained_stacks.potential.state_dict())

    linear = stacks.potential.linear
    biases, weights = base.quantization.quantize_fc_layer(
        linear.bias.detach(), linear.weight.detach(), "ls_output"
    )
    weights = torch.nn.functional.pad(weights, (0, -weights.shape[1] % 32))
    table = calibrate(base, args.data, args.count, args.device)

    with args.base.open("rb") as source, args.output.open("wb") as target:
        shutil.copyfileobj(source, target)
        target.write(b"POT1")
        for bias, weight in zip(biases.tolist(), weights.numpy(), strict=True):
            target.write(struct.pack("<i", bias))
            target.write(weight.tobytes())
        target.write(table.tobytes())


if __name__ == "__main__":
    main()
