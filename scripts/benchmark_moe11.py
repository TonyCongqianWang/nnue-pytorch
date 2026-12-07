"""Measure the dense challenger pass at the default widths."""

import argparse

import torch
from torch.utils.benchmark import Timer

from model.config import ModelConfig
from model.modules.layer_stacks import LayerStacks
from model.modules.moe11 import EXPERTS
from model.quantize import QuantizationManager


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--chunk", type=int, default=8192)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-qat", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(11)
    torch.set_num_threads(args.threads)
    config = ModelConfig(moe11=True, ls_factors="")
    quantize = not args.no_qat
    stacks = LayerStacks(
        EXPERTS, config, QuantizationManager(config.quantize_config)
    ).to(args.device)
    ft = torch.rand(args.batch_size, config.L1, device=args.device, requires_grad=True)
    primary = torch.randint(EXPERTS, (len(ft),), device=args.device)
    challenger = (primary + 1) % EXPERTS

    def forward(probe):
        weights = stacks.prepare(quantize)
        y = stacks(ft, primary, quantize, quantize, weights)
        if not probe:
            return y
        with torch.no_grad():
            detached = tuple((w.detach(), b.detach()) for w, b in weights)
            pieces = [
                stacks(x, ids, quantize, quantize, detached)
                for x, ids in zip(
                    ft.detach().split(args.chunk), challenger.split(args.chunk)
                )
            ]
        return y, torch.cat(pieces)

    def saved_bytes(probe):
        saved = {}

        def pack(tensor):
            storage = tensor.untyped_storage()
            saved[storage.data_ptr()] = storage.nbytes()
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            predictions = forward(probe)
        held_output = predictions[1].nbytes if probe else 0
        return sum(saved.values()), held_output

    for probe in (False, True):
        timer = Timer(
            "forward(probe)",
            globals={"forward": forward, "probe": probe},
            num_threads=args.threads,
        ).blocked_autorange(min_run_time=1)
        retained, challenger_output = saved_bytes(probe)
        print(
            f"probe={probe} median_ms={timer.median * 1000:.3f} "
            f"autograd_saved_bytes={retained} challenger_output_bytes={challenger_output}"
        )


if __name__ == "__main__":
    main()
