import hashlib
import os
import sys
import warnings
from dataclasses import dataclass, field
from typing import Annotated, Literal

import torch
import tyro
from tyro.conf import OmitArgPrefixes, Positional

try:
    from data_loader.config import DataloaderSkipConfig
except ImportError as e:
    print(f"Error importing DataloaderSkipConfig: {e}")
    DataloaderSkipConfig = None

import model as M
from model.modules.moe11 import LOADER_KEY
from model.runtime import MatmulPrecision, configure_matmul, resolve_device
from model.utils.serialize import CountingExporter, NNUEWriter


@dataclass(frozen=True)
class SerializeConfig:
    # Flags and Options
    out_sha: bool = False
    """Ignore target file name and save as nn-<sha>.nnue. If target is a directory,
    the file is placed there; otherwise it goes to dirname(target) or CWD."""

    description: str | None = None
    """The description string to include in the network.
    Only works when serializing into a .nnue file."""

    compression: str | None = None
    """Deprecated option. Uncompressed format is always used."""

    ft_compression: str | None = None
    """Deprecated alias for compression."""

    histogram: bool = False
    """Print histograms for each expert (alias for --histogram-mode all)."""
    histogram_mode: Literal["auto", "none", "aggregate", "all"] = "auto"
    """Print layer histograms. Auto aggregates MOE11 exports across experts."""

    ft_perm: str | None = None
    """Path to a file that defines the permutation to use on the feature transformer."""

    ft_optimize: bool = False
    """Whether to perform full feature transformer optimization (ftperm.py)
    on the resulting network. This process is very time consuming."""

    ft_optimize_data: str | None = None
    """Path to the dataset to use for FT optimization."""

    ft_optimize_count: int = 10000
    """Number of positions to use for FT optimization."""

    use_cupy: Annotated[bool, tyro.conf.arg(name="cupy")] = True
    """Whether to run FT optimization on the resolved torch device.
    Disable this to force FT optimization to run on the CPU instead."""

    device: str = "0"
    """Device for FT optimization and, with --matmul-precision, learned LUT export."""

    matmul_precision: MatmulPrecision | None = None
    """Enable matched runtime on --device for learned LUT export and FT optimization."""

    loader_num_workers: int = 4
    """Number of workers to use for data loading during FT optimization."""

    dataloader_config: OmitArgPrefixes[DataloaderSkipConfig] = field(
        default_factory=DataloaderSkipConfig
        if DataloaderSkipConfig is not None
        else lambda: None
    )


@dataclass(frozen=True)
class CliConfig:
    # Positional arguments
    source: Positional[str]
    """Source file (can be .ckpt, .pt or .nnue)"""

    target: Positional[str]
    """Target file (can be .pt or .nnue)"""
    serialize_config: OmitArgPrefixes[SerializeConfig] = field(
        default_factory=SerializeConfig
    )
    nnue_config: OmitArgPrefixes[M.NNUEConfig] = field(default_factory=M.NNUEConfig)


@dataclass(frozen=True)
class EstimateConfig:
    """The config for --estimate-size: the model config only (no source/target)."""

    nnue_config: OmitArgPrefixes[M.NNUEConfig] = field(default_factory=M.NNUEConfig)


def main():
    # --estimate-size: dry-run the NNUEWriter with a CountingExporter to print
    # the expected .nnue size from the model config alone (no source/target)
    if "--estimate-size" in sys.argv:
        sys.argv.remove("--estimate-size")
        args = tyro.cli(EstimateConfig)
        nnue_config = args.nnue_config

        nnue = M.NNUE(config=nnue_config)
        counting = CountingExporter()
        NNUEWriter(nnue.model, verbose=False, exporter=counting)
        print(
            f"Estimated .nnue size: {counting.size:,} bytes "
            f"({counting.size / 2**20:.1f} MiB)"
        )
        return

    args = tyro.cli(CliConfig)
    serialize_config = args.serialize_config
    nnue_config = args.nnue_config
    feature_name = nnue_config.features
    runtime_device = None
    if serialize_config.matmul_precision is not None:
        runtime_device = resolve_device(serialize_config.device)
        configure_matmul(runtime_device.type, serialize_config.matmul_precision)

    comp = serialize_config.compression or serialize_config.ft_compression
    if comp is not None and comp.lower() != "none":
        warnings.warn(
            f"The compression flag ('{comp}') is currently inactive. "
            "Networks are serialized in uncompressed format matching Stockfish master.",
            UserWarning,
            stacklevel=2,
        )

    print(f"Converting {args.source} to {args.target}")

    # Treat --out-sha as targeting .nnue even if target doesn't end with .nnue
    target_is_nnue = serialize_config.out_sha or args.target.endswith(".nnue")

    model_description = serialize_config.description
    if args.source.endswith(".ckpt"):
        checkpoint = torch.load(
            args.source, map_location=torch.device("cpu"), weights_only=False
        )
        M.use_checkpoint_stack_table(nnue_config, checkpoint)
        nnue = M.NNUE(config=nnue_config)
        nnue.load_state_dict(checkpoint["state_dict"])
        nnue.eval()
    elif args.source.endswith(".pt"):
        nnue = torch.load(args.source, weights_only=False)
    elif args.source.endswith(".nnue"):
        with open(args.source, "rb") as f:
            reader = M.NNUEReader(
                f,
                feature_name,
                config=nnue_config.model_config,
            )
            nnue_config.model_config = reader.config
            nnue = M.NNUE(
                config=nnue_config,
            )
            nnue.model = reader.model
            if serialize_config.description is None:
                model_description = reader.description
    else:
        raise ValueError("Invalid network input format.")

    # Guarantee weights are clipped within valid range before export or optimization
    nnue.model.clip_weights(include_input=True)

    if serialize_config.ft_optimize and serialize_config.ft_perm is not None:
        raise ValueError("Options --ft_perm and --ft_optimize are mutually exclusive.")

    if serialize_config.ft_perm is not None and target_is_nnue:
        import ftperm

        if not args.source.endswith(".nnue"):
            nnue.model.input.coalesce()
            nnue.model.layer_stacks.coalesce_layer_stacks_inplace()

        ftperm.ft_permute(nnue.model, serialize_config.ft_perm)

    if serialize_config.ft_optimize and target_is_nnue:
        import ftperm

        if serialize_config.ft_optimize_data is None:
            raise ValueError(
                "Invalid dataset path for FT optimization. (--ft_optimize_data)"
            )
        if (
            serialize_config.ft_optimize_count is None
            or serialize_config.ft_optimize_count < 1
        ):
            raise ValueError(
                "Invalid number of positions to optimize FT with. (--ft_optimize_count)"
            )

        if not args.source.endswith(".nnue"):
            nnue.model.input.coalesce()
            nnue.model.layer_stacks.coalesce_layer_stacks_inplace()

        ftperm.ft_optimize(
            nnue.model,
            serialize_config.ft_optimize_data,
            serialize_config.ft_optimize_count,
            use_cupy=serialize_config.use_cupy,
            device=str(runtime_device)
            if runtime_device is not None
            else serialize_config.device,
            loader_num_workers=serialize_config.loader_num_workers,
            loader_config=serialize_config.dataloader_config,
        )

    if args.target.endswith(".ckpt"):
        raise ValueError("Cannot convert into .ckpt")
    elif args.target.endswith(".pt"):
        torch.save(nnue, args.target)
    elif target_is_nnue:
        if os.path.isdir(args.target):
            out_dir = os.path.abspath(args.target)
        else:
            out_dir = os.path.abspath(os.path.dirname(args.target) or os.getcwd())
        os.makedirs(out_dir, exist_ok=True)

        if (
            runtime_device is not None
            and getattr(nnue.model, "router", None) is not None
        ):
            nnue.model.router.to(runtime_device)
        histogram_mode = serialize_config.histogram_mode
        if histogram_mode == "auto":
            # Report the initial export once in the nettest conversion pipeline.
            optimizing_export = (
                args.source.endswith(".nnue") and serialize_config.ft_optimize
            )
            histogram_mode = (
                "aggregate"
                if nnue.model.ls_keys == LOADER_KEY and not optimizing_export
                else "none"
            )
        writer = M.NNUEWriter(
            nnue.model,
            model_description,
            verbose=serialize_config.histogram,
            histogram_mode=histogram_mode,
        )
        buf = writer.buf

        # verify the counting exporter agrees with the actual serialized size
        counting = CountingExporter()
        M.NNUEWriter(nnue.model, model_description, verbose=False, exporter=counting)
        assert len(buf) == counting.size, (
            f"Serialized size ({len(buf):,}) does not match the estimate "
            f"({counting.size:,}); the writer and CountingExporter have diverged."
        )
        print(
            f"Serialized .nnue size: {len(buf):,} bytes (estimated {counting.size:,})"
        )

        if serialize_config.out_sha:
            sha = hashlib.sha256(buf).hexdigest()
            final_path = os.path.join(out_dir, f"nn-{sha[:12]}.nnue")
            with open(final_path, "wb") as f:
                f.write(buf)
            print(f"Wrote {final_path}")
        else:
            with open(args.target, "wb") as f:
                f.write(buf)
            print(f"Wrote {args.target}")
    else:
        raise ValueError("Invalid network output format.")


if __name__ == "__main__":
    main()
