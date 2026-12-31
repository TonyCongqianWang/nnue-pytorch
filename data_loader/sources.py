"""Tagged training inputs. Weights refer to *accepted* rows in a batch."""

import ctypes as ct
import json
import math
from dataclasses import replace
from itertools import pairwise

from .config import CDataloaderSkipConfig


class CSource(ct.Structure):
    _fields_ = [
        ("file_count", ct.c_int),
        ("workers", ct.c_int),
        ("window", ct.c_int),
        ("weight", ct.c_double),
        ("random_reject", ct.c_double),
        ("has_outcome", ct.c_bool),
        ("piece_count_filter", ct.c_bool),
        ("skip", CDataloaderSkipConfig),
    ]


def split_input(filename):
    tag, sep, path = filename.partition("::")
    if not sep:
        return "default", filename
    if not tag or not path:
        raise ValueError(f"Invalid tagged binpack {filename!r}")
    return tag, path


def parse_nodes(spec):
    if isinstance(spec, (float, int)):
        nodes = [(0.0, float(spec))]
    elif isinstance(spec, str):
        nodes = [tuple(map(float, pair.split(":"))) for pair in spec.split(",")]
    else:
        raise TypeError(f"Expected a weight or weight nodes, got {spec!r}")
    previous = -1.0
    for x, weight in nodes:
        if not (0 <= x <= 1 and x > previous and math.isfinite(weight) and weight >= 0):
            raise ValueError(f"Invalid source weight nodes: {spec}")
        previous = x
    return nodes


def interpolate(nodes, progress):
    if progress <= nodes[0][0]:
        return nodes[0][1]
    for (a, start), (b, end) in pairwise(nodes):
        if progress < b:
            return start + (end - start) * ((progress - a) / (b - a))
    return nodes[-1][1]


def allocate(total, shares, minimum):
    """Largest remainders with a floor for each stream."""
    budget = max(0, total - len(shares) * minimum)
    sizes = [budget * share / sum(shares) for share in shares]
    result = [minimum + int(size) for size in sizes]
    order = sorted(range(len(sizes)), key=lambda i: sizes[i] % 1, reverse=True)
    for i in order[: budget - sum(map(int, sizes))]:
        result[i] += 1
    return result


class SourceMix:
    def __init__(self, filenames, spec, steps, config):
        if steps < 1:
            raise ValueError("source-steps must be positive")
        groups = {}
        for filename in filenames:
            tag, path = split_input(filename)
            if not path.endswith(".binpack"):
                raise ValueError("Tagged streams require .binpack files")
            groups.setdefault(tag, []).append(path)
        sources = json.loads(spec) if isinstance(spec, str) else spec
        if not groups or set(groups) != set(sources):
            raise ValueError(
                f"Source tags must match binpack tags: {set(groups) ^ set(sources)}"
            )
        self.names = list(groups)
        self.paths = [p for paths in groups.values() for p in paths]
        self.steps = steps
        self.nodes = []
        self.settings = []
        self.decoder_shares = []
        for tag, files in groups.items():
            src = dict(sources[tag])
            nodes = parse_nodes(src.pop("weights", None))
            self.nodes.append(nodes)
            has_outcome = src.pop("has_outcome", True)
            pc = src.pop("piece_count_filter", True)
            if not isinstance(has_outcome, bool) or not isinstance(pc, bool):
                raise TypeError(f"Expected boolean filter flags for source {tag}")
            tree = not has_outcome
            base = config
            if tree:
                base = replace(
                    config,
                    filtered=False,
                    wld_filtered=False,
                    random_fen_skipping=0,
                    early_fen_skipping=-1,
                    soft_early_fen_skipping=0,
                    decided_score=0,
                    simple_eval_skipping=-1,
                )
            overrides = src.pop("filter", {})
            if "tree_sample_accept" in overrides:
                raise ValueError("Use random_reject for tagged tree data")
            skip = replace(base, **overrides)
            if tree and skip.wld_filtered:
                raise ValueError("WLD filtering requires an outcome")
            k = max(0, skip.random_fen_skipping)
            default_reject = (
                0.25 if tree and "random_fen_skipping" not in overrides else k / (k + 1)
            )
            reject = src.pop("random_reject", default_reject)
            peak = max(w for _, w in nodes)
            share = src.pop("decoder_weight", peak)
            if src or not 0 <= reject < 1 or not math.isfinite(share) or share < 0:
                raise ValueError(f"Invalid settings for source {tag}: {sources[tag]}")
            self.decoder_shares.append(share)
            self.settings.append(
                (len(files), reject, has_outcome, pc, CDataloaderSkipConfig(skip))
            )
        # Between adjacent knots the sum is linear. Check all endpoints up front.
        for x in {x for nodes in self.nodes for x, _ in nodes}:
            self._normalized(x)
        if sum(self.decoder_shares) <= 0:
            raise ValueError("At least one decoder weight must be positive")

    def _normalized(self, progress):
        weights = [interpolate(nodes, progress) for nodes in self.nodes]
        total = sum(weights)
        if not 0 < total < math.inf:
            raise ValueError(f"Invalid total source weight at {progress}")
        return tuple(w / total for w in weights)

    def weights(self, step):
        return self._normalized(step / max(self.steps - 1, 1))

    def native(self, concurrency, batch, io, weights):
        # Keep in sync with FeaturedBatchStream::worker_thread_ratio.
        ratio = 0.5 - 0.25 * min(max(math.log2(batch) - 16, 0), 1)
        decoders = concurrency - max(1, int(concurrency * ratio))
        workers = allocate(decoders, self.decoder_shares, 1)
        peak = [max(w for _, w in nodes) for nodes in self.nodes]
        windows = allocate(io.shuffle_buffer_entries or (1 << 20), peak, 1024)
        return (CSource * len(self.names))(
            *(
                CSource(n, workers[i], windows[i], weights[i], reject, result, pc, skip)
                for i, (n, reject, result, pc, skip) in enumerate(self.settings)
            )
        )
