"""Feature-transformer factorizer layout (--ft-hier-factors) of saved models.

A model trained with hierarchical FT factorizers has extra virtual tables
(virtual_from/to/rel_weight, virtual_fileinv_weight, virtual_king/block_weight)
that a flat model does not have, so the layout is part of the model like the
layer-stack table:

- `use_checkpoint_ft_layout` makes serialize.py build the model with the
  layout of the checkpoint it loads (as `use_checkpoint_stack_table` does for
  the layer-stack table).
- `convert_ft_layout` rebuilds a model in the other layout with the same
  exported weights. train.py uses it when --resume-from-model loads a .pt
  whose layout differs from --ft-hier-factors.
"""

import copy
from typing import Any

import torch

# Parameters that exist only with --ft-hier-factors.
HIER_ONLY_VIRTUAL = (
    "virtual_from_weight",
    "virtual_to_weight",
    "virtual_rel_weight",
    "virtual_fileinv_weight",
    "virtual_king_weight",
    "virtual_block_weight",
)


def state_dict_ft_hier_factors(state_dict) -> bool:
    """True if the state dict holds hierarchical FT factor tables."""
    return any(
        ".input.features." in k and k.rsplit(".", 1)[-1] in HIER_ONLY_VIRTUAL
        for k in state_dict
    )


def model_ft_hier_factors(model) -> bool:
    """The FT factorizer layout of an NNUEModel."""
    return any(getattr(f, "hier_factors", False) for f in model.input.features)


def use_checkpoint_ft_layout(nnue_config, checkpoint: dict) -> None:
    """Before building a model to load a checkpoint into: take the checkpoint's FT factorizer layout."""
    mc = nnue_config.model_config
    hier = state_dict_ft_hier_factors(checkpoint["state_dict"])
    if hier != mc.ft_hier_factors:
        print(
            f"Checkpoint has {'hierarchical' if hier else 'flat'} FT factorizers; "
            f"building the model with ft_hier_factors={hier} (requested {mc.ft_hier_factors})."
        )
        mc.ft_hier_factors = hier


def decoalesce_inplace(nnue) -> dict[str, Any]:
    """Bit-exact de-coalescing of ALL feature virtual factorizers (K32H3 + FullThreats + PP3Wide when
    ft_hier_factors=True, or K32H3 global virtual when False) + LayerStacks factorized_linear + group_factors.

    Moves the shared part of the weights into the virtual / factorized tensors;
    the exported weights stay unchanged. This is the initialisation used for the
    fine-tune that produced nn-010925df405f.nnue."""
    stats: dict[str, Any] = {}
    with torch.no_grad():
        for f in nnue.model.input.features:
            fname = type(f).__name__
            orig_export = f.get_export_weights().clone()
            factors = f.virtual_factors()
            if factors:
                # Zero all virtual tables first
                for v, _ in factors:
                    v.data.zero_()
                w_res = f.weight.data  # (N, L1)
                n_rows = w_res.shape[0]
                # Active row mask: for K32H3 exclude king planes (plane >= 640); others use rmap >= 0
                if fname == "K32H3":
                    row_ok = (
                        torch.arange(n_rows, device=w_res.device) % f.NUM_PLANES
                    ) < 640
                else:
                    row_ok = torch.ones(n_rows, dtype=torch.bool, device=w_res.device)
                tot_e = float((w_res[row_ok] ** 2).sum().item())

                for _it in range(3):
                    for v, rmap in factors:
                        rmap_d = rmap.to(w_res.device).long()
                        mask = row_ok & (rmap_d >= 0)
                        if not bool(mask.any()):
                            continue
                        idx = rmap_d[mask]
                        n_g = v.shape[0]
                        sums = torch.zeros(
                            (n_g, w_res.shape[1]),
                            dtype=torch.float64,
                            device=w_res.device,
                        )
                        cnts = torch.zeros(
                            n_g, dtype=torch.float64, device=w_res.device
                        )
                        sums.index_add_(0, idx, w_res[mask].to(torch.float64))
                        cnts.index_add_(
                            0, idx, torch.ones_like(idx, dtype=torch.float64)
                        )
                        means = (sums / cnts.clamp(min=1.0).unsqueeze(1)).to(
                            w_res.dtype
                        )
                        valid_g = (cnts > 0).unsqueeze(1)
                        means = means * valid_g.to(w_res.dtype)
                        v.data.add_(means)
                        w_res[mask] = w_res[mask] - means[idx]

                res_e = float((w_res[row_ok] ** 2).sum().item())
                new_export = f.get_export_weights()
                max_err = float((new_export - orig_export).abs().max().item())
                assert max_err < 1e-5, f"{fname} hier decoalesce error {max_err}"
                stats[f"{fname}_shared_energy_frac"] = round(
                    1.0 - res_e / (tot_e + 1e-12), 4
                )
                stats[f"{fname}_max_err"] = max_err
            elif fname == "K32H3":
                W = f.weight.data.view(f.NUM_BUCKETS, f.NUM_PLANES, -1)
                tot_e = float((W[:, :640, :] ** 2).sum().item())
                virt_mean = W[:, :640, :].mean(dim=0)
                f.virtual_weight.data.zero_()
                f.virtual_weight.data[:640, :].copy_(virt_mean)
                W[:, :640, :].sub_(virt_mean.unsqueeze(0))
                res_e = float((W[:, :640, :] ** 2).sum().item())
                new_export = f.get_export_weights()
                max_err = float((new_export - orig_export).abs().max().item())
                assert max_err < 1e-6, f"K32H3 decoalesce error {max_err}"
                stats["K32H3_shared_energy_frac"] = round(
                    1.0 - res_e / (tot_e + 1e-12), 4
                )
                stats["K32H3_max_err"] = max_err

        # LayerStacks de-coalescing
        members = list(nnue.model.layer_stacks.members)
        members = [
            (f"member {i} " if len(members) > 1 else "", stacks)
            for i, stacks in enumerate(members)
        ]
        for lname, ls, layer in [
            (f"{prefix}{name}", stacks, getattr(stacks, name))
            for prefix, stacks in members
            for name in ("l1", "l2", "output")
        ]:
            orig_w = torch.stack(
                [layer.at_index(j).weight.data for j in range(ls.count)], dim=0
            )
            orig_b = torch.stack(
                [layer.at_index(j).bias.data for j in range(ls.count)], dim=0
            )
            tot_lw = float((orig_w**2).sum().item())

            w_res = layer.linear.weight.data.view(
                ls.count, layer.out_features, layer.in_features
            )
            b_res = layer.linear.bias.data.view(ls.count, layer.out_features)

            if hasattr(layer, "factorized_linear"):
                mw = w_res.mean(dim=0)
                mb = b_res.mean(dim=0)
                layer.factorized_linear.weight.data.copy_(mw)
                layer.factorized_linear.bias.data.copy_(mb)
                w_res.sub_(mw.unsqueeze(0))
                b_res.sub_(mb.unsqueeze(0))

            for fw, fb in zip(layer.group_factor_w, layer.group_factor_b):
                fw.data.zero_()
                fb.data.zero_()
            for _it in range(3):
                for fw, fb, gmap in zip(
                    layer.group_factor_w, layer.group_factor_b, layer.group_maps
                ):
                    fw_v = fw.data.view(-1, layer.out_features, layer.in_features)
                    fb_v = fb.data.view(-1, layer.out_features)
                    for g in range(fw_v.shape[0]):
                        mask = gmap == g
                        if not bool(mask.any()):
                            continue
                        dw = w_res[mask].mean(dim=0)
                        db = b_res[mask].mean(dim=0)
                        fw_v[g].add_(dw)
                        fb_v[g].add_(db)
                        w_res[mask] -= dw.unsqueeze(0)
                        b_res[mask] -= db.unsqueeze(0)

            res_lw = float((w_res**2).sum().item())
            new_w = torch.stack(
                [layer.at_index(j).weight.data for j in range(ls.count)], dim=0
            )
            new_b = torch.stack(
                [layer.at_index(j).bias.data for j in range(ls.count)], dim=0
            )
            max_w_err = float((new_w - orig_w).abs().max().item())
            max_b_err = float((new_b - orig_b).abs().max().item())
            assert max_w_err < 1e-5 and max_b_err < 1e-5, (
                f"{lname} err w={max_w_err} b={max_b_err}"
            )
            stats[f"{lname}_shared_energy_frac"] = round(
                1.0 - res_lw / (tot_lw + 1e-12), 4
            )
            stats[f"{lname}_max_w_err"] = max_w_err

    return stats


@torch.no_grad()
def _exported(model) -> list[torch.Tensor]:
    """The weights that the .nnue export sees: merged FT weights and FT bias, per-stack dense layers."""
    out = [f.get_export_weights().clone() for f in model.input.features]
    out += [
        t.detach().clone() for n, t in model.input.named_parameters() if "bias" in n
    ]
    for stack in model.layer_stacks.get_coalesced_layer_stacks():
        for lin in stack:
            out += [lin.weight.detach().clone(), lin.bias.detach().clone()]
    return out


@torch.no_grad()
def convert_ft_layout(nnue, nnue_config) -> dict[str, Any]:
    """Replace nnue.model by a model with nnue_config's FT factorizer layout and the same exported weights.

    The old model is coalesced (all virtual / factorized tensors folded into the
    real weights), its weights are loaded into a freshly built model with the
    requested layout and the shared components are moved back into the virtual
    tensors with `decoalesce_inplace`. The layer-stack table is the old model's.
    Returns the de-coalescing stats plus the largest change of any exported weight.
    """
    from ..model import NNUEModel
    from ..modules.stack_table import table_to_str

    old = copy.deepcopy(nnue.model).cpu()
    ref = _exported(old)
    old.input.coalesce()
    old.layer_stacks.coalesce_layer_stacks_inplace()
    old_sd = old.state_dict()

    mc = copy.deepcopy(nnue_config.model_config)
    members = list(old.layer_stacks.members)
    mc.ls_ensemble = len(members)
    mc.ls_remap_table = table_to_str(members[0].stack_fallback.tolist())
    new = NNUEModel(nnue_config.features, mc)
    new_sd = new.state_dict()

    dropped = [k for k in old_sd if k not in new_sd]
    added = [k for k in new_sd if k not in old_sd]
    for k in dropped + added:
        assert k.rsplit(".", 1)[-1] in HIER_ONLY_VIRTUAL, (
            f"layout change cannot map {k}"
        )
    for k in dropped:
        assert not old_sd[k].any(), f"{k} is not zero after coalescing"
    new.load_state_dict({k: v for k, v in old_sd.items() if k in new_sd}, strict=False)
    for k in added:
        assert not new.state_dict()[k].any(), f"{k} is not initialised to zero"

    nnue.model = new
    stats = decoalesce_inplace(nnue)

    # Same exported function as the resumed model.
    max_err = max(float((a - b).abs().max()) for a, b in zip(ref, _exported(new)))
    assert max_err < 1e-5, f"layout conversion changed exported weights by {max_err}"
    stats["export_max_err"] = max_err
    stats["dropped"] = dropped
    stats["added"] = added
    return stats
