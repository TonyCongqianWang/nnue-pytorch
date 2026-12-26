"""Prepare the hierarchical BT6 model for C4 before creating the optimizer."""

import torch


@torch.no_grad()
def prepare_c4(model):
    """Fold threat and pawn-pair factors. Keep K14M9's two native tables."""
    ft = model.input
    for i, feature in enumerate(ft.features):
        if feature.virtual_factors():
            flat = type(feature)(ft.num_outputs, hier_factors=False)
            flat.load_export_weights(feature.get_export_weights())
            ft.features[i] = flat
    ft.hier_factors = False

    # As in JackYBT/nnue-pytorch afe33bd, initialize shared dense parameters
    # from stack means, then fit each group to the residual in three passes.
    stacks = model.layer_stacks
    stacks.coalesce_layer_stacks_inplace()
    for layer in (stacks.l1, stacks.l2, stacks.output):
        w = layer.linear.weight.view(
            stacks.count, layer.out_features, layer.in_features
        )
        b = layer.linear.bias.view(stacks.count, layer.out_features)
        if hasattr(layer, "factorized_linear"):
            shared = layer.factorized_linear
            shared.weight.copy_(w.mean(0))
            shared.bias.copy_(b.mean(0))
            w.sub_(shared.weight)
            b.sub_(shared.bias)
        for _ in range(3):
            for fw, fb, groups in zip(
                layer.group_factor_w,
                layer.group_factor_b,
                layer.group_maps,
                strict=True,
            ):
                gw = fw.view(-1, layer.out_features, layer.in_features)
                gb = fb.view(-1, layer.out_features)
                for group in range(len(gw)):
                    mask = groups == group
                    if not mask.any():
                        continue
                    dw, db = w[mask].mean(0), b[mask].mean(0)
                    gw[group].add_(dw)
                    gb[group].add_(db)
                    w[mask] -= dw
                    b[mask] -= db
