from dataclasses import replace
from typing import NamedTuple

import torch
from torch import nn

from .config import ModelConfig
from .modules import ComposedFeatureTransformer, LayerStacks, get_feature_cls
from .modules.layer_stacks import stack_count, stack_keys
from .modules.moe11 import (
    CONTEXTS,
    LOADER_KEY,
    JointRouter,
    RouteCandidates,
    center,
)
from .quantize import QuantizationManager


class CandidatePredictions(NamedTuple):
    primary: torch.Tensor
    challengers: torch.Tensor
    route: RouteCandidates
    comparison: torch.Tensor | None = None


class NNUEModel(nn.Module):
    def __init__(
        self,
        feature_name: str,
        config: ModelConfig,
    ):
        super().__init__()

        feature_cls = get_feature_cls(feature_name)
        self.L1 = config.L1
        self.L2 = config.L2
        self.L3 = config.L3

        self.quantize_config = config.quantize_config
        self.quantization = QuantizationManager(config.quantize_config)

        # The data loader computes the layer-stack index from these keys
        self.ls_keys = LOADER_KEY if config.moe11 else config.ls_keys

        self.input = ComposedFeatureTransformer(feature_cls, self.L1, self.quantization)
        self.feature_name = self.input.FEATURE_NAME
        self.input_feature_name = self.input.INPUT_FEATURE_NAME
        self.feature_hash = self.input.HASH
        count = (
            config.moe_experts
            if config.moe11
            else stack_count(stack_keys(config.ls_keys))
        )
        dense_config = replace(config, ls_factors="") if config.moe11 else config
        self.layer_stacks = LayerStacks(count, dense_config, self.quantization)
        self.num_ls_buckets = self.layer_stacks.count

        self.weight_clipping = self.quantization.generate_weight_clipping_config(self)

        self.input.init_weights()
        self.router = (
            JointRouter(
                config.moe11_exploration,
                config.moe11_balance,
                config.moe11_probe_seed,
                self.feature_hash,
                dispatch_policy=config.moe11_dispatch,
                score_range=config.moe11_score_range,
                bias_span=config.moe11_bias_span,
                z_loss_weight=config.moe11_z_loss_weight,
                num_candidates=config.moe11_candidates,
                num_experts=count,
                bias_decay=config.moe11_bias_decay,
                bias_update_rate=config.moe11_bias_update_rate,
                balance_power=config.moe_balance_power,
                rank_interval=config.moe_rank_interval,
                rank_half_life=config.moe_rank_half_life,
                balance_strength=config.moe_balance_strength,
                balance_max_strength=config.moe_balance_max_strength,
                eval_only_bias=config.moe_eval_only_bias,
                balance_jitter=config.moe_balance_jitter,
                balance_jitter_distribution=config.moe_balance_jitter_distribution,
            )
            if config.moe11
            else None
        )
        self.probe_chunk = config.moe11_probe_chunk
        if self.router is not None:
            self.router.compare_bias_multiplier = config.moe_compare_bias_multiplier
            self.router.extra_bias_multipliers = config.validation_bias_multipliers()
        self.register_buffer("route_lut", None, persistent=False)

    def __setstate__(self, state):
        super().__setstate__(state)
        lut = getattr(self, "route_lut", None)
        if lut is not None and lut.numel() != CONTEXTS:
            raise ValueError("Unsupported MOE11 routing LUT size in pickled model")

    @torch.no_grad()
    def clip_weights(self, include_input):
        """
        Clips the weights of the model based on the min/max values allowed
        by the quantization scheme.
        """
        if include_input:
            self.input.clip_weights(self.quantization)

        for group in self.weight_clipping:
            for p in group["params"]:
                if "min_weight" in group or "max_weight" in group:
                    p_data_fp32 = p.data
                    min_weight = group["min_weight"]
                    max_weight = group["max_weight"]
                    if "virtual_params" in group:
                        virtual_params = group["virtual_params"]
                        xs = p_data_fp32.shape[0] // virtual_params.shape[0]
                        ys = p_data_fp32.shape[1] // virtual_params.shape[1]
                        expanded_virtual_layer = virtual_params.repeat(xs, ys)
                        if min_weight is not None:
                            min_weight = (
                                p_data_fp32.new_full(p_data_fp32.shape, min_weight)
                                - expanded_virtual_layer
                            )
                        if max_weight is not None:
                            max_weight = (
                                p_data_fp32.new_full(p_data_fp32.shape, max_weight)
                                - expanded_virtual_layer
                            )
                    if "stacked_layer" in group:
                        ge = group["stacked_layer"].group_expansion()
                        if ge is not None:
                            gw = ge[0].detach()
                            if not torch.is_tensor(min_weight):
                                min_weight = p_data_fp32.new_full(
                                    p_data_fp32.shape, min_weight
                                )
                            if not torch.is_tensor(max_weight):
                                max_weight = p_data_fp32.new_full(
                                    p_data_fp32.shape, max_weight
                                )
                            min_weight = min_weight - gw
                            max_weight = max_weight - gw
                    p_data_fp32.clamp_(min_weight, max_weight)

    @torch.no_grad()
    def zero_virtual_weights(self) -> None:
        self.input.zero_virtual_weights()
        self.layer_stacks.zero_virtual_weights()

    def forward_ft(
        self,
        us: torch.Tensor,
        them: torch.Tensor,
        white_indices: torch.Tensor,
        black_indices: torch.Tensor,
        fake_quantize_acts: bool,
        fake_quantize_weights: bool,
    ) -> torch.Tensor:
        return self.input(
            us,
            them,
            white_indices,
            black_indices,
            fake_quantize_acts,
            fake_quantize_weights,
        )

    def whole_stack(
        self,
        ft,
        expert_id,
        fake_quantize_acts,
        fake_quantize_weights,
        prepared=(None, None, None),
    ):
        return self.layer_stacks(
            ft, expert_id, fake_quantize_acts, fake_quantize_weights, prepared
        )

    @torch.no_grad()
    def probe_stacks(
        self, ft, expert_ids, fake_quantize_acts, fake_quantize_weights, weights
    ):
        probe_weights = tuple((w.detach(), b.detach()) for w, b in weights)
        position_rows = torch.arange(len(ft), device=ft.device).repeat_interleave(
            expert_ids.shape[1]
        )
        return torch.cat(
            [
                self.whole_stack(
                    ft.detach()[positions],
                    ids,
                    fake_quantize_acts,
                    fake_quantize_weights,
                    probe_weights,
                )
                for positions, ids in zip(
                    position_rows.split(self.probe_chunk),
                    expert_ids.flatten().split(self.probe_chunk),
                )
            ]
        ).reshape_as(expert_ids)

    def forward(
        self,
        us: torch.Tensor,
        them: torch.Tensor,
        white_indices: torch.Tensor,
        black_indices: torch.Tensor,
        layer_stack_indices: torch.Tensor,
        fake_quantize_acts: bool = True,
        fake_quantize_weights: bool = True,
        *,
        probe: bool = False,
        update_routes: bool = False,
    ):
        ft = self.forward_ft(
            us,
            them,
            white_indices,
            black_indices,
            fake_quantize_acts,
            fake_quantize_weights,
        )
        if self.ls_keys != LOADER_KEY:
            expert_id = self.layer_stacks.stack_remap[layer_stack_indices]
        elif self.route_lut is not None:
            if probe:
                raise ValueError("An exported MOE11 LUT supports hard inference only")
            expert_id = self.route_lut[layer_stack_indices].long()
        elif probe:
            route = self.router.candidates(layer_stack_indices, update_routes)
            weights = self.layer_stacks.prepare(fake_quantize_weights)
            primary = self.whole_stack(
                ft, route.primary, fake_quantize_acts, fake_quantize_weights, weights
            )
            challengers = self.probe_stacks(
                ft,
                route.challengers,
                fake_quantize_acts,
                fake_quantize_weights,
                weights,
            )
            comparison = None
            if route.comparison_id is not None:
                comparison = torch.cat(
                    [
                        self.whole_stack(
                            ft,
                            ids.contiguous(),
                            fake_quantize_acts,
                            fake_quantize_weights,
                            weights,
                        )
                        for ids in route.comparison_id.unbind(1)
                    ],
                    dim=1,
                )
            return CandidatePredictions(primary, challengers, route, comparison)
        else:
            expert_id = self.router.inference_ids(layer_stack_indices)

        return self.whole_stack(
            ft, expert_id, fake_quantize_acts, fake_quantize_weights
        )

    @torch.no_grad()
    def compare_dispatch(self, batch, fake_quantize_acts, fake_quantize_weights):
        """Compare a read-only batch solve with the frozen export bias."""
        us, them, white, black, _, _, context_id = batch
        logits = self.router(context_id)
        live = (logits + self.router.batch_bias(logits)).argmax(dim=1)
        frozen = (logits + center(self.router.bias)).argmax(dim=1)
        ft = self.forward_ft(
            us, them, white, black, fake_quantize_acts, fake_quantize_weights
        )
        weights = self.layer_stacks.prepare(fake_quantize_weights)
        live_y = self.whole_stack(
            ft, live, fake_quantize_acts, fake_quantize_weights, weights
        )
        frozen_y = self.whole_stack(
            ft, frozen, fake_quantize_acts, fake_quantize_weights, weights
        )
        return live, frozen, live_y, frozen_y
