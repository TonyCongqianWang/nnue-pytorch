import torch
import torch.distributed as dist
from torch import Tensor, nn
from torchmetrics import MeanMetric, MetricCollection

from .config import NNUEConfig
from .lambda_utils import LambdaController
from .model import CandidatePredictions, NNUEModel
from .modules.moe11 import EXPERTS, replace_last_with_uniform_probe, router_z_loss
from .modules.moe11_gap import (
    gap_loss_histogram,
    margin_probability_histogram,
    temperature_gradient_agreement,
)


def _get_parameters(
    layers: list[nn.Module],
    get_biases: bool = False,
    get_virtual: bool | None = False,
):
    def match(name: str) -> bool:
        is_bias = "bias" in name
        if is_bias != get_biases:
            return False
        if not get_biases and get_virtual is not None:
            is_virtual = "virtual" in name
            if is_virtual != get_virtual:
                return False
        return True

    return [
        p
        for layer in layers
        for name, p in layer.named_parameters()
        if p.requires_grad and match(name)
    ]


def remap_tablebase_score(
    score: Tensor, base: float, scale: float, decay: float
) -> Tensor:
    mate_score = 32000
    max_mate_ply = 245
    tb_mate_threshold = mate_score - max_mate_ply

    abs_score = score.abs()
    is_mate = abs_score >= tb_mate_threshold

    plies = (mate_score - abs_score).clamp(min=0)
    remapped_abs = base + (decay**plies) * scale
    remapped_score = torch.where(score < 0, -remapped_abs, remapped_abs)

    return torch.where(is_mate, remapped_score, score)


def sf_loss_targets(score, outcome, loss_params, actual_lambda):
    score = remap_tablebase_score(
        score,
        base=loss_params.tb_remap_base,
        scale=loss_params.tb_remap_scale,
        decay=loss_params.tb_remap_decay,
    )

    s = (score - loss_params.out_offset) / loss_params.out_scaling
    sm = (-score - loss_params.out_offset) / loss_params.out_scaling
    pf = 0.5 * (1.0 + s.sigmoid() - sm.sigmoid())

    # blend that eval based score with the actual game outcome
    # (search-tree samples, outcome > 1, have none and use the score alone)
    t = torch.where(outcome > 1.0, pf, outcome)

    pt = pf * actual_lambda + t * (1.0 - actual_lambda)

    weights = 1 + (2.0**loss_params.w1 - 1) * torch.pow(
        (pf - 0.5) ** 2 * pf * (1 - pf), loss_params.w2
    )
    return pt, weights


def unreduced_sf_loss(scorenet, pt, loss_params):
    # convert the network and search scores to an estimate match result
    # based on the win_rate_model, with scalings and offsets optimized
    q = (scorenet - loss_params.in_offset) / loss_params.in_scaling
    qm = (-scorenet - loss_params.in_offset) / loss_params.in_scaling
    qf = 0.5 * (1.0 + q.sigmoid() - qm.sigmoid())

    # use a MSE-like loss function
    loss = torch.pow(torch.abs(pt - qf), loss_params.pow_exp)
    if loss_params.qp_asymmetry != 0.0:
        loss = loss * ((qf > pt) * loss_params.qp_asymmetry + 1)

    return loss


def weighted_mean(values, weights):
    return (values * weights).sum() / weights.sum()


def calculate_sf_loss(scorenet, score, outcome, loss_params, actual_lambda):
    target, weights = sf_loss_targets(score, outcome, loss_params, actual_lambda)
    return weighted_mean(unreduced_sf_loss(scorenet, target, loss_params), weights)


def soft_route_loss(
    candidate_scores,
    primary_loss,
    challenger_loss,
    weights,
    temperature,
    *,
    kl_tau=None,
    kl_smoothing=0.05,
):
    primary_cost = primary_loss.detach()
    challenger_cost = challenger_loss.detach()
    advantage = challenger_cost - primary_cost
    # Shift before dividing to keep the winning score finite even at small T.
    shifted = candidate_scores - candidate_scores.amax(dim=1, keepdim=True).detach()
    if kl_tau is not None:
        costs = torch.cat((primary_cost, challenger_cost), dim=1)
        target = ((costs.amin(dim=1, keepdim=True) - costs) / kl_tau).softmax(dim=1)
        target = (1 - kl_smoothing) * target + kl_smoothing / costs.shape[1]
        log_probabilities = (shifted / temperature).log_softmax(dim=1)
        divergence = torch.nn.functional.kl_div(
            log_probabilities, target, reduction="none"
        ).sum(dim=1, keepdim=True)
        return weighted_mean(divergence, weights), log_probabilities.exp()
    probabilities = (shifted / temperature).softmax(dim=1)
    expected_cost = primary_cost + (probabilities[:, 1:] * advantage).sum(
        1, keepdim=True
    )
    return weighted_mean(expected_cost, weights), probabilities


def challenger_margin_loss(
    candidate_scores,
    probabilities,
    primary_cost,
    challenger_cost,
    weights,
    margin,
    gain_scale,
    max_amplification=1.0,
    probability_scale=0.014,
    *,
    record_probability_histogram=False,
):
    winner_cost, winner_id = challenger_cost.detach().min(dim=1, keepdim=True)
    gain = (primary_cost.detach() - winner_cost).clamp_min(0)
    lead = candidate_scores[:, 1:].gather(1, winner_id) - candidate_scores[:, :1]
    shortfall = (margin - lead).clamp_min(0)
    # A Huber hinge has constant slope on large errors and zero slope at the margin.
    quadratic = shortfall.clamp_max(margin)
    hinge = shortfall - quadratic + quadratic.square() / (2 * margin)
    winner_probability = probabilities.detach()[:, 1:].gather(1, winner_id)
    amplification = 1 + (max_amplification - 1) / (
        1 + (winner_probability / probability_scale).square()
    )
    gain_multiplier = (gain / gain_scale).clamp_max(1) * amplification
    loss = weighted_mean(gain_multiplier * hinge, weights)
    clear_win = gain >= gain_scale
    clear_miss = weighted_mean((clear_win & (lead.detach() <= 0)).float(), weights)
    low_probability_win = weighted_mean(
        (clear_win & (winner_probability <= 0.05)).float(), weights
    )
    histogram = None
    if record_probability_histogram:
        # Absolute gradient on either member of the pair, before batch normalization.
        histogram = margin_probability_histogram(
            winner_probability,
            gain,
            gain_multiplier * (quadratic.detach() / margin),
            weights,
        )
    return loss, clear_miss, low_probability_win, histogram


def calculate_moe11_losses(
    primary,
    challenger,
    candidate_scores,
    score,
    outcome,
    loss_params,
    actual_lambda,
    temperature,
    validation_primary=None,
    promoted_primary=None,
    record_gap_loss=False,
    uniform_challenger=False,
    record_router_gradients=False,
    *,
    num_experts=EXPERTS,
    kl_tau=None,
    kl_smoothing=0.05,
    margin_weight=0.0,
    margin=0.35,
    margin_gain_scale=0.002,
    margin_max_amplification=1.0,
    margin_probability_scale=0.014,
):
    target, weights = sf_loss_targets(
        score.float(), outcome.float(), loss_params, actual_lambda
    )
    primary_cost = unreduced_sf_loss(primary.float(), target, loss_params)
    challenger_cost = unreduced_sf_loss(challenger.float(), target, loss_params)
    main = weighted_mean(primary_cost, weights)
    route, probabilities = soft_route_loss(
        candidate_scores,
        primary_cost,
        challenger_cost,
        weights,
        temperature,
        kl_tau=kl_tau,
        kl_smoothing=kl_smoothing,
    )
    with torch.no_grad():
        advantage = primary_cost.detach() - challenger_cost[:, :1]
        score_margin = candidate_scores[:, 0] - candidate_scores[:, 1]
        # Keep the two-candidate diagnostics comparable with Soft2 runs.
        top_two = probabilities[:, :2]
        pair_probabilities = top_two / top_two.sum(dim=1, keepdim=True)
        pair_signal = pair_probabilities[:, :1] * pair_probabilities[:, 1:]
        metrics = {
            "main_loss": main.detach(),
            "route_loss": route.detach(),
            "tree_sample_fraction": (outcome > 1).float().mean(),
            "challenger_win_rate": (advantage > 0).float().mean(),
            "positive_regret": weighted_mean(advantage.clamp_min(0), weights),
            "challenger_advantage": weighted_mean(advantage, weights),
            "probability_weighted_advantage": weighted_mean(
                pair_probabilities[:, 1:] * advantage, weights
            ),
            "pair_signal": pair_signal.mean(),
            "pair_saturation": (pair_signal < 1e-3).float().mean(),
            "score_margin": score_margin.mean(),
            "nonfinite_fraction": (
                (
                    ~torch.isfinite(challenger_cost)
                    | ~torch.isfinite(probabilities[:, 1:])
                ).any(dim=1, keepdim=True)
                | ~torch.isfinite(primary_cost)
            )
            .float()
            .mean(),
        }
        if kl_tau is not None:
            best_loss, best_index = challenger_cost.min(dim=1, keepdim=True)
            best_probability = probabilities[:, 1:].gather(1, best_index)
            metrics["kl_overlooked_win_rate"] = weighted_mean(
                ((best_loss < primary_cost) & (best_probability < 0.05)).float(),
                weights,
            )
            metrics["kl_large_gap_share"] = (
                (candidate_scores[:, :1] - candidate_scores[:, 1:] >= 1.5)
                .float()
                .mean()
            )
        if candidate_scores.shape[1] == 4:
            best_challenger = challenger_cost.amin(dim=1, keepdim=True)
            best_advantage = primary_cost - best_challenger
            top_two_cost = torch.minimum(primary_cost, challenger_cost[:, :1])
            extra_wins = challenger_cost[:, 1:] < primary_cost
            metrics.update(
                best_challenger_win_rate=(best_advantage > 0).float().mean(),
                best_challenger_positive_regret=weighted_mean(
                    best_advantage.clamp_min(0), weights
                ),
                best_of_four_gain=weighted_mean(
                    (top_two_cost - best_challenger).clamp_min(0), weights
                ),
                rank_3_score_gap=(
                    candidate_scores[:, 0] - candidate_scores[:, 2]
                ).mean(),
                rank_4_score_gap=(
                    candidate_scores[:, 0] - candidate_scores[:, 3]
                ).mean(),
                extra_probe_mass=probabilities[:, 2:].sum(dim=1).mean(),
                extra_probe_win_rate=extra_wins.any(dim=1).float().mean(),
                extra_probe_win_mass=(probabilities[:, 2:] * extra_wins)
                .sum(dim=1)
                .mean(),
            )
        if validation_primary is not None:
            positive_regret = weights * advantage.clamp_min(0)
            # Sum weighted regret and its denominator by frozen primary.
            values = torch.cat((positive_regret, weights), dim=1).T
            metrics["expert_regret"] = values.new_zeros((2, num_experts)).scatter_add_(
                1, validation_primary.expand(2, -1), values
            )
        if promoted_primary is not None:
            metrics["promoted_primary_soft_mass"] = (
                probabilities[:, 0] * promoted_primary
            ).mean()
        if record_gap_loss:
            metrics["gap_loss"] = gap_loss_histogram(
                candidate_scores, primary_cost - challenger_cost, weights
            )
        if record_router_gradients:
            metrics["gradient_costs"] = torch.cat(
                (primary_cost, challenger_cost, weights), dim=1
            )
        if uniform_challenger:
            gain = primary_cost - challenger_cost[:, -1:]
            metrics["uniform_challenger_score_gap"] = metrics.pop("rank_4_score_gap")
            metrics["uniform_challenger_win_rate"] = (gain > 0).float().mean()
            metrics["uniform_challenger_positive_regret"] = weighted_mean(
                gain.clamp_min(0), weights
            )
    if margin_weight:
        correction, clear_miss, low_probability_win, histogram = challenger_margin_loss(
            candidate_scores,
            probabilities,
            primary_cost,
            challenger_cost,
            weights,
            margin,
            margin_gain_scale,
            margin_max_amplification,
            margin_probability_scale,
            record_probability_histogram=validation_primary is not None,
        )
        metrics["weighted_margin_loss"] = margin_weight * correction
        metrics["margin_clear_miss_rate"] = clear_miss
        metrics["margin_low_probability_win_rate"] = low_probability_win
        if histogram is not None:
            metrics["margin_probability_histogram"] = histogram
    return main, route, metrics


class NNUE(nn.Module):
    def __init__(
        self,
        config: NNUEConfig,
        max_epoch=None,
        num_batches_per_epoch=None,
        param_index=0,
    ):
        super().__init__()

        self.model: NNUEModel = NNUEModel(
            config.features,
            config.model_config,
        )
        self.config = config
        self.max_epoch = max_epoch
        self.num_batches_per_epoch = num_batches_per_epoch
        self.param_index = param_index

        self.max_steps = 0
        if max_epoch is not None and num_batches_per_epoch is not None:
            self.max_steps = max_epoch * num_batches_per_epoch
        self.step_counter = 0

        # lazy init so `resume_from_model` with config changes works correctly
        self.optimizer_wrapper = None

        # Initialize the lambda controller
        self.lambda_scheduler = LambdaController()

        # The loss runs as ~20 eager pointwise kernels per step outside the
        # compiled model; replaced by a compiled version on request.
        self._sf_loss_fn = calculate_sf_loss
        self._moe11_loss_fn = calculate_moe11_losses
        self._routing_sample = None
        self._routing_sample_contexts = None
        self._previous_frozen_ids = None
        self._check_routing_sample = True

        self.loss_metrics = MetricCollection(
            {
                # Avoid a CUDA-to-CPU NaN check on every metric update.
                # TerminateOnNaN checks at logging boundaries; non-finite
                # losses still propagate into the epoch metric.
                "train_loss_epoch": MeanMetric(nan_strategy="disable"),
                "val_loss_epoch": MeanMetric(nan_strategy="disable"),
            }
        )

    def enable_compiled_loss(self) -> None:
        """Fuse the loss pointwise chain into compiled kernels."""
        if self.config.model_config.moe11:
            self._moe11_loss_fn = torch.compile(calculate_moe11_losses)
        else:
            self._sf_loss_fn = torch.compile(calculate_sf_loss)

    # --- setup optimizers and training hooks ---
    def configure_optimizers(self):
        optimizer_config = self.config.optimizer_config
        self.optimizer_wrapper = optimizer_config.get_optimizer_wrapper()

        LRs = [optimizer_config.lr] * 10
        ft_lr = optimizer_config.lr * optimizer_config.ft_lr_mult
        factorizer = self.model.layer_stacks.l1.factorized_linear

        ft_wd = optimizer_config.ft_weight_decay
        virtual_ft_wd = optimizer_config.virtual_ft_weight_decay
        dense_wd = optimizer_config.dense_weight_decay
        factorized_wd = optimizer_config.factorized_weight_decay

        train_params = [
            # Feature Transformer
            {
                "params": _get_parameters(
                    [self.model.input], get_biases=False, get_virtual=False
                ),
                "lr": ft_lr,
                "weight_decay": ft_wd,
            },
            {
                "params": _get_parameters(
                    [self.model.input], get_biases=False, get_virtual=True
                ),
                "lr": ft_lr,
                "weight_decay": virtual_ft_wd,
            },
            {
                "params": _get_parameters([self.model.input], get_biases=True),
                "lr": ft_lr,
                "weight_decay": 0.0,
            },
            # Dense Layer Stacks
            {
                "params": [factorizer.weight] if factorizer is not None else [],
                "lr": LRs[2],
                "weight_decay": factorized_wd,
            },
            {
                "params": [factorizer.bias] if factorizer is not None else [],
                "lr": LRs[3],
                "weight_decay": 0.0,
            },
            {
                "params": [self.model.layer_stacks.l1.linear.weight],
                "lr": LRs[4],
                "weight_decay": dense_wd,
            },
            {
                "params": [self.model.layer_stacks.l1.linear.bias],
                "lr": LRs[5],
                "weight_decay": 0.0,
            },
            {
                "params": [self.model.layer_stacks.l2.linear.weight],
                "lr": LRs[6],
                "weight_decay": dense_wd,
            },
            {
                "params": [self.model.layer_stacks.l2.linear.bias],
                "lr": LRs[7],
                "weight_decay": 0.0,
            },
            {
                "params": [self.model.layer_stacks.output.linear.weight],
                "lr": LRs[8],
                "weight_decay": dense_wd,
            },
            {
                "params": [self.model.layer_stacks.output.linear.bias],
                "lr": LRs[9],
                "weight_decay": 0.0,
            },
        ]

        # Layer-stack group factors (--ls-factors): weights decayed like the l1 factorizer, biases without decay.
        gfw = self.model.layer_stacks.group_factor_params(biases=False)
        gfb = self.model.layer_stacks.group_factor_params(biases=True)
        if gfw:
            train_params.append(
                {"params": gfw, "lr": LRs[2], "weight_decay": factorized_wd}
            )
            train_params.append({"params": gfb, "lr": LRs[3], "weight_decay": 0.0})

        if getattr(self.model, "router", None) is not None:
            train_params.append(
                {
                    "params": list(self.model.router.parameters()),
                    "lr": optimizer_config.lr * optimizer_config.router_lr_mult,
                    "weight_decay": 0.0,
                }
            )

        bucket_mult = optimizer_config.ft_bucket_lr_mult
        threat_mult = optimizer_config.threat_lr_mult
        if (bucket_mult, threat_mult) != (1.0, 1.0):
            features = self.model.input.features
            bucketed = {id(f.weight) for f in features if hasattr(f, "virtual_weight")}
            threats = {
                id(f.weight) for f in features if type(f).__name__ == "FullThreats"
            }
            rows = train_params[0]["params"]
            train_params[0]["params"] = [
                p for p in rows if id(p) not in bucketed | threats
            ]
            train_params.append(
                {
                    "params": [p for p in rows if id(p) in bucketed],
                    "lr": ft_lr * bucket_mult,
                    "weight_decay": ft_wd,
                }
            )
            train_params.append(
                {
                    "params": [p for p in rows if id(p) in threats],
                    "lr": ft_lr * threat_mult,
                    "weight_decay": ft_wd,
                }
            )

        # Merge the param groups with the identical (lr, weight_decay).
        from collections import defaultdict

        _merged = defaultdict(list)
        for g in train_params:
            _merged[(g["lr"], g["weight_decay"])].extend(g["params"])
        train_params = [
            {"params": params, "lr": lr, "weight_decay": wd}
            for (lr, wd), params in _merged.items()
        ]

        train_params = [group for group in train_params if len(group["params"]) > 0]

        return self.optimizer_wrapper.configure_optimizers(train_params)

    def enable_router_only_training(self):
        # Keep the original groups so AdamW can load its checkpoint. With no
        # gradient, AdamW skips evaluator parameters, including weight decay.
        self.model.requires_grad_(False)
        self.model.router.requires_grad_(True)
        self.model.router.probe_outside_top_four = True

    # --- train / eval switch ---
    def train(self, mode: bool = True):
        retval = super().train(mode)

        if self.optimizer_wrapper is not None:
            if mode:
                self.optimizer_wrapper.switch_to_train(True)
            else:
                self.optimizer_wrapper.switch_to_eval()

        return retval

    def eval(self):
        return self.train(False)

    @staticmethod
    def load_from_checkpoint(path, config, map_location="cpu"):
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
        nnue = NNUE(config=config)
        nnue.load_state_dict(checkpoint["state_dict"])
        return nnue

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    # --- hooks ---
    def on_train_epoch_start(self):
        self.optimizer_wrapper.on_train_epoch_start(self)
        if self.max_epoch is not None and self.num_batches_per_epoch is not None:
            self.max_steps = self.max_epoch * self.num_batches_per_epoch

    def on_train_epoch_end(self):
        self.optimizer_wrapper.on_train_epoch_end(self)
        self.loss_metrics["train_loss_epoch"].reset()

    def on_validation_epoch_start(self):
        self.optimizer_wrapper.on_validation_epoch_start(self)
        self._check_routing_sample = True

    def on_validation_epoch_end(self):
        self.loss_metrics["val_loss_epoch"].reset()

    def on_save_checkpoint(self, checkpoint):
        self.optimizer_wrapper.on_save_checkpoint(self, checkpoint)
        self.lambda_scheduler.on_save_checkpoint(checkpoint)

    def on_load_checkpoint(self, checkpoint, resuming: bool):
        self.lambda_scheduler.on_load_checkpoint(self, checkpoint, resuming=resuming)

    def on_train_batch_start(self, batch, batch_idx):
        self.optimizer_wrapper.on_train_batch_start(self, batch, batch_idx)

    # --- checkpoint state helpers ---
    def state_dict(self, *args, **kwargs):
        state = super().state_dict(*args, **kwargs)

        # torch.compile() adds _orig_mod. prefixes to parameter/buffer keys.
        # Strip them so checkpoints remain loadable by an uncompiled NNUE.
        if any("_orig_mod." in k for k in state):
            state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}

        # Lambda scheduler state (jitter_buffer is persistent=False)
        state["lambda_scheduler_state_dict"] = self.lambda_scheduler.state_dict()
        state["jitter_buffer_value"] = self.lambda_scheduler.jitter_buffer

        # Optimizer state
        if (
            self.optimizer_wrapper is not None
            and getattr(self.optimizer_wrapper, "optimizer", None) is not None
        ):
            state["optimizer_state_dict"] = (
                self.optimizer_wrapper.optimizer.state_dict()
            )

        return state

    def load_state_dict(self, state_dict, *args, **kwargs):
        state_dict = dict(state_dict)
        lambda_scheduler_state = state_dict.pop("lambda_scheduler_state_dict", None)
        jitter_buffer_value = state_dict.pop("jitter_buffer_value", None)
        optimizer_state = state_dict.pop("optimizer_state_dict", None)

        # If this NNUE (or a submodule) was torch.compile'd, the expected keys
        # contain _orig_mod. prefixes that plain checkpoint keys don't have.
        # Build a mapping from the plain key to the actual key and remap.
        expected = super().state_dict()
        if any("_orig_mod." in k for k in expected):
            remap = {k.replace("_orig_mod.", ""): k for k in expected}
            state_dict = {remap.get(k, k): v for k, v in state_dict.items()}

        super().load_state_dict(state_dict, *args, **kwargs)

        if lambda_scheduler_state is not None:
            self.lambda_scheduler.load_state_dict(lambda_scheduler_state)

        if jitter_buffer_value is not None:
            self.lambda_scheduler.jitter_buffer.copy_(
                jitter_buffer_value.to(
                    device=self.lambda_scheduler.jitter_buffer.device,
                    dtype=self.lambda_scheduler.jitter_buffer.dtype,
                )
            )

        if (
            optimizer_state is not None
            and self.optimizer_wrapper is not None
            and getattr(self.optimizer_wrapper, "optimizer", None) is not None
        ):
            self.optimizer_wrapper.optimizer.load_state_dict(optimizer_state)

    # --- Training step implementation ---

    def train_step(
        self,
        batch,
        current_epoch,
        global_step,
        *,
        forward=None,
        record_gap_loss=False,
        record_router_gradients=False,
    ):
        _ = current_epoch
        predictions = self.predict_batch(
            batch, global_step, forward=forward, update_routes=True
        )
        main, total, metrics = self.compute_losses(
            predictions,
            batch,
            global_step,
            record_gap_loss=record_gap_loss,
            record_router_gradients=record_router_gradients,
        )
        self.loss_metrics["train_loss_epoch"].update(main.detach())
        costs = metrics.pop("gradient_costs", None)
        if costs is not None and self.model.router.balance_jitter:
            metrics.update(
                self.model.router.jitter_assignment_metrics(
                    batch[-1], predictions.route.primary
                )
            )
        gradients = (
            self.router_gradient_components(batch[-1], predictions.route, costs)
            if costs is not None
            else None
        )
        return {
            "loss": total,
            "train_loss": main.detach(),
            "routing_gap_loss": metrics.pop("gap_loss", None),
            "routing_gradients": gradients,
            "routing": metrics,
        }

    @torch.compiler.disable
    @torch.enable_grad()
    def router_gradient_components(self, contexts, route, costs):
        router = self.model.router
        mc = self.config.model_config
        # Detached leaves keep the replay outside DDP and leave real gradients
        # untouched. Expert outputs, targets and selected IDs are reused.
        parameters = tuple(p.detach().requires_grad_() for p in router.parameters())
        raw = router.raw_logits(contexts, parameters)
        ids = torch.cat((route.primary[:, None], route.challengers), dim=1)
        candidate_scores = raw.gather(1, ids)
        if router.balance_jitter:
            # Replay the original noisy scores through the detached parameter copy.
            candidate_scores = route.scores.detach() + (
                candidate_scores - candidate_scores.detach()
            )
        routing, probabilities = soft_route_loss(
            candidate_scores,
            costs[:, :1],
            costs[:, 1:-1],
            costs[:, -1:],
            mc.moe11_temperature,
            kl_tau=mc.moe_kl_tau,
            kl_smoothing=mc.moe_kl_smoothing,
        )
        route_grads = torch.autograd.grad(
            mc.moe11_alpha * routing, parameters, retain_graph=True
        )
        z_grads = torch.autograd.grad(
            router.z_loss_weight * router_z_loss(raw),
            parameters,
            retain_graph=bool(mc.moe_margin_weight),
        )
        components = [route_grads, z_grads]
        if mc.moe_margin_weight:
            correction, _, _, _ = challenger_margin_loss(
                candidate_scores,
                probabilities,
                costs[:, :1],
                costs[:, 1:-1],
                costs[:, -1:],
                mc.moe_margin,
                mc.moe_margin_gain_scale,
                mc.moe_margin_max_amplification,
                mc.moe_margin_probability_scale,
            )
            components.append(
                torch.autograd.grad(mc.moe_margin_weight * correction, parameters)
            )
        return torch.stack(
            [torch.cat([g.flatten() for g in gradients]) for gradients in components]
        )

    @torch.no_grad()
    def val_step(self, batch, current_epoch, global_step):
        _ = current_epoch
        predictions = self.predict_batch(batch, global_step)
        main, _, metrics = self.compute_losses(
            predictions, batch, global_step, validation=True, record_gap_loss=True
        )
        self.loss_metrics["val_loss_epoch"].update(main)
        outputs = {"val_loss": main, "routing": metrics}
        if isinstance(predictions, CandidatePredictions):
            primary = predictions.route.primary
            num_experts = self.model.router.num_experts
            game_or_tree = primary + (batch[4].flatten() > 1).long() * num_experts
            comparison_id = predictions.route.comparison_id
            rows = 3 + len(self.model.router.validation_biases)
            counts = primary.new_zeros(rows * num_experts)
            indices = torch.cat(
                (
                    game_or_tree,
                    predictions.route.challengers.flatten() + 2 * num_experts,
                )
            )
            if comparison_id is not None:
                # Same positions, weights, quantization and lambda draw as the primary route.
                target, weights = sf_loss_targets(
                    batch[5].float(),
                    batch[4].float(),
                    self.config.loss_params,
                    self.current_lambda,
                )
                costs = unreduced_sf_loss(
                    (
                        predictions.comparison * self.model.quantization.nnue2score
                    ).float(),
                    target,
                    self.config.loss_params,
                )
                for k, (name, _) in enumerate(self.model.router.validation_biases):
                    ids = comparison_id[:, k]
                    indices = torch.cat((indices, ids + (3 + k) * num_experts))
                    metrics[f"{name}_loss"] = weighted_mean(
                        costs[:, k : k + 1], weights
                    )
                    metrics[f"{name}_switch_rate"] = (ids != primary).float().mean()
            counts.scatter_add_(0, indices, torch.ones_like(indices))
            outputs["routing_traffic"] = (
                counts.view(rows, num_experts),
                metrics.pop("expert_regret"),
            )
            outputs["routing_gap_loss"] = metrics.pop("gap_loss")
            outputs["margin_probability_histogram"] = metrics.pop(
                "margin_probability_histogram", None
            )
        if metrics and self._check_routing_sample:
            self._check_routing_sample = False
            metrics.update(self.routing_sample_metrics(batch, global_step))
            scores = predictions.route.scores
            if scores.shape[1] == 4:
                sample_gaps = scores[:512, :1] - scores[:512, 2:]
                p50, p95 = torch.quantile(
                    sample_gaps, scores.new_tensor([0.5, 0.95]), dim=0
                )
                metrics.update(
                    sample_rank_3_gap_p50=p50[0],
                    sample_rank_3_gap_p95=p95[0],
                    sample_rank_4_gap_p50=p50[1],
                    sample_rank_4_gap_p95=p95[1],
                )
        return outputs

    @torch.no_grad()
    def routing_sample_metrics(self, batch, current_step):
        # Keep the same held-out positions throughout a run. Reuse the already
        # sampled per-example lambda values and the current warmup phase.
        if self._routing_sample is None:
            self._routing_sample = tuple(t[:512].clone() for t in batch)
            self._routing_sample_contexts = batch[-1].clone()
        sample = self._routing_sample
        _, _, _, _, outcome, score, _ = sample
        actual_lambda = self.current_lambda
        if actual_lambda.ndim:
            actual_lambda = actual_lambda[: len(score)]
            if len(actual_lambda) < len(score):
                actual_lambda = self.current_lambda.mean()
        params = self.config.loss_params
        target, weights = sf_loss_targets(score, outcome, params, actual_lambda)
        scale = self.model.quantization.nnue2score
        quantization = self.quantization_flags(current_step)
        router = self.model.router
        raw = router.raw_logits(sample[-1])
        logits = router.dispatch_logits(raw)
        frozen = router.inference_ids(sample[-1])
        # Solve on a full batch while scoring every expert on its fixed subset.
        solved = router.batch_bias(router(self._routing_sample_contexts))
        live = (logits + solved).argmax(dim=1)
        ft = self.model.forward_ft(*sample[:4], *quantization)
        ids = torch.arange(router.num_experts, device=ft.device).expand(len(ft), -1)
        prepared = self.model.layer_stacks.prepare(quantization[1])
        predictions = self.model.probe_stacks(ft, ids, *quantization, prepared)
        costs = unreduced_sf_loss(predictions * scale, target, params)
        best_cost = costs.amin(dim=1, keepdim=True)
        random_cost = costs.mean(dim=1, keepdim=True)
        scores = predictions.float() * scale
        score_std = scores.std(dim=1, correction=0)
        low, high = torch.quantile(scores, scores.new_tensor([0.1, 0.9]), dim=1)
        metrics = {
            "heldout_expert_score_std": weighted_mean(score_std[:, None], weights),
            "heldout_expert_score_p10_p90": weighted_mean(
                (high - low)[:, None], weights
            ),
        }
        if router.probe_outside_top_four:
            # Replay training's candidate selection on the fixed sample
            # without updating the controller or evaluating another stack.
            persistent = router.starting_bias()
            dispatch = solved if router.dispatch_policy == "batch" else persistent
            hard_scores = logits + dispatch
            primary = hard_scores.argmax(dim=1, keepdim=True)
            other = hard_scores.scatter(1, primary, -torch.inf).topk(3, dim=1)
            ranked = torch.cat((primary, other.indices), dim=1)
            generator = torch.Generator(device=logits.device).manual_seed(router.seed)
            candidates = replace_last_with_uniform_probe(
                ranked, generator, router.num_experts
            )
            scores = raw.gather(1, candidates)
            metrics.update(
                temperature_gradient_agreement(
                    sample[-1], candidates, scores, costs, weights
                )
            )
        for name, routed in (
            ("raw", raw.argmax(dim=1)),
            ("batch_solve", live),
            ("export_bias", frozen),
        ):
            chosen = costs.gather(1, routed[:, None])
            rank = (
                1
                + (costs < chosen).sum(dim=1, keepdim=True)
                + ((costs == chosen).sum(dim=1, keepdim=True) - 1) * 0.5
            )
            metrics[f"heldout_{name}_loss"] = weighted_mean(chosen, weights)
            metrics[f"heldout_{name}_rank"] = weighted_mean(rank, weights)
            metrics[f"heldout_{name}_rank_fraction"] = weighted_mean(
                (rank - 1) / (router.num_experts - 1), weights
            )
            metrics[f"heldout_{name}_gain_vs_random"] = weighted_mean(
                random_cost - chosen, weights
            )
            metrics[f"heldout_{name}_top16"] = weighted_mean(
                (rank <= 16).float(), weights
            )
            metrics[f"heldout_{name}_regret"] = weighted_mean(
                chosen - best_cost, weights
            )
        top = raw.topk(2, dim=1).values
        bottom, bottom_ids = raw.topk(2, dim=1, largest=False)
        gap_quantile = raw.new_tensor(0.95)
        minimum_counts = bottom_ids[:, 0].bincount(minlength=router.num_experts)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(minimum_counts)
        minimum_id = minimum_counts.argmax()
        metrics.update(
            heldout_raw_top_gap_p95=torch.quantile(top[:, 0] - top[:, 1], gap_quantile),
            heldout_raw_bottom_gap_p95=torch.quantile(
                bottom[:, 1] - bottom[:, 0], gap_quantile
            ),
            heldout_raw_min_expert=minimum_id.float(),
            heldout_raw_min_expert_share=minimum_counts.max() / minimum_counts.sum(),
        )
        metrics["heldout_route_disagreement"] = (live != frozen).float().mean()
        if self._previous_frozen_ids is not None:
            metrics["heldout_route_churn"] = (
                (self._previous_frozen_ids != frozen).float().mean()
            )
        self._previous_frozen_ids = frozen
        return metrics

    def prefetch_hook(self):
        """``hook(batch)`` for the loader's prefetch thread (DevicePrefetcher), or None: the
        index-only work the model can do on a training batch once it is on the GPU, ahead of the
        step. It unpacks the batch as compute_loss does."""
        prepare = self.model.input.prefetch_preparer()
        if prepare is None:
            return None

        def hook(batch):
            _us, _them, white_indices, black_indices, *_rest = batch
            prepare(white_indices, black_indices)

        return hook

    def quantization_flags(self, current_step):
        quantize = current_step >= self.config.fake_quant_warmup_steps
        return (
            self.config.use_fake_act_quantization and quantize,
            self.config.use_fake_weight_quantization and quantize,
        )

    def predict_batch(self, batch, current_step, *, forward=None, update_routes=False):
        us, them, white_indices, black_indices, _, _, indices = batch
        forward = self.model if forward is None else forward
        args = (
            us,
            them,
            white_indices,
            black_indices,
            indices,
            *self.quantization_flags(current_step),
        )
        if getattr(self.model, "router", None) is not None:
            return forward(*args, probe=True, update_routes=update_routes)
        return forward(*args)

    def compute_loss(self, batch: tuple[Tensor, ...], current_step: int):
        prediction = self.predict_batch(
            batch, current_step, update_routes=self.training
        )
        return self.compute_loss_with_scorenet(prediction, batch, current_step)

    def compute_loss_with_scorenet(self, scorenet, batch, current_step):
        main, total, _ = self.compute_losses(scorenet, batch, current_step)
        return total if self.training else main

    def compute_losses(
        self,
        prediction,
        batch,
        current_step,
        *,
        validation=False,
        record_gap_loss=False,
        record_router_gradients=False,
    ):
        _, _, _, _, outcome, score, _ = batch
        pair = isinstance(prediction, CandidatePredictions)
        scale = self.model.quantization.nnue2score
        scorenet = (prediction.primary if pair else prediction) * scale

        actual_lambda = self.lambda_scheduler(
            loss_params=self.config.loss_params,
            current_step=current_step,
            max_steps=self.max_steps,
            is_training=self.training,
            scorenet=scorenet,
        )
        if not torch.is_tensor(actual_lambda):
            # Keep a stable tensor input for the compiled loss as lambda changes.
            actual_lambda = torch.full(
                (), actual_lambda, dtype=scorenet.dtype, device=scorenet.device
            )

        self.current_lambda = actual_lambda.detach()
        if pair:
            mc = self.config.model_config
            main, route, metrics = self._moe11_loss_fn(
                scorenet,
                prediction.challengers * scale,
                prediction.route.scores,
                score,
                outcome,
                self.config.loss_params,
                actual_lambda,
                mc.moe11_temperature,
                prediction.route.primary if validation else None,
                prediction.route.forced if self.training else None,
                record_gap_loss=record_gap_loss,
                uniform_challenger=self.training
                and self.model.router.probe_outside_top_four,
                record_router_gradients=record_router_gradients,
                num_experts=self.model.router.num_experts,
                kl_tau=mc.moe_kl_tau,
                kl_smoothing=mc.moe_kl_smoothing,
                margin_weight=mc.moe_margin_weight,
                margin=mc.moe_margin,
                margin_gain_scale=mc.moe_margin_gain_scale,
                margin_max_amplification=mc.moe_margin_max_amplification,
                margin_probability_scale=mc.moe_margin_probability_scale,
            )
            metrics["controller_forced"] = prediction.route.forced.float().mean()
            metrics["dispatch_export_disagreement"] = (
                prediction.route.disagreement.float().mean()
            )
            z_loss = prediction.route.z_loss
            weighted_z_loss = self.model.router.z_loss_weight * z_loss
            metrics["router_z_loss"] = z_loss.detach()
            metrics["weighted_router_z_loss"] = weighted_z_loss.detach()
            metrics["raw_logit_span"] = prediction.route.raw_logit_span
            total = main + mc.moe11_alpha * route + weighted_z_loss
            if mc.moe_margin_weight:
                margin_loss = metrics["weighted_margin_loss"]
                total = total + margin_loss
                metrics["weighted_margin_loss"] = margin_loss.detach()
            return main, total, metrics

        main = self._sf_loss_fn(
            scorenet, score, outcome, self.config.loss_params, actual_lambda
        )
        return main, main, {}
