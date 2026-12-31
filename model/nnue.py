import torch
from torch import Tensor, nn
from torchmetrics import MeanMetric, MetricCollection

from .config import NNUEConfig
from .lambda_utils import LambdaController
from .model import NNUEModel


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


def _double_sigmoid(x: Tensor, offset: float, scaling: float) -> Tensor:
    s = (x - offset) / scaling
    sm = (-x - offset) / scaling
    return 0.5 * (1.0 + s.sigmoid() - sm.sigmoid())


# SourceKind of the data loader (data_loader/cpp/lib/training_data_entry.h)
SOURCE_BT4, SOURCE_BT6, SOURCE_LTC, _SOURCE_TB, SOURCE_LEELA96 = 0, 1, 2, 3, 5


@torch.no_grad()
def compute_target(
    score: Tensor, outcome: Tensor, loss_params
) -> tuple[Tensor, Tensor, Tensor]:
    """What the loss needs to know of a batch: the expected result that the score stands for, the
    result of the game (2 = none) and the weight of each row. The data loader adds 10 * SourceKind
    to the result."""
    source = torch.floor(outcome / 10.0)
    outcome = outcome - 10.0 * source
    leela96 = source == SOURCE_LEELA96
    bt6_game = (source == SOURCE_BT6) & (outcome <= 1.5)
    row_weight = (
        1.0
        + (loss_params.leela96_loss_weight - 1.0) * leela96
        + (loss_params.bt6_game_loss_weight - 1.0) * bt6_game
    )

    score = remap_tablebase_score(
        score,
        base=loss_params.tb_remap_base,
        scale=loss_params.tb_remap_scale,
        decay=loss_params.tb_remap_decay,
    )
    pf = _double_sigmoid(score, loss_params.out_offset, loss_params.out_scaling)
    if loss_params.target_mode == "dual_pf":
        pf_bt4 = _double_sigmoid(
            score, loss_params.bt4_out_offset, loss_params.bt4_out_scaling
        )
        pf_ltc = _double_sigmoid(
            score, loss_params.ltc_out_offset, loss_params.ltc_out_scaling
        )
        pf = torch.where((source == SOURCE_BT4) | leela96, pf_bt4, pf)
        pf = torch.where(source == SOURCE_LTC, pf_ltc, pf)

    return pf, outcome, row_weight


def calculate_sf_loss(scorenet, score, outcome, loss_params, actual_lambda, mask=None):
    """The mean over the members of the ensemble (the columns of scorenet) of the weighted mean
    over the positions. actual_lambda broadcasts to scorenet, so each member can have its own
    targets. mask tells which positions each member learns from (None: all)."""
    pf, outcome, row_weight = compute_target(score, outcome, loss_params)

    qf = _double_sigmoid(scorenet, loss_params.in_offset, loss_params.in_scaling)

    t = torch.where(outcome > 1.5, pf, outcome)
    pt = pf * actual_lambda + t * (1.0 - actual_lambda)

    loss = torch.pow(torch.abs(pt - qf), loss_params.pow_exp)
    if loss_params.qp_asymmetry != 0.0:
        loss = loss * ((qf > pt) * loss_params.qp_asymmetry + 1)

    weights = 1 + (2.0**loss_params.w1 - 1) * torch.pow(
        (pf - 0.5) ** 2 * pf * (1 - pf), loss_params.w2
    )
    weights = weights * row_weight
    if mask is not None:
        weights = weights * mask
    # The clamp only matters for a batch without any position for a member
    total = weights.sum(dim=0).clamp(min=1e-6)
    return ((loss * weights).sum(dim=0) / total).mean()


@torch.no_grad()
def bagging_mask(
    us: Tensor, white_indices: Tensor, members: int, fraction: float
) -> Tensor:
    """(batch_size, members): 1 for the positions that a member learns from. A hash of the position
    and the member decides, so it is the same whenever and wherever the position is met.

    All of it is int32 that wraps around, with constants that fit: in int64, inductor narrows some
    values to int32 for CUDA, and triton rejects constants that do not fit."""

    def mix(h: Tensor) -> Tensor:
        # The masks drop the copies of the sign bit that >> shifts in
        h = (h ^ ((h >> 16) & 0xFFFF)) * 0x45D9F3B
        h = (h ^ ((h >> 16) & 0xFFFF)) * 0x45D9F3B
        return h ^ ((h >> 16) & 0xFFFF)

    # A sum does not depend on the order of the features nor on the padding (-1 -> 0)
    features = mix(white_indices.int() + 1).sum(dim=1, keepdim=True, dtype=torch.int32)
    position = mix(features + (us > 0.5).int() * 0x5BD1E995)
    salt = torch.arange(1, members + 1, device=us.device, dtype=torch.int32)
    # The hashes are uniform over the range of int32
    threshold = min(int(fraction * 2**32) - 2**31, 2**31 - 1)
    return (mix(position ^ (salt * 0x27D4EB2D)) < threshold).to(us.dtype)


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

        # Initialize the lambda controller. Each member of the ensemble has jitter of its own.
        self.lambda_scheduler = LambdaController(config.model_config.ls_ensemble)

        # The loss runs as ~20 eager pointwise kernels per step outside the
        # compiled model; replaced by a compiled version on request.
        self._sf_loss_fn = calculate_sf_loss
        self._bagging_mask_fn = bagging_mask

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
        self._sf_loss_fn = torch.compile(calculate_sf_loss)
        self._bagging_mask_fn = torch.compile(bagging_mask)

    # --- setup optimizers and training hooks ---
    def configure_optimizers(self):
        optimizer_config = self.config.optimizer_config
        self.optimizer_wrapper = optimizer_config.get_optimizer_wrapper()

        LRs = [optimizer_config.lr] * 10
        LRs[0] *= optimizer_config.ft_lr_mult
        LRs[1] *= optimizer_config.ft_lr_mult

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
                "lr": LRs[0],
                "weight_decay": ft_wd,
            },
            {
                "params": _get_parameters(
                    [self.model.input], get_biases=False, get_virtual=True
                ),
                "lr": LRs[0],
                "weight_decay": virtual_ft_wd,
            },
            {
                "params": _get_parameters([self.model.input], get_biases=True),
                "lr": LRs[1],
                "weight_decay": 0.0,
            },
        ]
        # Dense Layer Stacks
        for stacks in self.model.layer_stacks.members:
            for params, lr, weight_decay in (
                (stacks.l1.factorized_linear.weight, LRs[2], factorized_wd),
                (stacks.l1.factorized_linear.bias, LRs[3], 0.0),
                (stacks.l1.linear.weight, LRs[4], dense_wd),
                (stacks.l1.linear.bias, LRs[5], 0.0),
                (stacks.l2.linear.weight, LRs[6], dense_wd),
                (stacks.l2.linear.bias, LRs[7], 0.0),
                (stacks.output.linear.weight, LRs[8], dense_wd),
                (stacks.output.linear.bias, LRs[9], 0.0),
            ):
                train_params.append(
                    {"params": [params], "lr": lr, "weight_decay": weight_decay}
                )

        # Layer-stack group factors (--ls-factors): weights decayed like the l1 factorizer, biases without decay.
        gfw = self.model.layer_stacks.group_factor_params(biases=False)
        gfb = self.model.layer_stacks.group_factor_params(biases=True)
        if gfw:
            train_params.append(
                {"params": gfw, "lr": LRs[2], "weight_decay": factorized_wd}
            )
            train_params.append({"params": gfb, "lr": LRs[3], "weight_decay": 0.0})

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
                    "lr": LRs[0] * bucket_mult,
                    "weight_decay": ft_wd,
                }
            )
            train_params.append(
                {
                    "params": [p for p in rows if id(p) in threats],
                    "lr": LRs[0] * threat_mult,
                    "weight_decay": ft_wd,
                }
            )

        # The tables of the hierarchical factorizers (--ft-hier-factors) overlap, so they get
        # smaller learning rates: a row then moves about as fast as with a single table.
        hier_mult = optimizer_config.hier_virtual_lr_mult
        table_mults = {}
        for f in self.model.input.features:
            for table, _ in f.virtual_factors():
                if table is getattr(f, "virtual_weight", None):
                    # K32H3's global table, next to its king and block tables
                    mult = max(0.25, 1.0 - 2.0 * hier_mult)
                elif type(f).__name__ == "FullThreats":
                    mult = threat_mult * hier_mult
                else:
                    mult = hier_mult
                table_mults[id(table)] = mult
        tables = [p for p in train_params[1]["params"] if id(p) in table_mults]
        train_params[1]["params"] = [
            p for p in train_params[1]["params"] if id(p) not in table_mults
        ]
        for p in tables:
            train_params.append(
                {
                    "params": [p],
                    "lr": LRs[0] * table_mults[id(p)],
                    "weight_decay": virtual_ft_wd,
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

    def train_step(self, batch, current_epoch, global_step, model=None):
        """model: what to run in place of self.model, i.e. its DDP wrapper."""
        _ = current_epoch
        loss = self.compute_loss(batch, global_step, model)
        self.loss_metrics["train_loss_epoch"].update(loss.detach())
        return {"loss": loss, "train_loss": loss.detach()}

    @torch.no_grad()
    def val_step(self, batch, current_epoch, global_step):
        _ = current_epoch
        loss = self.compute_loss(batch, global_step)
        self.loss_metrics["val_loss_epoch"].update(loss)
        return {"val_loss": loss}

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

    def compute_loss(self, batch: tuple[Tensor, ...], current_step: int, model=None):
        quantize = current_step >= self.config.fake_quant_warmup_steps
        (
            us,
            them,
            white_indices,
            black_indices,
            outcome,
            score,
            layer_stack_indices,
        ) = batch
        scorenet = (self.model if model is None else model)(
            us,
            them,
            white_indices,
            black_indices,
            layer_stack_indices,
            self.config.use_fake_act_quantization and quantize,
            self.config.use_fake_weight_quantization and quantize,
        )
        scorenet = scorenet * self.model.quantization.nnue2score

        actual_lambda = self.lambda_scheduler(
            loss_params=self.config.loss_params,
            current_step=current_step,
            max_steps=self.max_steps,
            is_training=self.training,
            scorenet=scorenet,
        )
        if not torch.is_tensor(actual_lambda):
            # A stable tensor input keeps the compiled loss from respecializing
            # on every schedule value when jitter is disabled.
            # torch.full fills on the device; new_tensor would copy from pageable host memory,
            # which synchronizes the host with the GPU every step.
            actual_lambda = torch.full(
                (), actual_lambda, dtype=scorenet.dtype, device=scorenet.device
            )

        self.current_lambda = actual_lambda.detach()

        mask = None
        fraction = self.config.loss_params.ls_bagging_fraction
        if self.training and fraction < 1.0:
            mask = self._bagging_mask_fn(us, white_indices, scorenet.shape[1], fraction)

        return self._sf_loss_fn(
            scorenet, score, outcome, self.config.loss_params, actual_lambda, mask
        )
