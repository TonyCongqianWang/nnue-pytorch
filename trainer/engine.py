"""Training engine for NNUE.

`SimpleTrainer` provides the training loop used by the project,
while keeping `model.NNUE` as a plain `torch.nn.Module`.
"""

from __future__ import annotations

import inspect
import os
from collections import deque
from collections.abc import Iterable
from itertools import islice
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from .moe11_diagnostics import RoutingDiagnostics, router_gradient_metrics


def init_distributed(
    backend: str | None = None,
    local_rank: int | None = None,
    device_type: str | None = None,
):
    """Initialize the distributed process group if multi-process training.

    Returns ``(rank, world_size, local_rank)``.  For single-process runs the
    returned values are ``(0, 1, 0)``.
    """
    if local_rank is None:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if dist.is_available() and dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        rank = int(os.environ.get("RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))

        if world_size > 1 and dist.is_available():
            if backend is None:
                if device_type == "cpu":
                    backend = "gloo"
                else:
                    backend = "nccl" if torch.cuda.is_available() else "gloo"
            kwargs = {}
            if backend == "nccl":
                # Bind the process group to this rank's GPU. This eagerly
                # forms the NCCL communicator and lets device-less
                # collectives (such as the epoch-end torchmetrics barrier)
                # target the bound device instead of the current-context
                # device, which torch warns about.
                kwargs["device_id"] = torch.device("cuda", local_rank)
            dist.init_process_group(backend, init_method="env://", **kwargs)

    if torch.cuda.is_available() and device_type != "cpu":
        torch.cuda.set_device(local_rank)

    return rank, world_size, local_rank


def is_one_cycle(scheduler: Any) -> bool:
    """Return True if *scheduler* should be stepped per optimizer step."""
    if isinstance(scheduler, dict):
        scheduler = scheduler.get("scheduler", scheduler)
    if scheduler is None:
        return False
    if isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR):
        return True
    # The project wraps OneCycleLR in SafeOneCycleLR.
    name = scheduler.__class__.__name__
    return "OneCycleLR" in name


def _unwrap_module(module: nn.Module) -> nn.Module:
    """Strip DDP and torch.compile() wrappers until the original module."""
    while isinstance(module, DDP):
        module = module.module
    while hasattr(module, "_orig_mod"):
        module = module._orig_mod
    return module


class SimpleTrainer:
    """Training loop for NNUE.

    The trainer owns the loop, callbacks, logging, checkpointing and basic
    distributed-data-parallel handling.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        schedulers: Iterable[Any] | None,
        max_epochs: int,
        check_val_every_n_epoch: int,
        gradient_clip_val: float,
        log_every_n_steps: int,
        default_root_dir: str | None,
        callbacks: Iterable[Any] | None,
        logger: Any | None,
        device: str | torch.device,
        rank: int,
        world_size: int,
        local_rank: int,
        checkpoint_writer: Any | None = None,
    ):
        self.model = model
        self.optimizer = optimizer
        self.max_epochs = max_epochs
        self.check_val_every_n_epoch = check_val_every_n_epoch
        self.gradient_clip_val = gradient_clip_val
        self.log_every_n_steps = log_every_n_steps
        self.default_root_dir = default_root_dir or "."
        self.callbacks: list[Any] = list(callbacks) if callbacks is not None else []

        # Accept a single logger or a list.  Expose the first logger as
        # ``self.logger`` (matching the trainer interface) and keep the full list
        # as ``self.loggers`` so metrics can be forwarded to every logger.
        if isinstance(logger, (list, tuple)):
            self.loggers: list[Any] = list(logger)
            self.logger = self.loggers[0] if self.loggers else None
        else:
            self.loggers = [logger] if logger is not None else []
            self.logger = logger

        self.device = torch.device(device)
        self.rank = rank
        self.world_size = world_size
        self.local_rank = local_rank
        self.checkpoint_writer = checkpoint_writer

        # Parity aliases used by callbacks and future train.py code.
        self.is_global_zero = self.rank == 0
        self.sanity_checking: bool = False
        self.should_stop: bool = False

        self.current_epoch: int = 0
        self.global_step: int = 0
        self.num_training_batches: int | None = None
        self.num_val_batches: int | None = None
        self.callback_metrics: dict = {}

        # Normalise scheduler list: the project returns either a scheduler or a
        # dict of the form {"scheduler": scheduler, "interval": "step"}.
        self._schedulers: list[Any] = []
        for sch in schedulers or []:
            if isinstance(sch, dict):
                self._schedulers.append(sch.get("scheduler", sch))
            else:
                self._schedulers.append(sch)

        # Move model to the target device and, in multi-process settings, wrap
        # the inner NNUEModel with DDP.  Gradients all-reduce through the model
        # forward pass; the loss is computed outside so callbacks can keep the
        # plain NNUE object as ``self.model``.
        self.model.to(self.device)
        self._ddp_model: nn.Module | None = None
        if self.world_size > 1:
            inner_model = _unwrap_module(self.model).model
            inner_model.to(self.device)
            kwargs = {
                "gradient_as_bucket_view": True,
                "static_graph": True,
                "find_unused_parameters": False,
                "bucket_cap_mb": 50,
            }
            buffer_arg = (
                "forward_sync_buffers"
                if "forward_sync_buffers" in inspect.signature(DDP).parameters
                else "broadcast_buffers"
            )
            kwargs[buffer_arg] = False
            if self.device.type == "cuda":
                kwargs["device_ids"] = [self.local_rank]
                kwargs["output_device"] = self.local_rank
            self._ddp_model = DDP(inner_model, **kwargs)

        router = getattr(
            getattr(_unwrap_module(self.model), "model", None), "router", None
        )
        self.routing_diagnostics = (
            RoutingDiagnostics(router, self.default_root_dir, rank, world_size)
            if router is not None
            else None
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _call_callbacks(self, hook: str, *args, **kwargs):
        for cb in self.callbacks:
            method = getattr(cb, hook, None)
            if method is not None:
                method(*args, **kwargs)

    def _move_batch_to_device(self, batch):
        return tuple(
            t.to(self.device, non_blocking=True) if isinstance(t, torch.Tensor) else t
            for t in batch
        )

    def _log_metrics(self, metrics: dict, step: int | None = None):
        if self.rank != 0:
            return
        if not self.loggers:
            return
        for logger in self.loggers:
            logger.log_metrics(metrics, step=step)

    def _training_step(
        self, batch, *, record_gap_loss=False, record_router_gradients=False
    ):
        options = {"record_gap_loss": True} if record_gap_loss else {}
        if record_router_gradients:
            options["record_router_gradients"] = True
        if self._ddp_model is not None:
            return _unwrap_module(self.model).train_step(
                batch,
                self.current_epoch,
                self.global_step,
                forward=self._ddp_model,
                **options,
            )
        return self.model.train_step(
            batch, self.current_epoch, self.global_step, **options
        )

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------
    def save_checkpoint(self, path: str):
        """Save a checkpoint.

        The checkpoint contains the epoch, global step, model state (which
        already includes optimizer/lambda state from ``NNUE.state_dict``), and
        scheduler states.  The file is written only on rank 0, but the save
        hooks are run on every rank so that in-flight state (e.g. weight
        clipping, optimizer eval mode) stays consistent across processes.
        """
        unwrapped = _unwrap_module(self.model)
        checkpoint = {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "state_dict": unwrapped.state_dict(),
            "lr_schedulers": [sch.state_dict() for sch in self._schedulers],
        }

        # Model-level hook (e.g. lambda/optimizer state and eval-mode swaps).
        if hasattr(unwrapped, "on_save_checkpoint"):
            unwrapped.on_save_checkpoint(checkpoint)

        # Callback-level hooks.
        self._call_callbacks("on_save_checkpoint", self, checkpoint)

        if getattr(getattr(unwrapped, "model", None), "router", None) is not None:
            local_rng = {
                "cpu": torch.get_rng_state(),
                "jitter": unwrapped.lambda_scheduler.jitter_buffer.detach()
                .cpu()
                .clone(),
            }
            if self.device.type == "cuda":
                local_rng["cuda"] = torch.cuda.get_rng_state(self.device)
            if (
                unwrapped._routing_sample_contexts is not None
                and unwrapped._previous_frozen_ids is not None
            ):
                local_rng["routing_sample"] = tuple(
                    t.cpu() for t in unwrapped._routing_sample
                )
                local_rng["routing_sample_contexts"] = (
                    unwrapped._routing_sample_contexts.cpu()
                )
                local_rng["routing_sample_frozen_ids"] = (
                    unwrapped._previous_frozen_ids.cpu()
                )
            if self.world_size > 1:
                rank_states = [None] * self.world_size if self.rank == 0 else None
                dist.gather_object(local_rng, rank_states, dst=0)
            else:
                rank_states = [local_rng]
            checkpoint["moe11_rank_rng"] = rank_states

        if self.rank == 0:
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            if self.checkpoint_writer is not None:
                # Snapshot into the writer's persistent host buffers and
                # serialize on the background thread (training keeps
                # mutating GPU state).
                self.checkpoint_writer.submit(checkpoint, path)
            else:
                torch.save(checkpoint, path)

    def flush_checkpoints(self) -> None:
        """Block until every asynchronous checkpoint write is on disk."""
        if self.checkpoint_writer is not None:
            self.checkpoint_writer.flush()

    def load_checkpoint(self, path: str):
        """Load a checkpoint and return the raw dictionary."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)

        unwrapped = _unwrap_module(self.model)
        unwrapped.load_state_dict(checkpoint["state_dict"])
        self.current_epoch = checkpoint.get("epoch", 0)
        self.global_step = checkpoint.get("global_step", 0)
        if self.routing_diagnostics is not None:
            self.routing_diagnostics.reset_training_window(self.global_step)

        # Restore scheduler states if they were saved.
        scheduler_states = checkpoint.get("lr_schedulers", [])
        for sch, state in zip(self._schedulers, scheduler_states):
            sch.load_state_dict(state)

        # Model-level resume hook (e.g. lambda jitter buffer).
        if hasattr(unwrapped, "on_load_checkpoint"):
            unwrapped.on_load_checkpoint(checkpoint, resuming=True)

        self._call_callbacks("on_load_checkpoint", self, checkpoint)
        if rank_states := checkpoint.get("moe11_rank_rng"):
            # Rank zero's stream supports a change in world size. Same-world
            # resumes restore each rank's exact lambda RNG and batch jitter.
            rng = rank_states[self.rank % len(rank_states)]
            torch.set_rng_state(rng["cpu"].cpu())
            if self.device.type == "cuda" and "cuda" in rng:
                torch.cuda.set_rng_state(rng["cuda"].cpu(), self.device)
            unwrapped.lambda_scheduler.jitter_buffer.copy_(rng["jitter"])
            if len(rank_states) == self.world_size and "routing_sample" in rng:
                unwrapped._routing_sample = rng["routing_sample"]
                unwrapped._routing_sample_contexts = rng["routing_sample_contexts"]
                unwrapped._previous_frozen_ids = rng["routing_sample_frozen_ids"]
        return checkpoint

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    def fit(self, train_loader, val_loader=None):
        self.num_training_batches = (
            len(train_loader) if hasattr(train_loader, "__len__") else None
        )

        self._call_callbacks("on_fit_start", self)
        self._call_callbacks("on_train_start", self)

        for epoch in range(self.current_epoch, self.max_epochs):
            self.current_epoch = epoch
            self._train_epoch(train_loader)

            if (
                val_loader is not None
                and (self.current_epoch + 1) % self.check_val_every_n_epoch == 0
            ):
                self.validate(val_loader)

            if self.should_stop:
                break

        self._call_callbacks("on_train_end", self)
        self._call_callbacks("on_fit_end", self)

    def _train_epoch(self, train_loader):
        self.model.train()

        if hasattr(self.model, "on_train_epoch_start"):
            self.model.on_train_epoch_start()
        self._call_callbacks("on_train_epoch_start", self)

        for batch_idx, batch in enumerate(train_loader):
            batch = self._move_batch_to_device(batch)

            if hasattr(self.model, "on_train_batch_start"):
                self.model.on_train_batch_start(batch, batch_idx)
            self._call_callbacks("on_train_batch_start", self, batch, batch_idx)

            should_log = (batch_idx + 1) % self.log_every_n_steps == 0 or (
                batch_idx + 1
            ) == self.num_training_batches
            record_router_gradients = (
                self.routing_diagnostics is not None
                and batch_idx + 1 == self.num_training_batches
                and (self.current_epoch + 1) % self.check_val_every_n_epoch == 0
            )
            outputs = self._training_step(
                batch,
                record_gap_loss=should_log and self.routing_diagnostics is not None,
                record_router_gradients=record_router_gradients,
            )
            loss = outputs["loss"]

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()

            routing = outputs.get("routing")
            if routing and should_log:
                self.routing_diagnostics.train_gap_loss += outputs["routing_gap_loss"]
                router = self.model.model.router
                gradients = outputs.get("routing_gradients")
                if gradients is not None:
                    routing.update(router_gradient_metrics(gradients, self.world_size))
                routing["router_grad_norm"] = torch.nn.utils.get_total_norm(
                    [p.grad for p in router.parameters() if p.grad is not None]
                )
                names, values = zip(*routing.items())
                stats = torch.stack(values)
                if self.world_size > 1:
                    dist.all_reduce(stats, op=dist.ReduceOp.SUM)
                    stats /= self.world_size
                if self.rank == 0:
                    self.routing_diagnostics.train_metrics = dict(
                        zip(names, stats.tolist())
                    )
                    route_logs = {
                        f"moe11/train/{k}": v
                        for k, v in self.routing_diagnostics.train_metrics.items()
                    }
                    for label, counts in (
                        ("primary", router.primary_counts),
                        ("probe", router.probe_counts),
                    ):
                        route_logs.update(
                            {
                                f"moe11/{label}_count/{i:02d}": n
                                for i, n in enumerate(counts.tolist())
                            }
                        )
                    self._log_metrics(route_logs, step=self.global_step + 1)

            if self.gradient_clip_val is not None and self.gradient_clip_val > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.gradient_clip_val
                )

            self.optimizer.step()

            # Step OneCycleLR-style schedulers every optimizer step.
            for sch in self._schedulers:
                if is_one_cycle(sch):
                    sch.step()

            self.global_step += 1

            # Store the raw loss tensor (GPU).  Only convert to float
            # when logging is due or when a callback needs the scalar.
            self.callback_metrics["train_loss"] = outputs["train_loss"].detach()

            if should_log:
                # Transfer both scalars together to avoid a separate GPU sync
                # for lambda when logging the loss.
                train_loss, current_lambda = torch.stack(
                    (
                        self.callback_metrics["train_loss"],
                        self.model.current_lambda.mean(),
                    )
                ).tolist()
                self.callback_metrics["train_loss"] = train_loss
                self.callback_metrics["lr"] = sum(
                    group["lr"] for group in self.optimizer.param_groups
                ) / len(self.optimizer.param_groups)
                self.callback_metrics["lambda"] = current_lambda
                if self.routing_diagnostics is not None:
                    self.routing_diagnostics.train_metrics.update(
                        step=self.global_step,
                        learning_rate=self.callback_metrics["lr"],
                        lambda_mean=current_lambda,
                    )
                self._log_metrics(
                    {
                        key: self.callback_metrics[key]
                        for key in ("train_loss", "lr", "lambda")
                    },
                    step=self.global_step,
                )

            self._call_callbacks("on_train_batch_end", self, batch, batch_idx, outputs)

        # Compute and log epoch-level training loss before the model resets it.
        train_loss_epoch = self.model.loss_metrics["train_loss_epoch"].compute().item()
        self.callback_metrics["train_loss_epoch"] = train_loss_epoch
        self._log_metrics(
            {"train_loss_epoch": train_loss_epoch, "epoch": self.current_epoch},
            step=self.global_step,
        )

        if hasattr(self.model, "on_train_epoch_end"):
            self.model.on_train_epoch_end()
        self._call_callbacks("on_train_epoch_end", self)

        # Step epoch-interval schedulers (e.g. StepLR) once per epoch.
        for sch in self._schedulers:
            if not is_one_cycle(sch):
                sch.step()

    # ------------------------------------------------------------------
    # Validation loop
    # ------------------------------------------------------------------
    def finish_routing_diagnostics(self, val_loader=None):
        routing = self.routing_diagnostics
        if routing is None:
            return
        if val_loader is not None and (
            routing.latest is None or routing.latest[0] != self.global_step
        ):
            self.validate(val_loader, max_batches=8, routing_scope="final_sample")
        routing.finish(self.current_epoch + 1, self.global_step)

    def validate(self, val_loader, *, max_batches=None, routing_scope="scheduled"):
        if val_loader is None:
            return

        self.num_val_batches = (
            len(val_loader) if hasattr(val_loader, "__len__") else None
        )

        if max_batches is not None:
            self.num_val_batches = (
                min(self.num_val_batches, max_batches)
                if self.num_val_batches is not None
                else max_batches
            )
            val_loader = islice(val_loader, max_batches)
        routing = self.routing_diagnostics
        if routing is not None:
            routing.start_validation()

        self._call_callbacks("on_validation_start", self)
        self.model.eval()

        if hasattr(self.model, "on_validation_epoch_start"):
            self.model.on_validation_epoch_start()
        self._call_callbacks("on_validation_epoch_start", self)

        total_val_loss = None
        num_val_batches = 0
        in_flight = deque()
        route_sums = {}
        route_counts = {}

        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                batch = self._move_batch_to_device(batch)

                self._call_callbacks(
                    "on_validation_batch_start", self, batch, batch_idx
                )

                outputs = self.model.val_step(
                    batch, self.current_epoch, self.global_step
                )
                # Accumulate on the device: a per-batch float() would force a
                # GPU-to-CPU sync in every iteration.
                val_loss = outputs["val_loss"]
                if not torch.is_tensor(val_loss):
                    val_loss = torch.tensor(val_loss, device=self.device)
                total_val_loss = (
                    val_loss if total_val_loss is None else (total_val_loss + val_loss)
                )
                num_val_batches += 1
                if routing is not None:
                    routing.observe_validation(
                        outputs["routing_traffic"],
                        outputs["routing_gap_loss"],
                        outputs.get("margin_probability_histogram"),
                    )
                for key, value in outputs.get("routing", {}).items():
                    route_sums[key] = route_sums.get(key, 0) + value
                    route_counts[key] = route_counts.get(key, 0) + 1

                self._call_callbacks(
                    "on_validation_batch_end", self, batch, batch_idx, outputs
                )

                if self.device.type == "cuda":
                    done = torch.cuda.Event()
                    done.record(torch.cuda.current_stream(self.device))
                    in_flight.append(done)
                    if len(in_flight) > 2:
                        in_flight.popleft().synchronize()

        if total_val_loss is None or num_val_batches == 0:
            mean_val_loss = float("nan")
        else:
            mean_val_loss = (total_val_loss / num_val_batches).item()

        if self.world_size > 1:
            mean_tensor = torch.tensor(mean_val_loss, device=self.device)
            dist.all_reduce(mean_tensor, op=dist.ReduceOp.SUM)
            mean_tensor /= self.world_size
            mean_val_loss = mean_tensor.item()

        route_metrics = {}
        if route_sums:
            keys = sorted(route_sums)
            sums = torch.stack([route_sums[k] for k in keys])
            if self.world_size > 1:
                dist.all_reduce(sums, op=dist.ReduceOp.SUM)
                sums /= self.world_size
            route_metrics = {
                k: value / route_counts[k] for k, value in zip(keys, sums.tolist())
            }
            self._log_metrics(
                {f"moe11/val/{k}": v for k, v in route_metrics.items()},
                step=self.global_step,
            )
        if routing is not None:
            routing.end_validation(
                self.current_epoch + 1, self.global_step, routing_scope, route_metrics
            )

        self.callback_metrics["val_loss_epoch"] = mean_val_loss
        self._log_metrics(
            {"val_loss_epoch": mean_val_loss, "epoch": self.current_epoch},
            step=self.global_step,
        )

        if hasattr(self.model, "on_validation_epoch_end"):
            self.model.on_validation_epoch_end()
        self._call_callbacks("on_validation_epoch_end", self)
        self._call_callbacks("on_validation_end", self)

        return {"val_loss_epoch": mean_val_loss}
