"""The averaged weights that training with --ema-decay keeps next to the trained ones."""

EMA_KEY = "ema"


def use_ema_weights(checkpoint: dict) -> None:
    """Replace the trained weights of a checkpoint by their exponential moving average."""
    ema = checkpoint.get(EMA_KEY)
    if ema is None:
        raise ValueError(
            "The checkpoint has no averaged weights: it was trained without --ema-decay."
        )
    weights = ema["weights"]
    state_dict = checkpoint["state_dict"]
    unknown = weights.keys() - state_dict.keys()
    if unknown:
        raise ValueError(f"Averaged weights of unknown parameters: {sorted(unknown)}")
    state_dict.update(weights)
