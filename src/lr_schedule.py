"""Deterministic 1-based optimizer-update learning-rate schedules.

The factor is applied before the corresponding optimizer.step(), including the
first update. These helpers never construct tensors or consume random numbers.
"""

import math


def validate_schedule_parameters(lr_scheduler="none", warmup_ratio=.03, min_lr_ratio=.01):
    if not isinstance(lr_scheduler, str) or lr_scheduler not in {"none", "warmup_cosine"}:
        raise ValueError("lr_scheduler must be 'none' or 'warmup_cosine'")
    for name, value in (("warmup_ratio", warmup_ratio), ("min_lr_ratio", min_lr_ratio)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
    if not 0 <= warmup_ratio < 1:
        raise ValueError("warmup_ratio must satisfy 0 <= ratio < 1")
    if not 0 <= min_lr_ratio <= 1:
        raise ValueError("min_lr_ratio must satisfy 0 <= ratio <= 1")
    return {"lr_scheduler": lr_scheduler, "warmup_ratio": float(warmup_ratio),
            "min_lr_ratio": float(min_lr_ratio)}


def compute_warmup_steps(total_steps, warmup_ratio):
    if not isinstance(total_steps, int) or isinstance(total_steps, bool) or total_steps < 1:
        raise ValueError("total_steps must be a positive integer")
    validate_schedule_parameters(warmup_ratio=warmup_ratio)
    return math.ceil(total_steps * warmup_ratio)


def learning_rate_factor(step, total_steps, lr_scheduler="none", warmup_ratio=.03,
                         min_lr_ratio=.01):
    """Return the actual LR multiplier for update ``step`` in 1..total_steps.

    Let W=ceil(total_steps*warmup_ratio) and r=min_lr_ratio. During warmup the
    multiplier is step/W. After warmup it is
    r + (1-r)/2 * (1 + cos(pi*(step-W)/(total_steps-W))).
    A one-update budget cannot both warm up and decay, so that case is rejected
    when warmup would consume the entire scheduled budget.
    """
    validate_schedule_parameters(lr_scheduler, warmup_ratio, min_lr_ratio)
    warmup_steps = compute_warmup_steps(total_steps, warmup_ratio)
    if not isinstance(step, int) or isinstance(step, bool) or not 1 <= step <= total_steps:
        raise ValueError("step must be an integer in 1..total_steps")
    if lr_scheduler == "none":
        return 1.0
    if warmup_steps >= total_steps:
        raise ValueError("warmup must leave at least one cosine-decay update")
    if step <= warmup_steps:
        return step / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return min_lr_ratio + (1 - min_lr_ratio) * .5 * (1 + math.cos(math.pi * progress))


def set_optimizer_learning_rates(optimizer, peak_lrs, factor):
    """Set each group from its fixed peak, avoiding recursive LR compounding."""
    if len(optimizer.param_groups) != len(peak_lrs):
        raise ValueError("Peak learning rates must match optimizer groups")
    if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not math.isfinite(factor) or factor < 0:
        raise ValueError("Learning-rate factor must be finite and nonnegative")
    rates = []
    for group, peak in zip(optimizer.param_groups, peak_lrs):
        if isinstance(peak, bool) or not isinstance(peak, (int, float)) or not math.isfinite(peak) or peak <= 0:
            raise ValueError("Peak learning rates must be positive and finite")
        group["lr"] = float(peak * factor)
        rates.append(group["lr"])
    return rates
