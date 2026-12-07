"""CPU admission for the checkpoint's training-time hard-prefix RTC profile."""

from numbers import Integral

import torch

RTC_MAX_DELAY = 8


def validate_rtc_prefix(prefix, delay, *, enabled: bool, action_horizon: int = 32, max_delay: int = RTC_MAX_DELAY):
    """Own a finite physical/normalized [1,d,26] prefix; never clamp actions.

    The API rejects out-of-envelope delays. Wire adapters may explicitly clamp
    a client's requested delay and report that effective delay in the reply.
    """
    if isinstance(delay, bool) or not isinstance(delay, Integral):
        raise ValueError("inference_delay must be an integer in [0,8]")
    delay = int(delay)
    if not 0 <= delay <= max_delay:
        raise ValueError(f"inference_delay must be in [0,{max_delay}] for this checkpoint")
    if not enabled and (delay or prefix is not None):
        raise ValueError("RTC requires a policy created with rtc_enabled=True")
    if prefix is None:
        if delay:
            raise ValueError("positive inference_delay requires rtc_prefix_actions")
        return None, 0
    try:
        value = torch.as_tensor(prefix, dtype=torch.float32)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError("rtc_prefix_actions must be a finite CPU tensor") from exc
    if value.device.type != "cpu":
        raise ValueError("rtc_prefix_actions must be on CPU")
    if value.ndim == 2:
        value = value.unsqueeze(0)
    if (value.ndim != 3 or value.shape[0] != 1 or value.shape[2] != 26
            or not delay <= value.shape[1] <= action_horizon):
        raise ValueError("rtc_prefix_actions requires [N,26] or [1,N,26], delay <= N <= checkpoint horizon")
    if not bool(torch.isfinite(value).all()):
        raise ValueError("rtc_prefix_actions must contain only finite values")
    if delay == 0:
        return None, 0
    return value[:, :delay].detach().contiguous().clone(), delay


def normalize_rtc_prefix(prefix, minimum, delta):
    """Match Harrix: extrapolate outside the normalizer range without clipping."""
    if not bool(torch.isfinite(delta).all()) or not bool((delta > 0).all()):
        raise ValueError("RTC action normalizer delta must be finite and positive")
    minimum = minimum.reshape(1, -1, 26)[:, :prefix.shape[1]]
    delta = delta.reshape(1, -1, 26)[:, :prefix.shape[1]]
    result = 2.0 * (prefix - minimum) / delta - 1.0
    if not bool(torch.isfinite(result.half()).all()):
        raise ValueError("RTC normalized prefix is not finite after FP16 conversion")
    return result.contiguous()
