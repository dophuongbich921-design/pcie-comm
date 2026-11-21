"""Shared collective tuning samples and SUM checks; not runtime coordination."""

import torch


TUNING_DATA_VERSION = "normal-float-v1"


def floating_initializer(shapes, dtype, device):
    """Use signed fractional data for both verification and timing.

    Generate in FP32 before conversion so BF16 samples are not drawn from the
    restricted support of a low-precision random-number generator. Codec speed
    depends on data; these normal samples are a synthetic workload, not a
    promise about compression ratios in a model.
    """
    return torch.randn(shapes, dtype=torch.float32, device=device).to(dtype)


def reduction_matches(out, reference, absolute_sum, world_size):
    """Check a low-precision SUM against an FP32 reference, on the device.

    Each path contains at most world_size - 1 rounded additions. The standard
    gamma_n bound scales with sum(abs(inputs)), so cancellation near zero does
    not reject a valid reduction just because relative error is large. Include
    FP32 reference roundoff as well. NaN/Inf and unwritten outputs always fail.
    This comparison belongs outside all timed events and captured graphs.
    """
    unit = torch.finfo(out.dtype).eps / 2
    steps = max(1, world_size - 1)
    gamma = steps * unit / (1 - steps * unit)
    reference_error = world_size * torch.finfo(torch.float32).eps
    tolerance = (gamma + reference_error) * absolute_sum
    return (
        torch.isfinite(out)
        & torch.isfinite(reference)
        & ((out.float() - reference).abs() <= tolerance)
    ).all()
