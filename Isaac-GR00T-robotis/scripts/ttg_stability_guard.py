"""Check gradients before clipping; never silently zero an overflowing gradient set."""

import torch


class StabilityError(RuntimeError):
    pass


def clip_checked(named_parameters, max_norm=1.0, max_raw_norm=100.0):
    items = [(n, p) for n, p in named_parameters if p.grad is not None]
    if not items:
        raise StabilityError("No gradients")
    grads = [p.grad for _, p in items]
    norms = torch.stack(torch._foreach_norm(grads, 2))
    total = torch.linalg.vector_norm(norms)
    touch = torch.tensor(
        [i for i, (n, _) in enumerate(items) if "tactile_encoder." in n], device=norms.device
    )
    if touch.numel() == 0:
        raise StabilityError("Tactile encoder is disconnected from loss")
    raw_touch = torch.linalg.vector_norm(norms[touch])
    total_value = float(total)
    if not torch.isfinite(total) or total_value > max_raw_norm:
        ranked = sorted(
            zip([n for n, _ in items], norms.detach().float().cpu().tolist()),
            key=lambda pair: pair[1],
            reverse=True,
        )[:8]
        raise StabilityError(
            f"Unsafe pre-clip global norm={total_value}, top parameter norms={ranked}"
        )
    factor = (max_norm / (total + 1e-6)).clamp(max=1.0)
    torch._foreach_mul_(grads, factor)
    post_touch = float(raw_touch * factor)
    if float(raw_touch) > 0 and not post_touch > 0:
        raise StabilityError("Clipping erased tactile gradients")
    return total, {
        "gradient/global_raw_norm": total_value,
        "tactile/raw_gradient_norm": float(raw_touch),
        "tactile/post_clip_gradient_norm": post_touch,
        "gradient/clip_factor": float(factor),
    }
