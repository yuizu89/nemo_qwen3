from __future__ import annotations
from typing import Optional
from lightning.pytorch.callbacks import Callback
from transformer_engine.pytorch import Linear, fp8_autocast
from transformer_engine.common.recipe import DelayedScaling, Format

DEFAULT_RECIPE = DelayedScaling(
    margin=0, amax_history_len=16, amax_compute_algo="max", fp8_format=Format.HYBRID
)

def _is_moe_path(module_name: str) -> bool:
    s = module_name.lower()
    return ("moe" in s or "expert" in s) and ("router" not in s)

def enable_moe_only_fp8(model, recipe: Optional[DelayedScaling] = None, verbose_rank0: bool = True):
    recipe = recipe or DEFAULT_RECIPE
    patched = []

    def pre_hook(mod, _in):
        mod._fp8_cm = fp8_autocast(enabled=True, recipe=recipe)
        mod._fp8_cm.__enter__()

    def post_hook(mod, _in, _out):
        if getattr(mod, "_fp8_cm", None) is not None:
            mod._fp8_cm.__exit__(None, None, None)
            mod._fp8_cm = None

    for name, module in model.named_modules():
        if isinstance(module, Linear) and _is_moe_path(name):
            # 重複登録ガード
            if getattr(module, "_moe_fp8_hooked", False):
                continue
            module.register_forward_pre_hook(pre_hook, with_kwargs=False)
            module.register_forward_hook(post_hook, with_kwargs=False)
            module._moe_fp8_hooked = True
            patched.append(name)

    try:
        import torch.distributed as dist
        is_rank0 = (not dist.is_available()) or (not dist.is_initialized()) or (dist.get_rank() == 0)
    except Exception:
        is_rank0 = True

    if verbose_rank0 and is_rank0:
        print(f"[MoE-FP8] Patched TE.Linear count = {len(patched)}")
        for n in patched[:32]:
            print(f"[MoE-FP8] -> {n}")
        if len(patched) > 32:
            print(f"[MoE-FP8] ... ({len(patched) - 32} more)")

class ApplyMoEFP8Callback(Callback):
    def on_fit_start(self, trainer, pl_module):
        enable_moe_only_fp8(pl_module, recipe=DEFAULT_RECIPE, verbose_rank0=True)
        print("[MoE-FP8] enabled only for MoE TE.Linear; rest stays BF16.")
