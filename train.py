from __future__ import annotations
import argparse
from typing import Optional
import torch
import nemo_run as run

from nemo.collections.llm.api import pretrain
from nemo.collections.llm.gpt.data.mock import MockDataModule
from nemo.collections.llm.recipes.qwen3 import qwen3_model, qwen3_trainer
from nemo.collections.llm.recipes.log.default import default_log, tensorboard_logger
from nemo.collections.llm.recipes.optim.adam import distributed_fused_adam_with_cosine_annealing
from nemo.utils.exp_manager import TimingCallback

from nemo.collections.llm.recipes.precision.mixed_precision import bf16_with_fp8_mixed
from nemo.lightning.pytorch.callbacks.flops_callback import FLOPsMeasurementCallback

# ---- small utils ----
def bf16_supported() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8  # Ampere+

def build_model(version: str) -> run.Config:
    return qwen3_model(version=version)

from types import SimpleNamespace
def _qwen3_dense_defaults(cfg):
    attention_heads = getattr(cfg, "attention_heads", None) or getattr(cfg, "num_attention_heads")
    query_groups = getattr(cfg, "query_groups", None) or getattr(cfg, "num_query_groups", None) or attention_heads
    moe_ffn_hidden_size = getattr(cfg, "moe_ffn_hidden_size", None) or getattr(cfg, "ffn_hidden_size")
    moe_router_topk = 1 if getattr(cfg, "num_moe_experts", None) in (None, 0) else getattr(cfg, "moe_router_topk", 1)
    base = vars(cfg).copy()
    base.update(
        attention_heads=attention_heads,
        query_groups=query_groups,
        moe_ffn_hidden_size=moe_ffn_hidden_size,
        moe_router_topk=moe_router_topk,
    )
    return SimpleNamespace(**base)

# ---- main recipe builder ----
def configure_recipe(
    *,
    # General
    dir: Optional[str],
    name: str,
    model_version: str,
    # Parallelism / Trainer
    tensor_parallelism: int,
    pipeline_parallelism: int,
    pipeline_parallelism_type: Optional[str],
    virtual_pipeline_parallelism: Optional[int],
    context_parallelism: int,
    sequence_parallelism: bool,
    num_nodes: int,
    num_gpus_per_node: int,
    max_steps: int,
    precision: str,
    # FP8
    global_fp8: bool,
    moe_fp8_hybrid: bool,
    # Logging / eval
    accumulate_grad_batches: int,
    gradient_clip_val: float,
    limit_test_batches: int,
    limit_val_batches: int,
    log_every_n_steps: int,
    val_check_interval: int,
    # Data
    global_batch_size: int,
    micro_batch_size: int,
    seq_length: int,
    # Optimizer
    warmup_steps: int,
    constant_steps: int,
    min_lr: float,
    max_lr: float,
    # Entry fn
    fn,
    # (optional) resiliency: keep the inlet to avoid TypeError later
    use_resiliency: bool = False,
) -> run.Partial:

    if precision == "auto":
        precision = "bf16-mixed" if bf16_supported() else "16-mixed"

    model = build_model(model_version)
    model_cfg = run.Config(_qwen3_dense_defaults, cfg=model.config)

    data = run.Config(
        MockDataModule,
        seq_length=seq_length,
        global_batch_size=global_batch_size,
        micro_batch_size=micro_batch_size,
    )

    flops_callback = run.Config(
                FLOPsMeasurementCallback,
                model_config=model_cfg,      # ← 実体（→ .cfg を内部で参照）
                data_config=data,       # ← 実体（→ 属性を内部で参照）
                model_name="qwen3",  # ← Qwen3 の式で計算
    )

    callbacks = [run.Config(TimingCallback), flops_callback]

    # Global FP8 plugin
    plugins = None
    if global_fp8:
        plugins = run.Config(
            bf16_with_fp8_mixed,
            fp8="hybrid",
            fp8_margin=0,
            fp8_amax_history_len=16,
            fp8_amax_compute_algo="max",
        )
    else:
        if moe_fp8_hybrid:
            from callbacks.moe_fp8 import ApplyMoEFP8Callback
            callbacks.append(run.Config(ApplyMoEFP8Callback))

    trainer = qwen3_trainer(
        tensor_parallelism=tensor_parallelism,
        pipeline_parallelism=pipeline_parallelism,
        pipeline_parallelism_type=pipeline_parallelism_type,
        virtual_pipeline_parallelism=virtual_pipeline_parallelism,
        context_parallelism=context_parallelism,
        sequence_parallelism=sequence_parallelism,
        num_nodes=num_nodes,
        num_gpus_per_node=num_gpus_per_node,
        max_steps=max_steps,
        precision=precision,
        accumulate_grad_batches=accumulate_grad_batches,
        limit_test_batches=limit_test_batches,
        limit_val_batches=limit_val_batches,
        log_every_n_steps=log_every_n_steps,
        val_check_interval=val_check_interval,
        callbacks=callbacks,
        plugins=plugins,
    )

    log = default_log(dir=dir, name=name, tensorboard_logger=tensorboard_logger(name=name))

    optim = distributed_fused_adam_with_cosine_annealing(
        precision=precision,
        warmup_steps=warmup_steps,
        constant_steps=constant_steps,
        min_lr=min_lr,
        max_lr=max_lr,
        clip_grad=gradient_clip_val,
    )

    return run.Partial(fn, model=model, trainer=trainer, data=data, log=log, optim=optim)

# ---- CLI / entry ----
def parse_args():
    p = argparse.ArgumentParser()
    # General
    p.add_argument("--dir", type=str, default="./nemo_experiments")
    p.add_argument("--name", type=str, default="default")
    p.add_argument("--model-version", dest="model_version", type=str, default="qwen3_600m")
    # Trainer
    p.add_argument("--tensor-parallelism", type=int, default=1)
    p.add_argument("--pipeline-parallelism", type=int, default=1)
    p.add_argument("--pipeline-parallelism-type", type=str, default=None)
    p.add_argument("--virtual-pipeline-parallelism", type=int, default=None)
    p.add_argument("--context-parallelism", type=int, default=1)
    p.add_argument("--sequence-parallelism", action="store_true", default=False)
    p.add_argument("--num-nodes", type=int, default=1)
    p.add_argument("--num-gpus-per-node", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=50)
    p.add_argument("--precision", type=str, default="auto", choices=["auto", "bf16-mixed", "16-mixed", "32-true"])
    # FP8
    p.add_argument("--global-fp8", dest="global_fp8", action="store_true", default=False,
                   help="Enable global FP8(HYBRID) via plugins=bf16_with_fp8_mixed(...)")
    p.add_argument("--moe-fp8-hybrid", dest="moe_fp8_hybrid", action="store_true", default=False,
                   help="Enable FP8(HYBRID) only for MoE TE.Linear via hooks (ignored if --global-fp8)")
    # Logging / eval
    p.add_argument("--accumulate-grad-batches", type=int, default=1)
    p.add_argument("--gradient-clip-val", type=float, default=1.0)
    p.add_argument("--limit-test-batches", type=int, default=2)
    p.add_argument("--limit-val-batches", type=int, default=2)
    p.add_argument("--log-every-n-steps", type=int, default=5)
    p.add_argument("--val-check-interval", type=int, default=20)
    # Data
    p.add_argument("--global-batch-size", type=int, default=32)
    p.add_argument("--micro-batch-size", type=int, default=2)
    p.add_argument("--seq-length", type=int, default=1024)
    # Optimizer
    p.add_argument("--warmup-steps", type=int, default=10)
    p.add_argument("--constant-steps", type=int, default=0)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--max-lr", type=float, default=3e-4)
    # (optional) Resiliency inlet
    p.add_argument("--use-resiliency", action="store_true", default=False)
    return p.parse_args()

def main():
    args = parse_args()
    recipe = configure_recipe(
        dir=args.dir,
        name=args.name,
        model_version=args.model_version,
        tensor_parallelism=args.tensor_parallelism,
        pipeline_parallelism=args.pipeline_parallelism,
        pipeline_parallelism_type=args.pipeline_parallelism_type,
        virtual_pipeline_parallelism=args.virtual_pipeline_parallelism,
        context_parallelism=args.context_parallelism,
        sequence_parallelism=args.sequence_parallelism,
        num_nodes=args.num_nodes,
        num_gpus_per_node=args.num_gpus_per_node,
        max_steps=args.max_steps,
        precision=args.precision,
        global_fp8=args.global_fp8,
        moe_fp8_hybrid=args.moe_fp8_hybrid,
        accumulate_grad_batches=args.accumulate_grad_batches,
        gradient_clip_val=args.gradient_clip_val,
        limit_test_batches=args.limit_test_batches,
        limit_val_batches=args.limit_val_batches,
        log_every_n_steps=args.log_every_n_steps,
        val_check_interval=args.val_check_interval,
        global_batch_size=args.global_batch_size,
        micro_batch_size=args.micro_batch_size,
        seq_length=args.seq_length,
        warmup_steps=args.warmup_steps,
        constant_steps=args.constant_steps,
        min_lr=args.min_lr,
        max_lr=args.max_lr,
        fn=pretrain,
        use_resiliency=args.use_resiliency,
    )
    run.run(recipe)

if __name__ == "__main__":
    main()
