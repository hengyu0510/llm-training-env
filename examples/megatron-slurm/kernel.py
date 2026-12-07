"""Validate the Megatron tensor-parallel reduction used by the example model."""
import json
from pathlib import Path

def validate(context):
    import torch
    import torch.distributed as dist
    from megatron.core import parallel_state as ps
    from megatron.core.tensor_parallel.mappings import reduce_from_tensor_model_parallel_region

    config=context["config"]
    lock=json.loads(Path(config["heavy_deps_lock_path"]).read_text())
    row=next(p for p in lock["packages"] if p["package_name"]=="megatron-core")
    if set(row["required_ops"])!={"tp-reduce-matmul"}:
        raise ValueError("this example probe covers the tp-reduce-matmul op")
    target=config["parallelism_config"]["tensor_parallel_size"]
    tp=min(target,dist.get_world_size())
    if dist.get_world_size()%tp:
        raise ValueError("invalid tensor-parallel probe group")
    ps.initialize_model_parallel(tensor_model_parallel_size=tp)
    try:
        x=torch.ones(4,8,device="cuda",requires_grad=True)
        weight=torch.ones(8,4,device="cuda",requires_grad=True)
        y=reduce_from_tensor_model_parallel_region(x @ weight)
        torch.testing.assert_close(y,torch.full_like(y,8*tp))
        y.sum().backward()
        torch.testing.assert_close(weight.grad,torch.full_like(weight,4))
        torch.testing.assert_close(x.grad,torch.full_like(x,4))
        return True
    finally:
        ps.destroy_model_parallel()

