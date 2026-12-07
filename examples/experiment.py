#!/usr/bin/env python3
"""The four example projects' actual synthetic training entrypoint and L5 hook."""
import datetime as dt
import json
import os
from pathlib import Path
import sys

SCRIPTS=Path(__file__).resolve().parents[1]/"scripts"
sys.path.insert(0,str(SCRIPTS))

def pipeline(ctx,path):
    """Small two-stage Megatron-Core experiment, one microbatch in flight at a time."""
    import torch
    import torch.distributed as dist
    from megatron.core import parallel_state as ps
    from megatron.core.tensor_parallel.mappings import reduce_from_tensor_model_parallel_region

    c=ctx["config"]
    p=c["parallelism_config"]
    tp,pp=p["tensor_parallel_size"],p["pipeline_parallel_size"]
    if pp!=2 or 8%tp: raise ValueError("example requires PP=2 and TP dividing 8")
    ps.initialize_model_parallel(tensor_model_parallel_size=tp,pipeline_model_parallel_size=pp)
    try:
        stage=ps.get_pipeline_model_parallel_rank()
        shard=ps.get_tensor_model_parallel_rank()
        dp_group=ps.get_data_parallel_group()
        width=8//tp
        torch.manual_seed(c["seed"]+shard+stage*tp)
        layer=torch.nn.Linear(width,8,bias=False,device="cuda")
        opt=torch.optim.AdamW(layer.parameters(),lr=0.001)
        def update():
            opt.zero_grad()
            for micro in (1,2):
                x=torch.full((4,8),float(micro+ps.get_data_parallel_rank())/8,device="cuda")
                if stage:
                    dist.recv(x,src=ps.get_pipeline_model_parallel_prev_rank())
                x.requires_grad_()
                y=layer(x[:,shard*width:(shard+1)*width].contiguous())
                y=reduce_from_tensor_model_parallel_region(y)
                if stage:
                    loss=y.square().mean()/2
                    if not torch.isfinite(loss):raise RuntimeError("nonfinite pipeline loss")
                    loss.backward()
                    dist.all_reduce(x.grad,group=ps.get_tensor_model_parallel_group())
                    dist.send(x.grad.contiguous(),dst=ps.get_pipeline_model_parallel_prev_rank())
                else:
                    dist.send(y.detach().contiguous(),dst=ps.get_pipeline_model_parallel_next_rank())
                    grad=torch.empty_like(y)
                    dist.recv(grad,src=ps.get_pipeline_model_parallel_next_rank())
                    y.backward(grad)
            dist.all_reduce(layer.weight.grad,group=dp_group)
            layer.weight.grad.div_(dist.get_world_size(dp_group))
            if not torch.isfinite(layer.weight.grad).all():raise RuntimeError("nonfinite shard gradient")
            opt.step()
        update()
        ckpt=path/f"shard-{ctx['rank']}.pt"
        torch.save({"model":layer.state_dict(),"optimizer":opt.state_dict()},ckpt)
        dist.barrier()
        update()
        expected=layer.weight.detach().clone()
        state=torch.load(ckpt,weights_only=True)
        layer.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        update()
        torch.testing.assert_close(layer.weight,expected)
    finally:ps.destroy_model_parallel()

def validate(ctx):
    import torch
    import torch.distributed as dist
    from framework_probe import validate as framework
    from smoke_train import ddp_train
    c=ctx["config"];root=Path(ctx["checkpoint_dir"])
    # The same hook can run once for L4 integration and again at L5 target scale.
    token=[None]
    if ctx["rank"]==0:
        import tempfile
        token[0]=tempfile.mkdtemp(prefix="example-",dir=root)
    dist.broadcast_object_list(token,src=0)
    path=Path(token[0])
    if c["optimizer_config"]!={"name":"AdamW"}:raise ValueError("this example trains with AdamW")
    torch.manual_seed(c["seed"])
    if c["parallel_framework"]=="megatron":pipeline(ctx,path)
    elif c["parallel_framework"]=="native":ddp_train(torch,dist,c,path)
    else:framework(c["parallel_framework"],torch,dist,c,path)
    return True

def main():
    import torch
    import torch.distributed as dist
    from smoke_train import scratch_dir
    cfg=json.loads(Path(os.environ["LLM_RESOLVED_CONFIG"]).read_text())["config"]
    local=int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(0 if torch.cuda.device_count()==1 else local)
    dist.init_process_group("nccl",timeout=dt.timedelta(seconds=cfg["collective_timeout_seconds"]))
    try:validate(dict(config=cfg,rank=dist.get_rank(),local_rank=local,world_size=dist.get_world_size(),checkpoint_dir=str(scratch_dir(dist,cfg))))
    finally:dist.destroy_process_group()

if __name__=="__main__":main()

