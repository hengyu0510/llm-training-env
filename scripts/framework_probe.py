"""Small framework-specific exercises executed in the active NCCL process group."""


def validate(name, torch, dist, cfg, path):
    if name == "deepspeed":
        import deepspeed
        pc = cfg.get("parallelism_config") or {}
        stage = pc.get("zero_stage")
        if stage not in [0, 1, 2, 3]:
            raise ValueError("set parallelism_config.zero_stage for DeepSpeed")
        def engine():
            model = torch.nn.Linear(8, 4).cuda()
            optimizer = torch.optim.AdamW(model.parameters())
            settings = dict(train_micro_batch_size_per_gpu=2, gradient_accumulation_steps=2,
                            zero_allow_untested_optimizer=True, zero_optimization={"stage": stage})
            if cfg.get("precision") in ("bf16", "fp16"):
                settings[cfg["precision"]] = {"enabled": True}
            return deepspeed.initialize(model=model, optimizer=optimizer, config=settings,
                                        dist_init_required=False)[0]
        def advance(e):
            before = e.global_steps
            for _ in range(2):
                x = torch.ones(2, 8, device=e.device, dtype=e.module.weight.dtype)
                loss = e(x).float().square().mean()
                if not torch.isfinite(loss).item():
                    raise RuntimeError("nonfinite DeepSpeed loss")
                e.backward(loss)
                e.step()
            if e.global_steps != before + 1:
                raise RuntimeError("DeepSpeed optimizer did not advance")
        e = engine()
        advance(e)
        e.save_checkpoint(str(path), tag="zero", client_state={"smoke_step": 1})
        advance(e)
        def prediction(engine):
            with torch.no_grad():
                x=torch.ones(2,8,device=engine.device,dtype=engine.module.weight.dtype)
                return engine(x).float().detach().clone()
        reference=prediction(e)
        del e
        restored = engine()
        source, state = restored.load_checkpoint(str(path), tag="zero")
        if not source or state.get("smoke_step") != 1 or restored.global_steps != 1:
            raise RuntimeError("ZeRO state or optimizer step did not restore")
        advance(restored)
        torch.testing.assert_close(prediction(restored),reference)
    elif name in {"fsdp", "fsdp2"}:
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
        def fresh():
            model = torch.nn.Linear(8, 4).cuda()
            if name == "fsdp2":
                from torch.distributed.fsdp import fully_shard
                fully_shard(model)
            else:
                from torch.distributed.fsdp import FullyShardedDataParallel
                model = FullyShardedDataParallel(model, device_id=torch.cuda.current_device())
            return model, torch.optim.AdamW(model.parameters())
        def advance(model, opt):
            opt.zero_grad()
            loss = model(torch.ones(2, 8, device="cuda")).float().square().mean()
            if not torch.isfinite(loss).item():
                raise RuntimeError("nonfinite FSDP loss")
            loss.backward()
            opt.step()
        m, o = fresh()
        advance(m, o)
        model, opt = get_state_dict(m, o)
        dcp.save({"model": model, "optimizer": opt}, checkpoint_id=path/"fsdp")
        advance(m,o)
        def prediction(model):
            with torch.no_grad():
                return model(torch.ones(2,8,device="cuda")).detach().clone()
        reference=prediction(m)
        m, o = fresh()
        # Materialize optimizer state tensors before a DCP in-place load.
        advance(m, o)
        model, opt = get_state_dict(m, o)
        dcp.load({"model": model, "optimizer": opt}, checkpoint_id=path/"fsdp")
        set_state_dict(m, o, model_state_dict=model, optim_state_dict=opt)
        advance(m, o)
        torch.testing.assert_close(prediction(m),reference)
    else:
        from megatron.core import parallel_state as ps
        from megatron.core.tensor_parallel.mappings import reduce_from_tensor_model_parallel_region
        pc = cfg.get("parallelism_config") or {}
        tp, pp = (int(pc.get(k, 1)) for k in ("tensor_parallel_size","pipeline_parallel_size"))
        if tp < 1 or pp < 1 or dist.get_world_size() % (tp * pp):
            raise ValueError("world size must be divisible by TP * PP; allocate a representative L4 group")
        ps.initialize_model_parallel(tensor_model_parallel_size=tp, pipeline_model_parallel_size=pp)
        try:
            x = torch.ones(4, device="cuda", requires_grad=True)
            y = reduce_from_tensor_model_parallel_region(x)
            if not (y == tp).all().item():
                raise RuntimeError("Megatron tensor-parallel reduction failed")
            y.sum().backward()
        finally:
            ps.destroy_model_parallel()
        if not cfg.get("framework_probe"):
            raise ValueError("Megatron requires a project framework_probe for model schedule, optimizer and checkpoint")
