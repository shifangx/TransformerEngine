### What this folder implements

- **Pluggable operator dispatch and backend selection framework** for TransformerEngine operators. It dynamically chooses among multiple implementations: a DEFAULT (FlagOS) backend, a REFERENCE (PyTorch) backend, and VENDOR backends (e.g., CUDA, Hygon, Kunlunxin, Iluvatar, Metax).
- **Unified user-facing module `TEFLModule`**: call operators as attributes or construct a `flash_attention` instance. Internally, an `OpManager` selects the best implementation by policy, with caching and fallback.
- **Plugin discovery** via entry points (`te_fl.plugin`) and an environment variable (`TE_FL_PLUGIN_MODULES`) to allow third-party extensions.
- **Policy control** (env variables or context managers) for preference order (DEFAULT/VENDOR/REFERENCE), vendor allow/deny lists, strict mode, and per-operator custom selection orders.
- **FlashAttention backends**: CUDA (native `transformer_engine_torch_nv`/FlashAttention) and a PyTorch SDPA reference backend with Context Parallelism (CP) support (masks + all-gather/reduce-scatter).


### Key principles and dispatch flow

- Users interact through `TEFLModule`. Unknown attributes are dynamically bound to `OpManager.call(op_name, ...)` after ensuring initialization and operator availability:

```1287:1312:/lustre/fs1/portfolios/coreai/projects/coreai_devtech_all/users/shifangx/1.workspace/2.Transformer_engine/TransformerEngine/transformer_engine/plugin/core/ops.py
    def __getattr__(self, name: str) -> Any:
        """
        Dynamically resolve operators through OpManager.
        """
        if name.startswith('_'):
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

        # Verify the operator exists before returning the bound call method
        try:
            self._manager.ensure_initialized()
            available_ops = self._manager.registry.list_operators()
            if name not in available_ops:
                raise AttributeError(
                    f"Operator '{name}' not found. "
                    f"Available operators: {available_ops}"
                )
        except RuntimeError as e:
            # Re-raise as AttributeError for better error messages
            raise AttributeError(
                f"Error accessing operator '{name}': {e}"
            ) from e

        # Return a bound call method for this operator
        import functools
        return functools.partial(self._manager.call, name)
```

- First-time initialization registers builtin backends (FlagOS/Reference/Vendor) and discovers plugins:

```104:116:/lustre/fs1/portfolios/coreai/projects/coreai_devtech_all/users/shifangx/1.workspace/2.Transformer_engine/TransformerEngine/transformer_engine/plugin/core/manager.py
            # Register built-in operators
            from . import builtin_ops
            builtin_ops.register_builtins(self._registry)

            # Discover and register plugin
            discover_plugin(self._registry)

            # Invalidate cache
            self._state.policy_epoch += 1
            self._dispatch_cache.clear()
```

```149:176:/lustre/fs1/portfolios/coreai/projects/coreai_devtech_all/users/shifangx/1.workspace/2.Transformer_engine/TransformerEngine/transformer_engine/plugin/core/discovery.py
def discover_plugin(registry_module: Any) -> int:
    """
    Main plugin discovery function.

    Discovers and registers plugin from:
    1. Entry points (group: 'te_fl.plugin')
    2. Environment variable modules (TE_FL_PLUGIN_MODULES)
    """
    ...
    total += discover_from_entry_points(registry_module)
    total += discover_from_env_modules(registry_module)
```

- Each backend registers many `OpImpl`s (per operator) with `op_name`, `impl_id`, `kind` (DEFAULT/REFERENCE/VENDOR), vendor name, priority, and availability checker:

```47:58:/lustre/fs1/portfolios/coreai/projects/coreai_devtech_all/users/shifangx/1.workspace/2.Transformer_engine/TransformerEngine/transformer_engine/plugin/core/backends/vendor/cuda/register_ops.py
    impls = [
        # Normalization
        OpImpl(op_name="rmsnorm_fwd", impl_id="vendor.cuda", kind=BackendImplKind.VENDOR, fn=_bind_is_available(backend.rmsnorm_fwd, is_avail), vendor="CUDA", priority=100),
        ...
        # FlashAttention class getter
        OpImpl(op_name="get_flash_attention_class", impl_id="vendor.cuda", kind=BackendImplKind.VENDOR, fn=_bind_is_available(backend.get_flash_attention_class, is_avail), vendor="CUDA", priority=100),
```

```42:51:/lustre/fs1/portfolios/coreai/projects/coreai_devtech_all/users/shifangx/1.workspace/2.Transformer_engine/TransformerEngine/transformer_engine/plugin/core/backends/reference/register_ops.py
    impls = [
        OpImpl(op_name="rmsnorm_fwd", impl_id="reference.torch", kind=BackendImplKind.REFERENCE, fn=_bind_is_available(backend.rmsnorm_fwd, is_avail), vendor=None, priority=50),
        ...
        OpImpl(op_name="get_flash_attention_class", impl_id="reference.torch", kind=BackendImplKind.REFERENCE, fn=_bind_is_available(backend.get_flash_attention_class, is_avail), vendor=None, priority=50),
```

```42:57:/lustre/fs1/portfolios/coreai/projects/coreai_devtech_all/users/shifangx/1.workspace/2.Transformer_engine/TransformerEngine/transformer_engine/plugin/core/backends/flagos/register_ops.py
    impls = [
        OpImpl(op_name="rmsnorm_fwd", impl_id="default.flagos", kind=BackendImplKind.DEFAULT, fn=_bind_is_available(backend.rmsnorm_fwd, is_avail), vendor=None, priority=150),
        ...
        OpImpl(op_name="get_flash_attention_class", impl_id="default.flagos", kind=BackendImplKind.DEFAULT, fn=_bind_is_available(backend.get_flash_attention_class, is_avail), vendor=None, priority=150),
```

- The selection policy decides the default order (by preference) and can be overridden per operator. Tokens can be broad (`flagos/vendor/reference`) or specific (`vendor:CUDA`, `impl:<id>`):

```88:96:/lustre/fs1/portfolios/coreai/projects/coreai_devtech_all/users/shifangx/1.workspace/2.Transformer_engine/TransformerEngine/transformer_engine/plugin/core/policy.py
    def get_default_order(self) -> List[str]:
        if self.prefer == PREFER_REFERENCE:
            return ["reference", "flagos", "vendor"]
        elif self.prefer == PREFER_VENDOR:
            return ["vendor", "flagos", "reference"]
        else:  # PREFER_DEFAULT
            return ["flagos", "vendor", "reference"]
```

- `OpManager.resolve()` filters candidates by vendor allow/deny, checks `is_available()`, applies order tokens and priority, caches by `(op_name, policy_fingerprint, epoch)`:

```219:233:/lustre/fs1/portfolios/coreai/projects/coreai_devtech_all/users/shifangx/1.workspace/2.Transformer_engine/TransformerEngine/transformer_engine/plugin/core/manager.py
        # Get selection order (per-op or default)
        order = policy.per_op_order_dict.get(op_name) or self._default_order(policy)

        # Select best implementation
        chosen: Optional[OpImpl] = None
        for token in order:
            matches = [c for c in candidates if match_token(c, token)]
            if not matches:
                continue

            # Sort by priority (higher first), then by impl_id for stability
            matches.sort(key=lambda x: (x.priority, x.impl_id), reverse=True)
            chosen = matches[0]
            break
```

- `call()` provides robust execution: use cached implementation; if it throws and fallback is enabled (`TE_FL_STRICT!=1`), try the remaining candidates with informative logs. FlashAttention uses `call_with_custom_impl()` to select by class object and support consistent fallback across backends.


### Backend implementation highlights

- **CUDA (VENDOR)** wraps `transformer_engine_torch_nv` with dynamic library loading and dtype/enum bridging. Availability requires CUDA + native libs; then methods forward to the native ops:

```89:111:/lustre/fs1/portfolios/coreai/projects/coreai_devtech_all/users/shifangx/1.workspace/2.Transformer_engine/TransformerEngine/transformer_engine/plugin/core/backends/vendor/cuda/cuda.py
def _check_cuda_available() -> bool:
    if not torch.cuda.is_available():
        return False
    ...
    if not _ensure_cuda_libs():
        return False
    import transformer_engine_torch_nv
    return True
```

- **REFERENCE (PyTorch)** uses PyTorch ops or Python implementations as a functional baseline; many advanced kernels are intentionally unimplemented (`NotImplementedError`) but provide a safe fallback for supported ops.

- **DEFAULT (FlagOS)** provides priority-150 implementations for key ops (e.g., RMSNorm, multi-tensor optimizers, GEMM) and points FlashAttention class to the FlagOS backend.


### Two FlashAttention implementations

- **CUDA `FlashAttentionCUDA`** lazily constructs the native FlashAttention class from TransformerEngine and delegates the forward pass:

```43:59:/lustre/fs1/portfolios/coreai/projects/coreai_devtech_all/users/shifangx/1.workspace/2.Transformer_engine/TransformerEngine/transformer_engine/plugin/core/backends/vendor/cuda/flash_attention.py
    def _ensure_native_flash_attn(self):
        ...
        from transformer_engine.pytorch.attention.dot_product_attention.backends import (
            FlashAttention as FlashAttentionNative,
        )
        self._native_flash_attn = FlashAttentionNative(**self._init_params)
```

- **PyTorch SDPA `FlashAttentionTorch`** relies on `scaled_dot_product_attention`, supports varied QKV layouts and packed/unpacked formats (`cu_seqlens`), and integrates CP-aware masks:

```239:272:/lustre/fs1/portfolios/coreai/projects/coreai_devtech_all/users/shifangx/1.workspace/2.Transformer_engine/TransformerEngine/transformer_engine/plugin/core/backends/reference/flash_attention.py
        if is_standard_4d:
            query = self._convert_layout_to_bhsd(query_layer, qkv_layout)
            key = self._convert_layout_to_bhsd(key_layer, qkv_layout)
            value = self._convert_layout_to_bhsd(value_layer, qkv_layout)
            ...
        else:
            use_packed_format = cu_seqlens_q is not None or cu_seqlens_kv is not None
            ...
            if use_packed_format:
                if cu_seqlens_q is not None:
                    query, padding_mask_q = self._unpack_tensor(query_layer, cu_seqlens_q, max_seqlen_q)
                ...
```

```296:336:/lustre/fs1/portfolios/coreai/projects/coreai_devtech_all/users/shifangx/1.workspace/2.Transformer_engine/TransformerEngine/transformer_engine/plugin/core/backends/reference/flash_attention.py
        if attn_mask_type == "causal":
            if use_cp:
                causal_mask = create_cp_causal_mask(
                    local_seq_len_q, seq_len_kv, cp_rank, query.device, query.dtype
                )
                ...
            elif window_size is None and not use_packed_format:
                is_causal = True
            else:
                causal_mask = torch.zeros(...)
                causal_mask.masked_fill_(torch.triu(...), float('-inf'))
                ...
```

```387:399:/lustre/fs1/portfolios/coreai/projects/coreai_devtech_all/users/shifangx/1.workspace/2.Transformer_engine/TransformerEngine/transformer_engine/plugin/core/backends/reference/flash_attention.py
        with self.attention_dropout_ctx():
            dropout_p = self.attention_dropout if self.training else 0.0
            output = F.scaled_dot_product_attention(
                query=query,
                key=key,
                value=value,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
                scale=self.softmax_scale,
            )
```


### CP support utilities (AllGather/ReduceScatter and masks)

- Autograd-friendly all-gather (backward via reduce-scatter) and CP-aware causal/window mask builders:

```13:25:/lustre/fs1/portfolios/coreai/projects/coreai_devtech_all/users/shifangx/1.workspace/2.Transformer_engine/TransformerEngine/transformer_engine/plugin/core/backends/fa_utils.py
class AllGatherFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_tensor, cp_group, seq_dim):
        world_size = dist.get_world_size(cp_group)
        gathered_list = [torch.empty_like(input_tensor) for _ in range(world_size)]
        dist.all_gather(gathered_list, input_tensor, group=cp_group)
        ctx.cp_group = cp_group
        ctx.world_size = world_size
        ctx.seq_dim = seq_dim
        return torch.cat(gathered_list, dim=seq_dim)
```

```91:124:/lustre/fs1/portfolios/coreai/projects/coreai_devtech_all/users/shifangx/1.workspace/2.Transformer_engine/TransformerEngine/transformer_engine/plugin/core/backends/fa_utils.py
def create_cp_causal_mask(local_seq_len_q, full_seq_len_kv, cp_rank, device, dtype):
    q_start = cp_rank * local_seq_len_q
    q_indices = torch.arange(local_seq_len_q, ...).unsqueeze(1) + q_start
    kv_indices = torch.arange(full_seq_len_kv, ...).unsqueeze(0)
    causal_mask = torch.zeros(..., dtype=dtype, device=device)
    causal_mask.masked_fill_(kv_indices > q_indices, float('-inf'))
    return causal_mask
```


### Policy and observability

- Policies come from environment variables (`TE_FL_PREFER`/`TE_FL_PREFER_VENDOR`, `TE_FL_STRICT`, `TE_FL_DENY_VENDORS`, `TE_FL_ALLOW_VENDORS`, `TE_FL_PER_OP`) or context managers (`with_preference`, `with_strict_mode`, etc.).
- Unified logging provides one-time info/warn prints; `OpManager` logs initial selection, switches, and fallbacks for traceability.


### Summary

- **Core capability**: a unified operator API with a “pluggable backends + policy-driven selection/fallback” engine covering key TransformerEngine ops, extensible via plugins.
- **How it works**: `OpRegistry` stores multiple implementations; `OpManager` selects by policy/availability/priority with caching/fallback; backends register `OpImpl`s; FlashAttention uses class-based selection. CUDA wraps `transformer_engine_torch_nv`; reference uses PyTorch; CP uses autograd-safe collectives and masks.


