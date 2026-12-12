# Tensor (intra-layer) model parallelism for MTR, in the style of Megatron-LM.
#
# Layout of the process grid (world_size = tp_size * dp_size):
#   * Tensor-parallel (TP) groups are made of consecutive ranks, e.g. with
#     world_size=8, tp_size=2: [0,1] [2,3] [4,5] [6,7]
#   * Data-parallel (DP) groups are strided, e.g. [0,2,4,6] [1,3,5,7]
#
# Every rank of a TP group sees the *same* mini-batch and holds a 1/tp_size
# slice of every sharded weight. DDP is then run over the DP group only, so
# TP and DP compose into 2-D parallelism.
#
# What gets sharded (see `apply_tensor_parallel`):
#   * Transformer FFN:   linear1 -> column parallel, linear2 -> row parallel
#   * Multi-head attention: heads are split across ranks. The Q/K/V
#     projections are column parallel (each rank produces its own heads) and
#     the output projection is row parallel (partial sums are all-reduced).
# Everything else (polyline encoders, prediction heads, LayerNorm, ...) stays
# replicated on every TP rank.
#
# When tp_size == 1 (or torch.distributed is not initialised) every helper in
# this file is a no-op, so the original single-GPU / DDP code paths behave
# exactly as before.

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist


_TP_GROUP = None
_DP_GROUP = None
_TP_SIZE = 1
_TP_RANK = 0
_DP_SIZE = None
_DP_RANK = None
_TP_SRC_RANK = 0  # global rank of tp_rank 0 inside my TP group


# ---------------------------------------------------------------------------
# Process groups
# ---------------------------------------------------------------------------

def _dist_ready():
    return dist.is_available() and dist.is_initialized()


def initialize_model_parallel(tp_size=1):
    """Create the TP and DP process groups. Must be called on every rank."""
    global _TP_GROUP, _DP_GROUP, _TP_SIZE, _TP_RANK, _DP_SIZE, _DP_RANK, _TP_SRC_RANK

    if tp_size <= 1 or not _dist_ready():
        assert tp_size <= 1, 'Tensor parallelism requires torch.distributed (use --launcher pytorch/slurm)'
        _TP_GROUP = _DP_GROUP = None
        _TP_SIZE, _TP_RANK, _TP_SRC_RANK = 1, 0, (dist.get_rank() if _dist_ready() else 0)
        _DP_SIZE = _DP_RANK = None
        return

    world_size = dist.get_world_size()
    rank = dist.get_rank()
    assert world_size % tp_size == 0, f'world_size ({world_size}) must be divisible by tp_size ({tp_size})'
    dp_size = world_size // tp_size

    # every rank has to create every group, in the same order
    for i in range(dp_size):
        ranks = list(range(i * tp_size, (i + 1) * tp_size))
        group = dist.new_group(ranks)
        if rank in ranks:
            _TP_GROUP = group
            _TP_SRC_RANK = ranks[0]
    for j in range(tp_size):
        ranks = list(range(j, world_size, tp_size))
        group = dist.new_group(ranks)
        if rank in ranks:
            _DP_GROUP = group

    _TP_SIZE = tp_size
    _TP_RANK = rank % tp_size
    _DP_SIZE = dp_size
    _DP_RANK = rank // tp_size


def is_enabled():
    return _TP_SIZE > 1


def get_tp_group():
    return _TP_GROUP


def get_tp_world_size():
    return _TP_SIZE


def get_tp_rank():
    return _TP_RANK


def get_dp_group():
    """Process group for DDP / SyncBN / samplers. None means the default (world) group."""
    return _DP_GROUP


def get_dp_world_size():
    if _DP_SIZE is not None:
        return _DP_SIZE
    return dist.get_world_size() if _dist_ready() else 1


def get_dp_rank():
    if _DP_RANK is not None:
        return _DP_RANK
    return dist.get_rank() if _dist_ready() else 0


def is_checkpoint_participant(rank):
    """Ranks that must take part in building a checkpoint.

    Without TP only global rank 0 builds/writes checkpoints. With TP the shards
    of the first TP group (dp_rank == 0) have to be gathered, so every rank of
    that group participates (global rank 0 still does the writing).
    """
    if not is_enabled():
        return rank == 0
    return get_dp_rank() == 0


def broadcast_flag(flag):
    """Broadcast a python bool from tp_rank 0 to the rest of its TP group."""
    if not is_enabled():
        return flag
    t = torch.tensor([1 if flag else 0], dtype=torch.int32, device=torch.cuda.current_device())
    dist.broadcast(t, src=_TP_SRC_RANK, group=_TP_GROUP)
    return bool(t.item())


def sync_random_seed(seed=None):
    """Seed all ranks so that TP ranks build identical models and draw identical dropout masks.

    Returns the common seed. Call `set_dp_seed` afterwards to decorrelate
    dropout across data-parallel replicas.
    """
    if seed is None:
        seed = int(torch.randint(0, 2 ** 31 - 1, (1,)).item())
    if _dist_ready():
        t = torch.tensor([seed], dtype=torch.int64, device=torch.cuda.current_device())
        dist.broadcast(t, src=0)
        seed = int(t.item())
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return seed


def set_dp_seed(seed):
    """Same seed inside a TP group, different seed across DP replicas."""
    s = seed + 1000 * get_dp_rank()
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


# ---------------------------------------------------------------------------
# Communication primitives (autograd aware)
# ---------------------------------------------------------------------------

class _CopyToTPRegion(torch.autograd.Function):
    """Forward: identity. Backward: all-reduce the gradient over the TP group.

    Placed in front of a column-parallel layer: the (replicated) input is used
    by every TP rank, so its gradient is the sum of the partial gradients.
    """

    @staticmethod
    def forward(ctx, x):
        # return a new view, not `x` itself: handing back the input object would rewrite its
        # autograd history, which breaks when the same tensor is copied twice (e.g. q = k)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        grad = grad.contiguous().clone()
        dist.all_reduce(grad, group=_TP_GROUP)
        return grad


class _ReduceFromTPRegion(torch.autograd.Function):
    """Forward: all-reduce partial results over the TP group. Backward: identity."""

    @staticmethod
    def forward(ctx, x):
        x = x.contiguous().clone()
        dist.all_reduce(x, group=_TP_GROUP)
        return x

    @staticmethod
    def backward(ctx, grad):
        return grad


def copy_to_tp_region(x):
    if not is_enabled():
        return x
    return _CopyToTPRegion.apply(x)


def reduce_from_tp_region(x):
    if not is_enabled():
        return x
    return _ReduceFromTPRegion.apply(x)


# ---------------------------------------------------------------------------
# Sharding helpers
# ---------------------------------------------------------------------------

def _shard_tensor(full, dim, num_chunks, rank, world_size):
    """Take this rank's slice of `full` along `dim`.

    `num_chunks` > 1 handles packed weights (e.g. the [Wq; Wk; Wv] in_proj
    weight): every chunk is split separately so each rank receives matching
    q/k/v rows for its heads.
    """
    pieces = [c.chunk(world_size, dim=dim)[rank] for c in full.chunk(num_chunks, dim=dim)]
    return torch.cat(pieces, dim=dim).contiguous()


def _gather_tensor(local, dim, num_chunks):
    """Inverse of `_shard_tensor`: rebuild the full tensor from all TP ranks."""
    out_chunks = []
    for c in local.chunk(num_chunks, dim=dim):
        c = c.contiguous()
        bufs = [torch.empty_like(c) for _ in range(_TP_SIZE)]
        dist.all_gather(bufs, c, group=_TP_GROUP)
        out_chunks.append(torch.cat(bufs, dim=dim))
    return torch.cat(out_chunks, dim=dim)


def _mark_sharded(param, dim, num_chunks=1):
    param.tensor_model_parallel = True
    param.tp_partition_dim = dim
    param.tp_num_chunks = num_chunks


def _new_param(full, dim, num_chunks):
    p = nn.Parameter(_shard_tensor(full.detach(), dim, num_chunks, _TP_RANK, _TP_SIZE))
    _mark_sharded(p, dim, num_chunks)
    return p


def is_sharded_param(param):
    return getattr(param, 'tensor_model_parallel', False)


# ---------------------------------------------------------------------------
# Parallel linear layers
# ---------------------------------------------------------------------------

class ColumnParallelLinear(nn.Module):
    """Y = X A^T + b with A split along its output dim. Input replicated, output sharded.

    With `input_is_copied=True` the caller has already passed the input through
    `copy_to_tp_region`. Several projections of the same tensor then share one
    backward all-reduce (autograd sums their gradients first) instead of one each.
    """

    def __init__(self, linear: nn.Linear, num_chunks=1, input_is_copied=False):
        super().__init__()
        self.input_is_copied = input_is_copied
        out_features = linear.out_features
        assert out_features % (num_chunks * _TP_SIZE) == 0, \
            f'out_features={out_features} is not divisible by tp_size={_TP_SIZE}'
        self.in_features = linear.in_features
        self.out_features = out_features // _TP_SIZE
        self.weight = _new_param(linear.weight, 0, num_chunks)
        self.bias = _new_param(linear.bias, 0, num_chunks) if linear.bias is not None else None

    def forward(self, x):
        if not self.input_is_copied:
            x = copy_to_tp_region(x)
        return F.linear(x, self.weight, self.bias)

    def extra_repr(self):
        return f'in_features={self.in_features}, out_features(local)={self.out_features}, tp_size={_TP_SIZE}'


class RowParallelLinear(nn.Module):
    """Y = X A^T + b with A split along its input dim. Input sharded, output replicated."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        in_features = linear.in_features
        assert in_features % _TP_SIZE == 0, f'in_features={in_features} is not divisible by tp_size={_TP_SIZE}'
        self.in_features = in_features // _TP_SIZE
        self.out_features = linear.out_features
        self.weight = _new_param(linear.weight, 1, 1)
        # the bias is replicated and added once, after the reduction
        self.bias = nn.Parameter(linear.bias.detach().clone()) if linear.bias is not None else None

    def forward(self, x):
        out = reduce_from_tp_region(F.linear(x, self.weight))
        if self.bias is not None:
            out = out + self.bias
        return out

    def extra_repr(self):
        return f'in_features(local)={self.in_features}, out_features={self.out_features}, tp_size={_TP_SIZE}'


# ---------------------------------------------------------------------------
# Converting the MTR transformer layers
# ---------------------------------------------------------------------------

def _shard_attention(attn, local_embed_dim):
    """Split the heads of a (MTR) MultiheadAttention / MultiheadAttentionLocal module.

    Projections inside the module (in_proj_weight) become column parallel, the
    output projection becomes row parallel. `head_dim` is unchanged.
    """
    assert attn.num_heads % _TP_SIZE == 0, \
        f'num_heads={attn.num_heads} is not divisible by tp_size={_TP_SIZE}'
    attn.num_heads = attn.num_heads // _TP_SIZE
    attn.embed_dim = attn.embed_dim // _TP_SIZE
    assert attn.embed_dim == local_embed_dim
    attn.vdim = attn.vdim // _TP_SIZE
    if hasattr(attn, 'kdim'):
        attn.kdim = attn.kdim // _TP_SIZE

    if getattr(attn, 'in_proj_weight', None) is not None:
        attn.in_proj_weight = _new_param(attn.in_proj_weight, 0, 3)
    if getattr(attn, 'in_proj_bias', None) is not None:
        attn.in_proj_bias = _new_param(attn.in_proj_bias, 0, 3)

    attn.out_proj = RowParallelLinear(attn.out_proj)
    attn.tensor_parallel = True


def _shard_encoder_layer(layer, logger=None):
    from mtr.models.utils.transformer.multi_head_attention_local import MultiheadAttentionLocal

    if isinstance(layer.self_attn, MultiheadAttentionLocal):
        _shard_attention(layer.self_attn, layer.self_attn.embed_dim // _TP_SIZE)
        # the encoder layer copies src/pos once for q, k and v (one fused backward all-reduce)
        layer.self_attn.tp_inputs_copied = True
    elif logger is not None:
        logger.info('[TP] encoder uses global attention (USE_LOCAL_ATTN=False): only its FFN is sharded')

    layer.linear1 = ColumnParallelLinear(layer.linear1)
    layer.linear2 = RowParallelLinear(layer.linear2)


def _shard_decoder_layer(layer):
    assert layer.nhead % _TP_SIZE == 0, f'nhead={layer.nhead} is not divisible by tp_size={_TP_SIZE}'

    # Projections that read the same tensor share one copy_to_tp_region, done once in the
    # layer's forward (TransformerDecoderLayer.forward): tgt -> sa q/k/v content, query_pos ->
    # sa q/k pos + ca q pos, memory -> ca k content + v. The rest copy their own input.
    if not layer.rm_self_attn_decoder:
        for name in ['sa_qcontent_proj', 'sa_qpos_proj', 'sa_kcontent_proj', 'sa_kpos_proj', 'sa_v_proj']:
            setattr(layer, name, ColumnParallelLinear(getattr(layer, name), input_is_copied=True))
        _shard_attention(layer.self_attn, layer.sa_qcontent_proj.out_features)

    for name in ['ca_qcontent_proj', 'ca_qpos_proj', 'ca_kcontent_proj', 'ca_kpos_proj',
                 'ca_v_proj', 'ca_qpos_sine_proj']:
        fused = name in ('ca_qpos_proj', 'ca_kcontent_proj', 'ca_v_proj')
        setattr(layer, name, ColumnParallelLinear(getattr(layer, name), input_is_copied=fused))
    # cross-attn works on [content, sine-pos] concatenated per head => embed_dim = 2 * d_model
    _shard_attention(layer.cross_attn, 2 * layer.ca_qcontent_proj.out_features)

    layer.nhead = layer.nhead // _TP_SIZE

    layer.linear1 = ColumnParallelLinear(layer.linear1)
    layer.linear2 = RowParallelLinear(layer.linear2)
    layer.tensor_parallel = True


def apply_tensor_parallel(model, logger=None):
    """Shard every transformer encoder/decoder layer of `model` in place.

    Call it after the full model has been built (with the same seed on all
    ranks) and before the optimizer is created / the model is wrapped in DDP.
    """
    if not is_enabled():
        return model

    from mtr.models.utils.transformer.transformer_encoder_layer import TransformerEncoderLayer
    from mtr.models.utils.transformer.transformer_decoder_layer import TransformerDecoderLayer

    n_enc = n_dec = 0
    for module in list(model.modules()):
        if isinstance(module, TransformerEncoderLayer):
            _shard_encoder_layer(module, logger=logger)
            n_enc += 1
        elif isinstance(module, TransformerDecoderLayer):
            _shard_decoder_layer(module)
            n_dec += 1

    if logger is not None:
        n_sharded = sum(p.numel() for p in model.parameters() if is_sharded_param(p))
        n_total = sum(p.numel() for p in model.parameters())
        logger.info(f'[TP] tp_size={_TP_SIZE}, dp_size={get_dp_world_size()}: sharded {n_enc} encoder layers '
                    f'and {n_dec} decoder layers; local params={n_total} ({n_sharded} sharded)')
    return model


# ---------------------------------------------------------------------------
# Gradient clipping / checkpoints
# ---------------------------------------------------------------------------

def clip_grad_norm_(parameters, max_norm, norm_type=2.0):
    """TP-aware version of torch.nn.utils.clip_grad_norm_ (L2 norm only).

    Sharded params contribute their local squared norm, summed over the TP
    group; replicated params are counted once.
    """
    if not is_enabled():
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm, norm_type=norm_type)
    assert norm_type == 2.0, 'only the L2 norm is supported with tensor parallelism'

    params = [p for p in parameters if p.grad is not None]
    device = params[0].grad.device
    sharded_sq = torch.zeros(1, device=device, dtype=torch.float32)
    replicated_sq = torch.zeros(1, device=device, dtype=torch.float32)
    for p in params:
        sq = p.grad.detach().float().pow(2).sum()
        if is_sharded_param(p):
            sharded_sq += sq
        else:
            replicated_sq += sq
    dist.all_reduce(sharded_sq, group=_TP_GROUP)
    total_norm = (sharded_sq + replicated_sq).sqrt()

    clip_coef = max_norm / (total_norm + 1e-6)
    if clip_coef.item() < 1.0:
        for p in params:
            p.grad.detach().mul_(clip_coef.to(p.grad.dtype))
    return total_norm.squeeze()


def _unwrap(model):
    return model.module if isinstance(model, nn.parallel.DistributedDataParallel) else model


def _sharded_param_names(model):
    return {name: p for name, p in _unwrap(model).named_parameters() if is_sharded_param(p)}


def gather_full_state_dict(model):
    """Full (un-sharded) CPU state dict. Collective over the TP group."""
    model = _unwrap(model)
    sharded = _sharded_param_names(model)
    full = type(model.state_dict())()
    for key, val in model.state_dict().items():
        if is_enabled() and key in sharded:
            p = sharded[key]
            val = _gather_tensor(val, p.tp_partition_dim, p.tp_num_chunks)
        full[key] = val.detach().cpu()
    return full


def shard_state_dict(model, full_state):
    """Slice a full (un-sharded) state dict so it can be loaded into a TP model."""
    if not is_enabled():
        return full_state
    sharded = _sharded_param_names(model)
    out = type(full_state)()
    for key, val in full_state.items():
        if key in sharded:
            p = sharded[key]
            if val.shape != p.shape:
                val = _shard_tensor(val, p.tp_partition_dim, p.tp_num_chunks, _TP_RANK, _TP_SIZE)
        out[key] = val
    return out


def _to_cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_cpu(v) for v in obj)
    return obj


def optimizer_state_for_this_rank(checkpoint):
    """This rank's optimizer state from a checkpoint dict, or None if it was saved with another tp_size.

    Checkpoints written with tensor parallelism keep one optimizer state per TP rank
    in 'optimizer_state_tp'; plain checkpoints keep a single 'optimizer_state'.
    """
    tp_states = checkpoint.get('optimizer_state_tp', None)
    if tp_states is not None:
        return tp_states[_TP_RANK] if len(tp_states) == _TP_SIZE else None
    return checkpoint.get('optimizer_state', None) if _TP_SIZE == 1 else None


def gather_optimizer_states(optimizer):
    """List (indexed by tp_rank) of every TP rank's optimizer state. Collective over the TP group."""
    state = _to_cpu(optimizer.state_dict())
    out = [None for _ in range(_TP_SIZE)]
    dist.all_gather_object(out, state, group=_TP_GROUP)
    return out
