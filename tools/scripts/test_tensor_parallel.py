"""Numerical check of the tensor-parallel MTR transformer layers.

Builds every transformer layer type used by MTR twice: a full reference copy
and a copy sharded with `tensor_parallel.apply_tensor_parallel`. It then checks
that the outputs, the input gradients and the (gathered) parameter gradients
match.

Run from the `tools/` directory on a machine with >= 2 GPUs and the CUDA ops built:
    torchrun --nproc_per_node=2 scripts/test_tensor_parallel.py
    torchrun --nproc_per_node=4 scripts/test_tensor_parallel.py --tp_size 2   # 2-D: TP=2 x DP=2

Without GPUs / compiled ops (gloo backend, pure-PyTorch stand-in for the local-attention kernels):
    torchrun --nproc_per_node=2 scripts/test_tensor_parallel.py --cpu
"""

import argparse
import copy
import os
import sys

import torch
import torch.distributed as dist
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

USE_CPU = '--cpu' in sys.argv


def _install_cpu_attention_ops():
    """Pure-PyTorch reference of mtr.ops.attention (v2 API), used only by --cpu."""
    import types

    def _key_index(key_batch_cnt, index_pair_batch, index_pair):
        offsets = torch.cumsum(key_batch_cnt.long(), 0) - key_batch_cnt.long()
        valid = index_pair >= 0
        idx = offsets[index_pair_batch.long()][:, None] + index_pair.long().clamp(min=0)
        return idx, valid

    def attention_weight_computation(query_batch_cnt, key_batch_cnt, index_pair_batch, index_pair, q, k):
        idx, valid = _key_index(key_batch_cnt, index_pair_batch, index_pair)
        k_sel = k[idx]                                   # (Nq, L, H, D)
        w = (q[:, None] * k_sel).sum(-1)                 # (Nq, L, H)
        return w * valid[..., None]

    def attention_value_computation(query_batch_cnt, key_batch_cnt, index_pair_batch, index_pair, attn, v):
        idx, valid = _key_index(key_batch_cnt, index_pair_batch, index_pair)
        v_sel = v[idx] * valid[..., None, None]           # (Nq, L, H, D)
        return (attn[..., None] * v_sel).sum(1)           # (Nq, H, D)

    impl = types.SimpleNamespace(attention_weight_computation=attention_weight_computation,
                                 attention_value_computation=attention_value_computation)
    mod = types.ModuleType('mtr.ops.attention')
    mod.__all__ = {'v1': impl, 'v2': impl}
    sys.modules['mtr.ops.attention'] = mod
    import mtr.ops
    mtr.ops.attention = mod


if USE_CPU:
    _install_cpu_attention_ops()

from mtr.utils import tensor_parallel as tp  # noqa: E402
from mtr.models.utils.transformer.transformer_encoder_layer import TransformerEncoderLayer  # noqa: E402
from mtr.models.utils.transformer.transformer_decoder_layer import TransformerDecoderLayer  # noqa: E402


D_MODEL, NHEAD, BS, N_TOK, N_QUERY, K_NEIGHBOR = 256, 8, 2, 40, 16, 16
ATOL, RTOL = 1e-4, 1e-3


class Wrapper(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer


def make_local_attn_inputs(device):
    """Stacked tokens of BS scenes plus a random (batch-local) neighbour index per query."""
    batch_cnt = torch.full((BS,), N_TOK, dtype=torch.int32, device=device)
    batch_idx = torch.arange(BS, device=device).repeat_interleave(N_TOK).int()
    index_pair = torch.randint(0, N_TOK, (BS * N_TOK, K_NEIGHBOR), device=device).int()
    index_pair[:, -2:] = -1  # some padding entries, as produced by knn
    return batch_cnt, batch_idx, index_pair


def run_encoder(layer, inputs):
    x, pos, batch_cnt, batch_idx, index_pair = inputs
    return layer(src=x, pos=pos, index_pair=index_pair, query_batch_cnt=batch_cnt,
                 key_batch_cnt=batch_cnt, index_pair_batch=batch_idx)


def run_decoder_global(layer, inputs):
    tgt, query_pos, query_sine, memory, mem_pos, kv_pad = inputs
    return layer(tgt=tgt, query_pos=query_pos, query_sine_embed=query_sine, memory=memory, pos=mem_pos,
                 memory_key_padding_mask=kv_pad, is_first=True)


def run_decoder_local(layer, inputs):
    tgt, query_pos, query_sine, memory, mem_pos, key_batch_cnt, index_pair, index_pair_batch, mem_valid = inputs
    return layer(tgt=tgt, query_pos=query_pos, query_sine_embed=query_sine, memory=memory, pos=mem_pos,
                 key_batch_cnt=key_batch_cnt, index_pair=index_pair, index_pair_batch=index_pair_batch,
                 memory_valid_mask=mem_valid, is_first=True)


def check_case(name, layer_full, run_fn, inputs, rank, dev):
    ref = Wrapper(layer_full).to(dev)
    par = tp.apply_tensor_parallel(copy.deepcopy(Wrapper(layer_full))).to(dev)

    def clone_inputs():
        out = []
        for t in inputs:
            if torch.is_tensor(t) and t.is_floating_point():
                t = t.detach().clone().requires_grad_(True)
            out.append(t)
        return out

    in_ref, in_par = clone_inputs(), clone_inputs()
    y_ref = run_fn(ref.layer, in_ref)
    g = torch.randn_like(y_ref)
    y_ref.backward(g)

    # count the TP all-reduces of one forward + backward pass of the sharded layer
    calls, original_all_reduce = [0], dist.all_reduce

    def counting_all_reduce(*args, **kwargs):
        calls[0] += 1
        return original_all_reduce(*args, **kwargs)

    dist.all_reduce = counting_all_reduce
    try:
        y_par = run_fn(par.layer, in_par)
        y_par.backward(g)
    finally:
        dist.all_reduce = original_all_reduce

    ok = True
    err = (y_ref - y_par).abs().max().item()
    ok &= torch.allclose(y_ref, y_par, atol=ATOL, rtol=RTOL)
    msgs = [f'all-reduces={calls[0]}', f'out max|diff|={err:.2e}']

    in_worst = 0.0
    for a, b in zip(in_ref, in_par):
        if torch.is_tensor(a) and a.grad is not None:
            in_worst = max(in_worst, (a.grad - b.grad).abs().max().item())
            ok &= torch.allclose(a.grad, b.grad, atol=ATOL, rtol=RTOL)
    msgs.append(f'input-grad max|diff|={in_worst:.2e}')
    # gather the sharded parameter grads and compare with the full grads
    full_grads = dict(ref.named_parameters())
    worst = 0.0
    for n, p in par.named_parameters():
        if p.grad is None:
            continue
        gp = p.grad
        if tp.is_sharded_param(p):
            gp = tp._gather_tensor(gp, p.tp_partition_dim, p.tp_num_chunks)
        gr = full_grads[n].grad
        assert gr.shape == gp.shape, (n, gr.shape, gp.shape)
        worst = max(worst, (gr - gp).abs().max().item())
        ok &= torch.allclose(gr, gp, atol=ATOL, rtol=RTOL)
    msgs.append(f'param-grad max|diff|={worst:.2e}')

    # TP-aware grad-norm must equal the full model's grad-norm
    ref_norm = torch.nn.utils.clip_grad_norm_(ref.parameters(), 1e9)
    par_norm = tp.clip_grad_norm_(list(par.parameters()), 1e9)
    ok &= torch.allclose(ref_norm, par_norm.to(ref_norm.device), atol=ATOL, rtol=RTOL)
    msgs.append(f'grad-norm {ref_norm.item():.4f} vs {par_norm.item():.4f}')

    # round-trip of the checkpoint helpers
    full_sd = tp.gather_full_state_dict(par)
    ckpt_ok = all(torch.equal(v.cpu(), full_sd[k]) for k, v in ref.state_dict().items())
    ok &= ckpt_ok
    msgs.append(f'ckpt round-trip {"ok" if ckpt_ok else "MISMATCH"}')
    par.load_state_dict(tp.shard_state_dict(par, full_sd))

    if rank == 0:
        print(f'[{"PASS" if ok else "FAIL"}] {name}: ' + ', '.join(msgs), flush=True)
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tp_size', type=int, default=None, help='default: all GPUs')
    parser.add_argument('--cpu', action='store_true', help='gloo backend + reference attention ops, no GPU needed')
    args = parser.parse_args()

    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    if args.cpu:
        dist.init_process_group(backend='gloo')
        dev = torch.device('cpu')
    else:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend='nccl')
        dev = torch.device('cuda')
    tp_size = args.tp_size or dist.get_world_size()
    tp.initialize_model_parallel(tp_size)
    rank = dist.get_rank()
    if rank == 0:
        print(f'world_size={dist.get_world_size()} tp_size={tp_size} dp_size={tp.get_dp_world_size()}', flush=True)

    # identical layers / inputs on every rank
    torch.manual_seed(1234)
    all_ok = True

    # 1) encoder layer, local attention (MTR default)
    enc = TransformerEncoderLayer(D_MODEL, NHEAD, dim_feedforward=4 * D_MODEL, dropout=0.0, use_local_attn=True)
    batch_cnt, batch_idx, index_pair = make_local_attn_inputs(dev)
    enc_in = [torch.randn(BS * N_TOK, D_MODEL, device=dev), torch.randn(BS * N_TOK, D_MODEL, device=dev),
              batch_cnt, batch_idx, index_pair]
    all_ok &= check_case('encoder layer (local attn)', enc, run_encoder, enc_in, rank, dev)

    # 2) decoder layer, global cross-attention (agent decoder)
    dec = TransformerDecoderLayer(D_MODEL, NHEAD, dim_feedforward=4 * D_MODEL, dropout=0.0, use_local_attn=False)
    kv_pad = torch.zeros(BS, N_TOK, dtype=torch.bool, device=dev)
    kv_pad[:, -5:] = True
    dec_in = [torch.randn(N_QUERY, BS, D_MODEL, device=dev), torch.randn(N_QUERY, BS, D_MODEL, device=dev),
              torch.randn(N_QUERY, BS, D_MODEL, device=dev), torch.randn(N_TOK, BS, D_MODEL, device=dev),
              torch.randn(N_TOK, BS, D_MODEL, device=dev), kv_pad]
    all_ok &= check_case('decoder layer (global cross-attn)', dec, run_decoder_global, dec_in, rank, dev)

    # 3) decoder layer, local cross-attention (map decoder)
    dec_l = TransformerDecoderLayer(D_MODEL, NHEAD, dim_feedforward=4 * D_MODEL, dropout=0.0, use_local_attn=True)
    key_cnt = torch.full((BS,), N_TOK, dtype=torch.int32, device=dev)
    q_batch = torch.arange(BS, device=dev).repeat_interleave(N_QUERY).int()
    q_index = torch.randint(0, N_TOK, (BS * N_QUERY, K_NEIGHBOR), device=dev).int()
    mem_valid = torch.ones(BS * N_TOK, dtype=torch.bool, device=dev)
    mem_valid[::7] = False
    dec_l_in = [torch.randn(N_QUERY, BS, D_MODEL, device=dev), torch.randn(N_QUERY, BS, D_MODEL, device=dev),
                torch.randn(N_QUERY, BS, D_MODEL, device=dev), torch.randn(BS * N_TOK, D_MODEL, device=dev),
                torch.randn(BS * N_TOK, D_MODEL, device=dev), key_cnt, q_index, q_batch, mem_valid]
    all_ok &= check_case('decoder layer (local cross-attn)', dec_l, run_decoder_local, dec_l_in, rank, dev)

    ok_t = torch.tensor([1 if all_ok else 0], device=dev)
    dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
    if rank == 0:
        print('ALL PASSED' if ok_t.item() == 1 else 'SOME CHECKS FAILED', flush=True)
    dist.destroy_process_group()
    sys.exit(0 if ok_t.item() == 1 else 1)


if __name__ == '__main__':
    main()
