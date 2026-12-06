"""Export both MTR stages from a single PP replica for strict evaluation."""

import argparse
import os
from pathlib import Path
import tempfile

import torch

from pp_checkpoints import STAGES, check_files, check_state, checkpoint_filename


def export_checkpoint(path, output, replicas, replica):
    world_size = replicas * len(STAGES)
    completed_steps = check_files(path, world_size)
    model = {}
    spec = None
    precision = None
    for stage_index, stage in enumerate(STAGES):
        rank = replica * len(STAGES) + stage_index
        state = torch.load(path / checkpoint_filename(rank, world_size), map_location='cpu', weights_only=True)
        check_state(state, path, rank, world_size, spec)
        shard_precision = state.get('matmul_tf32')
        if spec is not None and shard_precision != precision:
            raise ValueError(f'Inconsistent stage precision: {path}')
        spec, precision = state['spec'], shard_precision
        shard_model = state['model']
        if not shard_model or any(not torch.is_tensor(value) for value in shard_model.values()):
            raise ValueError(f'Invalid model state for {stage}: {path}')
        model.update({f'{stage}.{name}': value for name, value in shard_model.items()})
        del shard_model, state
    epoch = completed_steps // (spec['dataset_size'] // spec['batch_size'])
    checkpoint = {'model_state': model, 'epoch': epoch, 'it': completed_steps,
                  'pipeline_export': True, 'pipeline_replica': replica,
                  'pipeline_spec': spec, 'matmul_tf32': precision}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=f'.{output.name}.', dir=output.parent, delete=False) as stream:
        pending = Path(stream.name)
    try:
        torch.save(checkpoint, pending)
        # Publish without overwriting an existing export.
        if os.name == 'nt':
            pending.rename(output)
        else:
            os.link(pending, output)
    finally:
        pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--replicas', type=int, default=8)
    parser.add_argument('--replica', type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.replica < args.replicas:
        parser.error('The replica index must identify an existing pipeline replica')
    export_checkpoint(args.checkpoint, args.output, args.replicas, args.replica)
    print(f'Exported replica {args.replica} to {args.output}')


if __name__ == '__main__':
    main()
