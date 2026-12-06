"""Published pipeline checkpoints shared by training and CPU export."""

import json
import re
import tempfile
from pathlib import Path


STAGES = ('context_encoder', 'motion_decoder')


def checkpoint_filename(rank, world_size):
    stage = STAGES[rank % len(STAGES)]
    if world_size == len(STAGES):
        return f'{stage}.pt'
    return f'replica-{rank // len(STAGES)}-{stage}.pt'


def checkpoint_step(path):
    match = re.fullmatch(r'step-(\d{6,})', path.name)
    if match is None or int(match[1]) < 1:
        raise ValueError(f'Invalid published checkpoint directory: {path}')
    return int(match[1])


def check_files(path, world_size):
    step = checkpoint_step(path)
    manifest_path = path / 'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    sizes = {}
    for rank in range(world_size):
        name = checkpoint_filename(rank, world_size)
        sizes[name] = (path / name).stat().st_size
        if sizes[name] <= 0:
            raise ValueError(f'Empty checkpoint shard: {path / name}')
    if manifest is not None and manifest != {'step': step, 'files': sizes}:
        raise ValueError(f'Checkpoint manifest mismatch: {path}')
    return step


def latest_checkpoint(root, world_size):
    if not root.exists():
        return None
    candidates = [path for path in root.iterdir()
                  if path.is_dir() and re.fullmatch(r'step-\d{6,}', path.name)]
    for path in sorted(candidates, key=checkpoint_step, reverse=True):
        try:
            check_files(path, world_size)
        except (OSError, ValueError) as exc:
            print(f'Skipping incomplete checkpoint {path}: {exc}', flush=True)
        else:
            return path
    if candidates:
        raise ValueError(f'No complete checkpoint in {root}')
    return None


def check_state(state, path, rank, world_size, expected_spec=None):
    if (state['version'] != 1 or state['stage'] != STAGES[rank % len(STAGES)]
            or state['completed_steps'] != checkpoint_step(path)
            or state['spec'].get('pipeline_replicas', 1) * len(STAGES) != world_size
            or (expected_spec is not None and state['spec'] != expected_spec)):
        raise ValueError(f'Incompatible checkpoint shard for rank {rank}: {path}')


def qualification_record(root, spec, precision=None):
    path = root / 'tf32-qualification.json'
    if path.exists():
        record = json.loads(path.read_text())
        mode = record.get('precision')
        if record.get('spec') != spec or mode not in ('on', 'off') or precision not in (None, mode):
            raise ValueError(f'TF32 qualification record does not match this run: {path}')
        return mode
    if precision is None:
        return None
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=root, prefix='.tf32-', delete=False) as stream:
        pending = Path(stream.name)
        json.dump({'spec': spec, 'precision': precision}, stream)
    pending.replace(path)
    return precision
