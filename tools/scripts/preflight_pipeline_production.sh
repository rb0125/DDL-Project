#!/usr/bin/env bash
# Run on a Perlmutter login node with the training environment activated.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if [[ $# -lt 4 || $# -gt 5 ]]; then
    printf 'Usage: %s DATA_ROOT RUN_DIR BOOTSTRAP_CHECKPOINT_OR_DASH CURRENT_NODE_HOURS [GPU_ACCOUNT]\n' "$0" >&2
    exit 2
fi
data=$(realpath -e "$1")
run_dir=$2
bootstrap=$3
if [[ $bootstrap != - ]]; then
    bootstrap=$(realpath -e "$bootstrap")
fi
balance=$4
account=${5:-m4431_g}
data_percent=${MTR_PP_DATA_PERCENT:-100}
sample_interval=${MTR_PP_SAMPLE_INTERVAL:-1}
qos=${MTR_PP_QOS:-preempt}
config=tools/cfgs/waymo/mtr_24e24d_full.yaml
for script in tools/scripts/{preflight_pipeline_production,slurm_train_pipeline_16gpu}.sh; do
    bash -n "$script"
done
test -w "$(dirname "$run_dir")"
python tools/train_pipeline.py --help >/dev/null
python tools/test.py --help >/dev/null
python - "$data" "$bootstrap" "$config" "$data_percent" "$sample_interval" <<'PY'
import hashlib
import json
import logging
from pathlib import Path
import sys

import torch

sys.path.insert(0, 'tools')
from mtr.config import cfg, cfg_from_yaml_file
from mtr.datasets.waymo.waymo_dataset import WaymoDataset
from pp_budget import production_dataset_size
from pp_checkpoints import check_files, check_state, checkpoint_filename

data, bootstrap, config = map(Path, sys.argv[1:4])
sample_interval = int(sys.argv[5])
train_size = production_dataset_size(int(sys.argv[4]), sample_interval)
print(f'Python: {sys.executable}; PyTorch {torch.__version__}; CUDA build {torch.version.cuda}')
if not torch.version.cuda or not torch.distributed.is_nccl_available():
    raise SystemExit('Training environment lacks the CUDA/NCCL build of PyTorch')
cfg_from_yaml_file(config, cfg)
cfg.DATA_CONFIG.DATA_ROOT = str(data)
if (cfg.MODEL.CONTEXT_ENCODER.NUM_ATTN_LAYERS, cfg.MODEL.MOTION_DECODER.NUM_DECODER_LAYERS) != (24, 24):
    raise SystemExit('Unexpected production model')
cfg.DATA_CONFIG.SAMPLE_INTERVAL.train = sample_interval
print(f'Training sample interval: {sample_interval}')
for split in ('train', 'test'):
    dataset = WaymoDataset(cfg.DATA_CONFIG, training=(split == 'train'),
                           logger=logging.getLogger('production_preflight'))
    infos = dataset.infos
    if not infos:
        raise SystemExit(f'Empty scenario index for {split}')
    for index in (0, len(infos) // 2, len(infos) - 1):
        scenario = dataset.data_path / f"sample_{infos[index]['scenario_id']}.pkl"
        if scenario.stat().st_size <= 0:
            raise SystemExit(f'Empty scenario file {scenario}')
    print(f'{split}: {len(infos):,} scenarios after filters; sampled first, middle and last PKLs')
    if split == 'train' and len(infos) != train_size:
        raise SystemExit(f'Unexpected filtered training scenario count: {len(infos):,}')
    del dataset, infos

config_data = {key: cfg[key] for key in ('MODEL', 'DATA_CONFIG', 'OPTIMIZATION')}
spec = {'config_sha256': hashlib.sha256(json.dumps(config_data, sort_keys=True).encode()).hexdigest(),
        'dataset_size': train_size, 'batch_size': 80, 'microbatches': 2,
        'seed': 666, 'pipeline_replicas': 8, 'target_epochs': 20}
if bootstrap == Path('-'):
    print('No pilot bootstrap requested; an empty run directory starts fresh')
else:
    step = check_files(bootstrap, 16)
    for rank in (0, 1):
        state = torch.load(bootstrap / checkpoint_filename(rank, 16), map_location='cpu', weights_only=True)
        check_state(state, bootstrap, rank, 16, spec)
        if any(key not in state for key in ('model', 'optimizer', 'scheduler', 'cpu_rng', 'cuda_rng')):
            raise SystemExit(f'Missing restoration state in rank {rank}')
        del state
    print(f'Pilot checkpoint {step}: 16 files present, replica 0 encoder and decoder metadata match')
PY
iris
sinfo -N -h -o '%N|%G|%f' | awk -F'|' '$3 ~ /hbm80g/ { n++ } END { print "Slurm node records advertising hbm80g: " n+0 }'
resume_args=()
if [[ $bootstrap != - ]]; then
    resume_args=(--bootstrap "$bootstrap")
fi
walltime_args=()
if [[ -n ${MTR_PP_MAX_HOURS:-} ]]; then
    walltime_args=(--max-hours "$MTR_PP_MAX_HOURS")
fi
python tools/submit_pipeline_production.py "$data" "$run_dir" \
  --account "$account" --available-node-hours "$balance" --data-percent "$data_percent" \
  --sample-interval "$sample_interval" \
  --qos "$qos" "${resume_args[@]}" "${walltime_args[@]}" --slurm-test
metrics_python=${MTR_WAYMO_METRICS_PYTHON:-python}
if ! CUDA_VISIBLE_DEVICES='' "$metrics_python" mtr/datasets/waymo/waymo_eval.py --help >/dev/null; then
    printf 'Waymo metric dependencies are unavailable. Verify the separate metrics environment before launch.\n' >&2
    exit 2
fi
printf 'PASS: Perlmutter production login-node preflight\n'
