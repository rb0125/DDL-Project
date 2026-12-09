"""Perlmutter four-node production budget calculations."""

import math


NODES = 4
FULL_RATE_HOURS = 2
RESTART_SURCHARGE = NODES * FULL_RATE_HOURS * 0.75
MAX_JOB_MINUTES = 48 * 60
PRODUCTION_EPOCHS = 20
PRODUCTION_BATCH_SIZE = 80
PRODUCTION_DATASET_SIZE = 486995
PRODUCTION_DATASET_SIZES = {20: 97631, 100: PRODUCTION_DATASET_SIZE}
PRODUCTION_SAMPLE_INTERVALS = (1, 5)
PRODUCTION_STRIDED_DATASET_SIZE = 97399
VALIDATION_RESERVE = 3.0
OVERHEAD_RESERVE = 1.0


def production_dataset_size(data_percent, sample_interval):
    if sample_interval == 1:
        return PRODUCTION_DATASET_SIZES[data_percent]
    if (data_percent, sample_interval) == (20, 5):
        return PRODUCTION_STRIDED_DATASET_SIZE
    raise ValueError('A sample interval of 5 requires the 20% workload and the full dataset index')


def charge(elapsed_seconds, qos='preempt'):
    if qos == 'regular':
        return NODES * elapsed_seconds / 3600
    if qos != 'preempt':
        raise ValueError(f'Unsupported production QoS: {qos}')
    hours = max(FULL_RATE_HOURS, elapsed_seconds / 3600)
    return NODES * hours * 0.25 + RESTART_SURCHARGE


def wall_minutes(balance, qos='preempt'):
    if not math.isfinite(balance):
        raise ValueError('Balance must be finite')
    if qos == 'regular':
        if balance < charge(60, qos):
            raise ValueError('Balance cannot cover one minute on four regular GPU nodes')
        return min(MAX_JOB_MINUTES, math.floor(balance * 60 / NODES))
    if balance < charge(0, qos):
        raise ValueError('Balance cannot cover the minimum four-node preempt charge')
    return min(MAX_JOB_MINUTES, math.floor((balance - RESTART_SURCHARGE) * 60))
