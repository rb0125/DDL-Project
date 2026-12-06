"""Perlmutter four-node GPU preempt budget calculations."""

import math


NODES = 4
FULL_RATE_HOURS = 2
RESTART_SURCHARGE = NODES * FULL_RATE_HOURS * 0.75
MAX_JOB_MINUTES = 48 * 60
PRODUCTION_EPOCHS = 20
PRODUCTION_BATCH_SIZE = 80
PRODUCTION_DATASET_SIZE = 486995
VALIDATION_RESERVE = 3.0
OVERHEAD_RESERVE = 1.0


def charge(elapsed_seconds):
    hours = max(FULL_RATE_HOURS, elapsed_seconds / 3600)
    return NODES * hours * 0.25 + RESTART_SURCHARGE


def wall_minutes(balance):
    if not math.isfinite(balance) or balance < charge(0):
        raise ValueError('Balance cannot cover the minimum four-node preempt charge')
    return min(MAX_JOB_MINUTES, math.floor((balance - RESTART_SURCHARGE) * 60))
