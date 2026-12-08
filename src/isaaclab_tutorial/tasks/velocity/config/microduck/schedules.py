# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Scale curriculum milestones and runner schedules by the number of training ranks."""

import math
import os

from omegaconf import OmegaConf


def _scale_multi_gpu(steps: int, ngpus: int | None, nnodes: int | None) -> int:
    """Scale a sample milestone by total ranks, or an explicit paired GPU/node override."""
    if ngpus is None and nnodes is None:
        ngpus, nnodes = int(os.environ.get("WORLD_SIZE", "1")), 1
    elif ngpus is None or nnodes is None:
        raise ValueError("Set env.ngpus and env.nnodes together, or leave both unset to use WORLD_SIZE.")
    for name, count in (("ngpus", ngpus), ("nnodes", nnodes)):
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise ValueError(f"{name} must be a positive integer.")
    return math.ceil(steps / (ngpus * nnodes))


OmegaConf.register_new_resolver("microduck_scale", _scale_multi_gpu, replace=True)
