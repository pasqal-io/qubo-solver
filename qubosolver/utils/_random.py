# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

from __future__ import annotations

import random
from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING

import numpy as np

try:
    import torch  # noqa: TID251  # deptry: ignore[DEP004] (optional, installed via qoolqit[extras])
except ImportError:  # no cov
    torch = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from collections.abc import Generator
    from contextlib import AbstractContextManager


@contextmanager
def temporary_global_seed(
    rng: int | np.random.Generator, *, skip_torch: bool = False
) -> Generator[None]:
    """Temporarily seed numpy/random/torch, restoring prior state on exit.

    Not thread-safe: it changes global state.

    The CUDA state is only restored if CUDA is already initialized. Otherwise, the seed stays
    queued in torch and applies when CUDA is initialized, possibly after exit.

    Args:
        rng: A seed, or a generator to draw the seed from, which advances the generator.
        skip_torch: Leave torch untouched, for code that does not draw from it.
    """
    py_state = random.getstate()
    np_state = np.random.get_state()  # noqa: NPY002 (saves the global RNG state)
    use_torch = torch is not None and not skip_torch
    torch_context: AbstractContextManager[None] = nullcontext()
    if use_torch:
        # Restores the CPU and CUDA states. Reading the CUDA state initializes CUDA, which is slow
        # and breaks forked processes, so skip it if CUDA is not in use yet.
        # Listing the devices avoids a warning with several GPUs.
        num_devices = torch.cuda.device_count() if torch.cuda.is_initialized() else 0
        torch_context = torch.random.fork_rng(devices=range(num_devices), device_type="cuda")
    with torch_context:
        try:
            # 2**32: the range `np.random.seed` accepts.
            seed = int(rng.integers(2**32)) if isinstance(rng, np.random.Generator) else rng
            np.random.seed(seed)  # noqa: NPY002 (seeds the global RNG used by third-party code)
            random.seed(seed)
            if use_torch:
                torch.manual_seed(seed)
            yield
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)  # noqa: NPY002 (restores the global RNG state)
