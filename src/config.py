"""
Global JAX configuration.

Must be imported before any jax.numpy call that expects float64.
"""
import os
from pathlib import Path

# XLA GPU autotuning: default level 4 benchmarks hundreds of CUDA kernel
# configurations per op - this is the most common cause of 10-60 min
# silent compile hangs on first run. Level 0 uses heuristic selection
# (negligible runtime cost for sequential QR-dominated workloads like TMM).
# Set XLA_FLAGS before importing jax so it takes effect.
os.environ.setdefault(
    "XLA_FLAGS",
    "--xla_gpu_autotune_level=0 --xla_gpu_enable_fast_min_max=true",
)

# Disable JAX's 90% GPU memory preallocator.
# By default JAX grabs ~29 GB on a 32 GB card immediately, making nvidia-smi
# show alarming VRAM usage even when the actual computation uses ~17 MB.
# Disabling lets the allocator grow on demand and keeps VRAM readable.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax

# Enable 64-bit precision globally. Without this, JAX defaults to float32
# everywhere, which is insufficient for accumulating log-norms over 10^5 steps.
jax.config.update("jax_enable_x64", True)

# Respect an explicit platform choice; otherwise let JAX select an available
# GPU (or fall back to CPU on machines without one).
_requested_platform = os.environ.get("JAX_PLATFORM_NAME")
if _requested_platform:
    jax.config.update("jax_platform_name", _requested_platform)

# Persistent XLA compilation cache.
# First run of each (M, L, lattice) combination triggers a 5–20 min XLA compile.
# With this cache, subsequent runs load the compiled kernel from disk in seconds.
_cache_dir = Path(os.environ.get(
    "JAX_COMPILATION_CACHE_DIR", str(Path.home() / ".cache" / "jax_qm_anderson")
))
_cache_dir.mkdir(parents=True, exist_ok=True)
jax.config.update("jax_compilation_cache_dir", str(_cache_dir))

# Physical constant: default on-site energy assigned to absent sites.
# The legacy default is retained so archived May 2026 SC data (Vabs=1e6)
# remain reproducible.  Production scans explicitly pass Vabs=1e7 through
# runs/llm_chaos_scan.py; see docs/audits/solver_validation.md.
ABSENT_ENERGY: float = 1e6
