"""The WSL2 allocation cap in docs/findings/2026-10-27-dataset-and-source-facts.md §7.

Asks JAX for one float32 array of each size and prints whether it was allocated. Under WSL2 with XLA's
default allocator the largest block that works is below 4 GiB but not fixed (3.99 GiB one time, 3.75 GiB
another); with VMM off, all sizes work.

Usage, in the WSL GPU environment (compare the two):
    ~/caries-jax/.venv/bin/python analysis/alloc_cap.py
    XLA_FLAGS=--xla_gpu_experimental_vmm_disabled=true ~/caries-jax/.venv/bin/python analysis/alloc_cap.py
"""
import jax.numpy as jnp

for gib in (3.5, 3.75, 3.9, 3.99, 4.0, 4.1, 4.5):
    try:
        x = jnp.zeros((int(gib * 2**30) // 4,), jnp.float32)
        x.block_until_ready()
        del x
        print(f"{gib} GiB ok")
    except Exception:
        print(f"{gib} GiB FAILED")
