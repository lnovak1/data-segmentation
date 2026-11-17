"""Quant-ELO-Celo2's update network: the 4-qubit layer (:mod:`.layer`) and the pieces built on it.

This package depends only on JAX, Haiku, Optax, Flax and ``celo2_optax``, never on ``segstudy``: the same files are
imported by the study's pipeline and by the ELO meta-training code, which runs in another environment.
"""
