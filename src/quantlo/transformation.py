# The forward pass is that of celo2_optax (github.com/amoudgl/celo2), MIT License, Copyright (c) 2026 Abhinav
# Moudgil; the licence text and the other third-party parts are in THIRD_PARTY_NOTICES.md.
"""Celo2's update network with its second hidden layer replaced by the 4-qubit circuit.

Celo2 and ELO-Celo2 compute the update of every parameter entry with one small network (347 trainable values):

    30 features ──(248 values)──► 8 ──relu──► 8 ──(72 values)──► 8 ──relu──► 8 ──(27 values)──► 3 outputs
                  first layer                  second hidden layer            output layer

:class:`QuantCelo2Transformation` is the authors' ``celo2_optax.Celo2Transformation`` with one difference: the
second hidden layer, ``relu(o @ w1 + b1)``, becomes ``quantum_layer(o, q_scale, q_offset, q_theta)``
(:mod:`quantlo.layer`), which also has 72 trainable values and returns 8 numbers, each in [−1, 1]. No
activation follows it: the circuit is already non-linear and bounded. The network still has 248 + 72 + 27 = 347
values.

Everything else is inherited unchanged: the accumulators (momentum, second moment, Adafactor), the 30 input
features, the first and the output layer, Newton–Schulz orthogonalisation and the unit-RMS normalisation of the
update. So the class can be used wherever the reference is used, including the meta-training code of the ELO
authors, which builds the reference class and calls ``ff_mod.apply``.

**What is copied, and why it can be trusted.** Python gives no way to change one line in the middle of a
method, so :meth:`QuantCelo2Transformation._ff_mod` repeats the body of the reference's ``_ff_mod``
(``celo2_optax`` at the commit pinned in ``pyproject.toml``). The operations are the reference's, in the
reference's order (only the line breaks differ), except the two blocks marked ``THE ONE DIFFERENCE``.
``hidden="classical"`` runs the copied body with the reference's own second layer;
``tests/unit/test_quant_transformation.py`` checks that it then returns the reference's updates bit for bit,
for several configurations. That test is what makes the copy trustworthy: if the pinned reference ever
changes, it fails.

The weights of the quantum layer under Haiku are ``q_scale``, ``q_offset`` and ``q_theta`` (each ``[3, 8]``);
``w1`` and ``b1`` do not exist in quantum mode.
"""

from __future__ import annotations

import math
from typing import Any

import haiku as hk
import jax.numpy as jnp
import numpy as np
import optax
from celo2_optax import (
    Celo2Transformation,
    _safe_rsqrt,
    _second_moment_normalizer,
    factored_dims,
    orthogonalize_via_newton_schulz,
)
from jax import lax

from quantlo.layer import N_FEATURES, N_OUTPUTS, PARAM_SHAPES, quantum_layer

HIDDEN_KINDS = ("quantum", "classical")
QUANTUM_LAYER = 1  # the index of the layer the circuit replaces: 0 is the first layer, 2 the output layer


class QuantCelo2Transformation(Celo2Transformation):
    """The reference transformation with the quantum hidden layer (``hidden="quantum"``, the default) or, for
    the bit-for-bit check of the copied forward pass, with the reference's own layer (``hidden="classical"``).

    ``config`` is the reference's: ``orthogonalize``, ``bias_correction``, the decay rates, and so on. Quantum
    mode needs the network the circuit was designed for, ``ff_hidden_size=8`` and ``ff_hidden_layers=2``.
    """

    def __init__(self, theta: dict | None = None, hidden: str = "quantum", **config: Any) -> None:
        if hidden not in HIDDEN_KINDS:
            raise ValueError(f"hidden must be one of {HIDDEN_KINDS}, got {hidden!r}")
        super().__init__(theta=theta, **config)
        if hidden == "quantum":
            if self.ff_hidden_size != N_FEATURES:
                raise ValueError(f"the quantum layer needs ff_hidden_size={N_FEATURES}, got {self.ff_hidden_size}")
            if self.ff_hidden_layers != 2:
                raise ValueError(f"the quantum layer needs ff_hidden_layers=2, got {self.ff_hidden_layers}")
        self.hidden = hidden

    def _ff_mod(self, p, g, m, rms, fac_g, fac_vec_col, fac_vec_row):
        """The update of one tensor from its features. The reference's body; see the module docstring."""
        quantum = self.hidden == "quantum"

        if len(p.shape) == 0:
            p = jnp.expand_dims(p, 0)
            g = jnp.expand_dims(g, 0)
            m = jnp.expand_dims(m, 0)
            rms = jnp.expand_dims(rms, 0)
            fac_g = jnp.expand_dims(fac_g, 0)
            fac_vec_col = jnp.expand_dims(fac_vec_col, 0)
            fac_vec_row = jnp.expand_dims(fac_vec_row, 0)
            did_reshape = True
        else:
            did_reshape = False

        # --- the input features (reference) ---
        inps = []

        if self.with_g:
            inps.append(jnp.expand_dims(g, axis=-1))
        if self.with_grad_clip_feat:
            inps.append(jnp.expand_dims(jnp.clip(g, -0.1, 0.1), axis=-1))
        if self.with_p:
            inps.append(jnp.expand_dims(p, axis=-1))
        if self.with_m:
            inps.append(m)
        if self.with_rms:
            inps.append(rms)

        rsqrt = lax.rsqrt(rms + 1e-8)
        if self.with_rms_norm_g:
            inps.append(m * rsqrt)
        if self.with_rsqrt_rms:
            inps.append(rsqrt)
        if self.with_fac_norm_g:
            inps.append(fac_g)
        if self.with_rms_only_norm_g:
            inps.append(jnp.expand_dims(g, axis=-1) * rsqrt)

        factored_dim = factored_dims(g.shape)
        if factored_dim is not None:
            d1, d0 = factored_dim

            to_tile = [1] * (1 + len(g.shape))
            to_tile[d0] = g.shape[d0]
            row_feat = jnp.tile(jnp.expand_dims(fac_vec_row, axis=d0), to_tile)

            to_tile = [1] * (1 + len(g.shape))
            to_tile[d1] = g.shape[d1]
            col_feat = jnp.tile(jnp.expand_dims(fac_vec_col, axis=d1), to_tile)

            if self.with_fac_rms:
                inps.append(row_feat)
                inps.append(col_feat)
            if self.with_fac_rsqrt:
                inps.append(lax.rsqrt(row_feat + 1e-8))
                inps.append(lax.rsqrt(col_feat + 1e-8))

            if self.with_fac_mom_mult:
                reduced_d1 = d1 - 1 if d1 > d0 else d1
                row_col_mean = jnp.mean(fac_vec_row, axis=reduced_d1, keepdims=True)
                row_factor = _safe_rsqrt(fac_vec_row / (row_col_mean + 1e-9))
                col_factor = _safe_rsqrt(fac_vec_col)
                fac_mom_mult = m * jnp.expand_dims(row_factor, axis=d0) * jnp.expand_dims(col_factor, axis=d1)
                inps.append(fac_mom_mult)

        # --- the trainable values (reference, except the quantum layer's) ---
        last_size = sum([i.shape[-1] for i in inps])
        weights: list[Any] = []
        biases: list[Any] = []

        for wi, w in enumerate([self.ff_hidden_size] * self.ff_hidden_layers + [3]):
            stddev = 1.0 / np.sqrt(last_size)
            w_init = hk.initializers.TruncatedNormal(stddev=stddev)
            if quantum and wi == QUANTUM_LAYER:
                # THE ONE DIFFERENCE, part 1: this layer's 72 values are the circuit's, not a matrix and a bias.
                # The scale starts like a weight (1/sqrt(8)), the offset at zero like a bias, and the trainable
                # angles anywhere on the circle.
                inits: dict[str, Any] = {
                    "q_scale": w_init,
                    "q_offset": jnp.zeros,
                    "q_theta": hk.initializers.RandomUniform(-math.pi, math.pi),
                }
                weights.append(
                    {
                        name: hk.get_parameter(name, shape=shape, dtype=jnp.float32, init=inits[name])
                        for name, shape in PARAM_SHAPES.items()
                    }
                )
                biases.append(None)
                last_size = N_OUTPUTS
                continue
            if wi == 0:
                w1 = []
                for ii, i in enumerate(inps):
                    w1.append(hk.get_parameter(f"w{wi}__{ii}", shape=(i.shape[-1], w), dtype=jnp.float32, init=w_init))
                weights.append(w1)
            else:
                weights.append(hk.get_parameter(f"w{wi}", shape=(last_size, w), dtype=jnp.float32, init=w_init))
            biases.append(hk.get_parameter(f"b{wi}", shape=(w,), dtype=jnp.float32, init=jnp.zeros))
            last_size = w

        # --- the forward pass (reference, except the quantum layer) ---
        axis = list(range(len(p.shape)))[-2:]
        inp_stack = [_second_moment_normalizer(i, axis=axis) for i in inps] if self.normalize_input else inps

        o: Any = inp_stack
        for wi, (w, b) in enumerate(zip(weights, biases, strict=True)):
            if quantum and wi == QUANTUM_LAYER:
                # THE ONE DIFFERENCE, part 2: the reference computes act_fn(o @ w + b) here.
                o = quantum_layer(o, w["q_scale"], w["q_offset"], w["q_theta"])
                continue
            if wi == 0:
                o_tmp = jnp.zeros(o[0].shape[:-1] + w[0].shape[1:])
                for oi, oo in enumerate(o):
                    o_tmp = o_tmp + oo @ w[oi]
            else:
                o_tmp = o @ w
            o = o_tmp + jnp.broadcast_to(b, [*list(o_tmp.shape[0:-1]), o_tmp.shape[-1]])
            if wi != len(weights) - 1:
                o = self.act_fn(o)

        # --- from the three outputs to the update (reference) ---
        direction = o[..., 0]
        magnitude_param = o[..., 1]
        if self.aggregate_mag:
            magnitude_param = jnp.mean(magnitude_param)

        mag_param = jnp.exp(magnitude_param * self.exp_mult)
        param_scale = jnp.sqrt(jnp.mean(jnp.square(p)) + 1e-9)

        step = direction * (param_scale * mag_param) if self.param_scale_mult else direction * mag_param

        if self.orthogonalize and len(step.shape) >= 2:
            step = orthogonalize_via_newton_schulz(step, self.ns_coeffs, self.ns_iters, self.ns_eps)

        if self.normalize_output:
            step = _second_moment_normalizer(step, axis=axis)

        step = step * self.rmsmult

        step = step.reshape(p.shape)

        if self.precondition_output:
            norms = rms[..., -1]
            step = step * lax.rsqrt(norms + 1e-6)

        if did_reshape:
            step = jnp.squeeze(step, 0)

        return step


def scale_by_quant_celo2(theta: dict, **config: Any) -> optax.GradientTransformation:
    """The quantum variant as an Optax transformation, the counterpart of ``celo2_optax.scale_by_celo2``.

    ``theta`` is the tree :meth:`QuantCelo2Transformation.init_meta_params` returns (or a meta-trained one);
    ``config`` goes to :class:`QuantCelo2Transformation`. Like the reference it returns the raw update
    direction: the learning rate, weight decay and clipping are chained around it by the caller.
    """
    transformation = QuantCelo2Transformation(theta=theta, **config)

    def init_fn(params: Any) -> Any:
        return transformation.init(params)

    def update_fn(updates: Any, state: Any, params: Any = None, **kwargs: Any) -> Any:
        return transformation.update(updates, state, params)

    return optax.GradientTransformation(init_fn, update_fn)


__all__ = ["HIDDEN_KINDS", "QuantCelo2Transformation", "scale_by_quant_celo2"]
