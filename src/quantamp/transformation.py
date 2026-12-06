# The forward pass is that of celo2_optax (github.com/amoudgl/celo2), MIT License, Copyright (c) 2026 Abhinav
# Moudgil; the licence text and the other third-party parts are in THIRD_PARTY_NOTICES.md.
"""ELO-Celo2's update network with its second hidden layer replaced by the amplitude-loading circuit.

Celo2 and ELO-Celo2 compute the update of every parameter entry with one small network (347 trainable values):

    30 features ──(248 values)──► 8 ──relu──► 8 ──(72 values)──► 8 ──relu──► 8 ──(27 values)──► 3 outputs
                  first layer                  second hidden layer            output layer

:class:`AmpCelo2Transformation` is the authors' ``celo2_optax.Celo2Transformation`` with one difference: the
second hidden layer, ``relu(o @ w1 + b1)``, becomes ``amplitude_layer(o, q_theta)`` (:mod:`quantamp.layer`):
the eight values are loaded as the amplitudes of four qubits, pass a Hadamard and one layer of four trainable
rotations, and the circuit, executed by PennyLane, returns 8 numbers in [−1, 1]. No activation follows it. The
network has 248 + 4 + 27 = 279 values.

Everything else is inherited unchanged: the accumulators, the 30 input features, the first and the output layer,
Newton–Schulz orthogonalisation and the unit-RMS normalisation of the update. So the class can be used wherever
the reference is used, including the meta-training code of the ELO authors.

**What is copied, and why it can be trusted.** Python gives no way to change one line in the middle of a
method, so :meth:`AmpCelo2Transformation._ff_mod` repeats the body of the reference's ``_ff_mod``
(``celo2_optax`` at the commit pinned in ``pyproject.toml``), as the study's ``quantlo.transformation`` does
for Quant-ELO-Celo2; this file was derived from that copy, and only the two blocks marked ``THE ONE
DIFFERENCE`` differ from it. ``hidden="classical"`` runs the copied body with the reference's own second layer;
``experiments/quant_amp/tests/test_quantamp_transformation.py`` checks that it then returns the reference's
updates bit for bit. That test is what makes the copy trustworthy.

The weight of the amplitude layer under Haiku is ``q_theta`` (shape ``[4]``); ``w1`` and ``b1`` do not exist.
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

from quantamp.layer import N_FEATURES, N_OUTPUTS, PARAM_SHAPES, amplitude_layer

HIDDEN_KINDS = ("amplitude", "classical")
AMPLITUDE_LAYER = 1  # the index of the layer the circuit replaces: 0 is the first layer, 2 the output layer


class AmpCelo2Transformation(Celo2Transformation):
    """The reference transformation with the amplitude layer (``hidden="amplitude"``, the default) or, for the
    bit-for-bit check of the copied forward pass, with the reference's own layer (``hidden="classical"``).

    ``config`` is the reference's. Amplitude mode needs the network the circuit was designed for,
    ``ff_hidden_size=8`` and ``ff_hidden_layers=2``.
    """

    def __init__(self, theta: dict | None = None, hidden: str = "amplitude", **config: Any) -> None:
        if hidden not in HIDDEN_KINDS:
            raise ValueError(f"hidden must be one of {HIDDEN_KINDS}, got {hidden!r}")
        super().__init__(theta=theta, **config)
        if hidden == "amplitude":
            if self.ff_hidden_size != N_FEATURES:
                raise ValueError(f"the amplitude layer needs ff_hidden_size={N_FEATURES}, got {self.ff_hidden_size}")
            if self.ff_hidden_layers != 2:
                raise ValueError(f"the amplitude layer needs ff_hidden_layers=2, got {self.ff_hidden_layers}")
        self.hidden = hidden

    def _ff_mod(self, p, g, m, rms, fac_g, fac_vec_col, fac_vec_row):
        """The update of one tensor from its features. The reference's body; see the module docstring."""
        amplitude = self.hidden == "amplitude"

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

        # --- the trainable values (reference, except the amplitude layer's) ---
        last_size = sum([i.shape[-1] for i in inps])
        weights: list[Any] = []
        biases: list[Any] = []

        for wi, w in enumerate([self.ff_hidden_size] * self.ff_hidden_layers + [3]):
            stddev = 1.0 / np.sqrt(last_size)
            w_init = hk.initializers.TruncatedNormal(stddev=stddev)
            if amplitude and wi == AMPLITUDE_LAYER:
                # THE ONE DIFFERENCE, part 1: this layer's values are the circuit's 4 rotation angles, not a
                # matrix and a bias. They start anywhere on the circle, like Quant-ELO-Celo2's angles.
                weights.append(
                    {
                        "q_theta": hk.get_parameter(
                            "q_theta",
                            shape=PARAM_SHAPES["q_theta"],
                            dtype=jnp.float32,
                            init=hk.initializers.RandomUniform(-math.pi, math.pi),
                        )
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

        # --- the forward pass (reference, except the amplitude layer) ---
        axis = list(range(len(p.shape)))[-2:]
        inp_stack = [_second_moment_normalizer(i, axis=axis) for i in inps] if self.normalize_input else inps

        o: Any = inp_stack
        for wi, (w, b) in enumerate(zip(weights, biases, strict=True)):
            if amplitude and wi == AMPLITUDE_LAYER:
                # THE ONE DIFFERENCE, part 2: the reference computes act_fn(o @ w + b) here. The eight values
                # are loaded as amplitudes and the circuit runs in PennyLane (quantamp.layer); no activation.
                o = amplitude_layer(o, w["q_theta"])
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


def scale_by_amp_celo2(theta: dict, **config: Any) -> optax.GradientTransformation:
    """The amplitude variant as an Optax transformation, the counterpart of ``celo2_optax.scale_by_celo2``.

    Like the reference it returns the raw update direction: the learning rate, weight decay and clipping are
    chained around it by the caller.
    """
    transformation = AmpCelo2Transformation(theta=theta, **config)

    def init_fn(params: Any) -> Any:
        return transformation.init(params)

    def update_fn(updates: Any, state: Any, params: Any = None, **kwargs: Any) -> Any:
        return transformation.update(updates, state, params)

    return optax.GradientTransformation(init_fn, update_fn)


__all__ = ["AMPLITUDE_LAYER", "HIDDEN_KINDS", "AmpCelo2Transformation", "scale_by_amp_celo2"]
