"""One function that PennyLane 0.45.1 needs and that newer JAX no longer has.

The network is meta-trained in one environment (JAX 0.9, the ELO authors') and used in another (the study's,
JAX 0.12). PennyLane 0.45.1, the version of the meta-training, asks ``jax.core.is_concrete(x)`` to tell a
value from a tracer (a placeholder that ``jax.jit`` and ``jax.grad`` pass around while they record a
function). JAX removed that function after 0.9, so under JAX 0.12 the circuit cannot be traced: every
``jit`` of the layer fails with an ``AttributeError``.

:func:`ensure_is_concrete` puts the function back **only when JAX lacks it**; in the meta-training environment
it changes nothing. The definition is the one JAX had: a value is concrete when it is not a tracer.
``quantamp.layer`` calls it before it imports PennyLane.
"""

from __future__ import annotations

from typing import Any

import jax


def _jax_has_is_concrete() -> bool:
    return hasattr(jax.core, "is_concrete")  # newer JAX raises AttributeError for the removed name


JAX_HAS_IS_CONCRETE = _jax_has_is_concrete()  # as JAX was when this module was first imported


def _is_concrete(x: Any) -> bool:
    """True for a value, False for a tracer of ``jit``, ``grad`` or ``vmap``."""
    return not isinstance(x, jax.core.Tracer)


_is_concrete._added_by_quantamp = True  # type: ignore[attr-defined]  # so that a test can tell which one is in use


def ensure_is_concrete() -> bool:
    """Give ``jax.core`` its ``is_concrete`` back if it is missing; True if it had to be added now."""
    if _jax_has_is_concrete():
        return False
    setattr(jax.core, "is_concrete", _is_concrete)  # noqa: B010  (the name does not exist for a type checker)
    return True
