"""One name that PennyLane 0.45.1 needs and that newer JAX no longer exports.

The network is meta-trained in one environment (JAX 0.9, the ELO authors') and used in another (the study's,
JAX 0.12). PennyLane 0.45.1, the version of the meta-training, calls ``jax.core.is_concrete(x)`` to tell
whether a tracer (the placeholder that ``jax.jit`` and ``jax.grad`` pass around while they record a function)
carries a known value. JAX 0.9 exports that function as ``jax.core.is_concrete``. JAX 0.12 no longer exports
it, so there every ``jit`` of the layer fails with an ``AttributeError``; the function itself is still in JAX,
unchanged, as ``jax._src.core.is_concrete``.

:func:`ensure_is_concrete` gives ``jax.core`` that name back **only when it is missing**, pointing at JAX's
own function, so both environments run the same predicate. In the meta-training environment it changes
nothing. ``quantamp.layer`` calls it before it imports PennyLane.

This reaches into a private module of JAX, which a new JAX version may change: the study pins JAX exactly, and
``test_jax_core_is_concrete_is_jaxs_own_function`` fails if the name moves. The only reader of
``jax.core.is_concrete`` in the study's environment is PennyLane (``pennylane/math/utils.py``).
"""

from __future__ import annotations

import jax
import jax._src.core


def _jax_has_is_concrete() -> bool:
    return hasattr(jax.core, "is_concrete")  # newer JAX raises AttributeError for the removed name


JAX_HAS_IS_CONCRETE = _jax_has_is_concrete()  # as JAX was when this module was first imported


def ensure_is_concrete() -> bool:
    """Give ``jax.core`` its ``is_concrete`` back if it is missing; True if it had to be added now."""
    if _jax_has_is_concrete():
        return False
    setattr(jax.core, "is_concrete", jax._src.core.is_concrete)  # noqa: B010  (no such name for a type checker)
    return True
