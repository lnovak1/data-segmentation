"""Shared check of an implementation against its port: has it every method, with the same parameters?

A port (``application/ports.py``) is a ``typing.Protocol``, and a Protocol is not checked while the
program runs. A method missing from an adapter, or a parameter with another name, shows up only on the
day a use case calls it. The fakes of ``fakes.py`` and the adapters that read the disk
(``LocalDataFolder``, ``SystemClock``) are tested here against the port they stand for, so that none
of them can drift away from it. (``test_infrastructure_repositories.py`` has the same check, written
inline, for the SQL classes.)

A test module imports the function::

    from port_support import assert_has_every_method
"""

import inspect


def assert_has_every_method(port, implementation) -> None:
    """Fail unless ``implementation`` has each public method of the Protocol ``port``, same parameters.

    The methods compared are the functions of the Protocol whose names do not start with ``_`` (plus
    ``__enter__`` and ``__exit__``, which a unit of work needs). For each, the parameters must have the
    same names and kinds (positional or keyword-only), ``self`` included.
    """
    methods = {name: member for name, member in vars(port).items()
               if inspect.isfunction(member) and (not name.startswith("_") or name in ("__enter__", "__exit__"))}
    assert methods, f"{port.__name__} has no methods: is it the right class?"
    for name, method in methods.items():
        assert hasattr(implementation, name), f"{implementation.__name__} has no {name}"
        expected = [(p.name, p.kind) for p in inspect.signature(method).parameters.values()]
        found = [(p.name, p.kind) for p in inspect.signature(getattr(implementation, name)).parameters.values()]
        assert found == expected, f"{implementation.__name__}.{name}"
