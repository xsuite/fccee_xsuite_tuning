"""FCC-ee tuning and commissioning with Xsuite."""

from ._version import __version__

__all__ = ['CommissioningRunConfig', 'run_commissioning']


def __getattr__(name):
    # Keep lightweight imports such as progress_log independent of Xsuite.
    if name in __all__:
        from .commissioning import commissioning_run
        return getattr(commissioning_run, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
