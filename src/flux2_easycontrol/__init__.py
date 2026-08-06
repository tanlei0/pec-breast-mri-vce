"""Reference-conditioned FLUX.2 utilities used by PEC VCE."""

__all__ = [
    "install_easycontrol_processors",
    "load_easycontrol_processors",
    "save_easycontrol_processors",
]


def __getattr__(name: str):
    """Load Diffusers-dependent helpers only when they are explicitly used."""
    if name in __all__:
        from . import easycontrol_processors

        return getattr(easycontrol_processors, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
