"""HunyuanVideo-Foley on Apple silicon with MLX: sound for a silent video."""
__version__ = "0.2.0"

__all__ = ["FoleyPipeline", "__version__"]


def __getattr__(name):
    if name == "FoleyPipeline":
        from .pipeline import FoleyPipeline
        return FoleyPipeline
    raise AttributeError(name)
