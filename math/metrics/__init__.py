"""UniMERNet inference and recognition metrics."""

__all__ = [
    "CorpusMetrics",
    "EditCounts",
    "SampleMetrics",
    "canonicalize_latex_tokens",
    "compute_corpus_metrics",
    "edit_counts",
    "evaluate_predictions",
    "tokenize_expression",
]


def __getattr__(name):
    """Load metric helpers lazily so ``python -m`` does not preload its target."""

    if name not in __all__:
        raise AttributeError(name)
    from . import unimernet_inference

    return getattr(unimernet_inference, name)
