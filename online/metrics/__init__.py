from importlib import import_module


_EXPORTS = {
    "ContentImageDataset": ".content_score",
    "ContentScore": ".content_score",
    "ContentTrainBatches": ".content_score",
    "GeneratedContentImageDataset": ".content_score",
    "build_content_classifier": ".content_score",
    "evaluate_content_score": ".content_score",
    "train_content_classifier": ".content_score",
    "DTWResult": ".dtw",
    "DTWSummary": ".dtw",
    "dtw_distance": ".dtw",
    "evaluate_dtw": ".dtw",
    "GeneratedImageGrid": ".generated_grid",
    "GeneratedStyleImageDataset": ".style_score",
    "StyleImageDataset": ".style_score",
    "StyleScore": ".style_score",
    "build_style_classifier": ".style_score",
    "evaluate_style_score": ".style_score",
    "train_style_classifier": ".style_score",
}


__all__ = (
    "DTWResult",
    "DTWSummary",
    "GeneratedImageGrid",
    "StyleScore",
    "ContentScore",
    "StyleImageDataset",
    "GeneratedStyleImageDataset",
    "ContentImageDataset",
    "ContentTrainBatches",
    "GeneratedContentImageDataset",
    "build_style_classifier",
    "build_content_classifier",
    "dtw_distance",
    "train_style_classifier",
    "train_content_classifier",
    "evaluate_style_score",
    "evaluate_content_score",
    "evaluate_dtw",
)


def __getattr__(name):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
