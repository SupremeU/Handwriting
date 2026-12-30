"""Deterministic class-balanced validation split for Content Score."""

from hashlib import sha256


VALIDATION_SAMPLES_PER_CLASS = 10
VALIDATION_SPLIT_SEED = 1001


def split_content_test_indices(
    labels,
    sample_writers,
    writer_ids,
    num_classes,
    *,
    seed=VALIDATION_SPLIT_SEED,
):
    """Select ten distinct writers per class for validation; train on the rest."""
    if len(labels) != len(sample_writers):
        raise ValueError("Content labels and writer indices have different lengths")
    grouped = [[] for _ in range(num_classes)]
    for index, (label, writer_index) in enumerate(zip(labels, sample_writers)):
        label = int(label)
        writer_id = str(writer_ids[int(writer_index)])
        rank = sha256(f"{seed}:{label}:{writer_id}".encode("utf-8")).digest()
        grouped[label].append((rank, writer_id, index))

    validation_indices = []
    for label, candidates in enumerate(grouped):
        selected_writers = set()
        for _, writer_id, index in sorted(candidates):
            if writer_id in selected_writers:
                continue
            validation_indices.append(index)
            selected_writers.add(writer_id)
            if len(selected_writers) == VALIDATION_SAMPLES_PER_CLASS:
                break
        if len(selected_writers) != VALIDATION_SAMPLES_PER_CLASS:
            raise ValueError(
                f"Content class {label} has only {len(selected_writers)} "
                "distinct writers for validation"
            )

    validation_indices.sort()
    validation_set = set(validation_indices)
    target_train_indices = [
        index for index in range(len(labels)) if index not in validation_set
    ]
    assert len(validation_indices) == num_classes * VALIDATION_SAMPLES_PER_CLASS
    return validation_indices, target_train_indices
