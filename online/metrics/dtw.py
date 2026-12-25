"""Dynamic Time Warping for online handwriting trajectories.

The default definition follows the evaluation protocol used by SDT
(Dai et al., CVPR 2023, Appendix A.1.1):

* compare pen coordinates with the Euclidean point cost;
* sum costs along the optimal monotonic alignment;
* normalize each sample by the ground-truth trajectory length;
* average the per-sample normalized scores.

References:

* Sakoe and Chiba, "Dynamic Programming Algorithm Optimization for
  Spoken Word Recognition", IEEE TASSP, 1978.
* Berndt and Clifford, "Using Dynamic Time Warping to Find Patterns in
  Time Series", KDD Workshop, 1994.
* Dai et al., "Disentangling Writer and Character Styles for Handwriting
  Generation", CVPR 2023, Appendix A.1.1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class DTWResult:
    """Result for one generated/reference trajectory pair."""

    distance: float
    normalized_distance: float
    generated_length: int
    reference_length: int
    alignment_path: np.ndarray | None = None


@dataclass(frozen=True)
class DTWSummary:
    """Aggregated DTW scores for a batch of trajectory pairs."""

    mean_distance: float
    mean_normalized_distance: float
    std_normalized_distance: float
    num_samples: int
    distances: np.ndarray
    normalized_distances: np.ndarray


def _as_points(sequence, *, cumulative: bool) -> np.ndarray:
    points = np.asarray(sequence, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 2:
        raise ValueError(
            "A trajectory must have shape [N, D] with D >= 2, "
            f"got {points.shape}"
        )
    if points.shape[0] == 0:
        raise ValueError("Trajectories must contain at least one point")
    if not np.isfinite(points[:, :2]).all():
        raise ValueError("Trajectory coordinates contain NaN or infinity")

    points = points[:, :2]
    if cumulative:
        points = np.cumsum(points, axis=0)
    return points


def _pairwise_euclidean(
    generated: np.ndarray,
    reference: np.ndarray,
    *,
    squared: bool,
) -> np.ndarray:
    difference = generated[:, None, :] - reference[None, :, :]
    cost = np.einsum("ijk,ijk->ij", difference, difference)
    if squared:
        return cost
    return np.sqrt(cost)


def dtw_distance(
    generated,
    reference,
    *,
    cumulative: bool = False,
    normalize: bool = True,
    window: int | None = None,
    squared: bool = False,
    return_path: bool = False,
) -> DTWResult:
    """Compute DTW distance between one generated and one reference trajectory.

    Args:
        generated: Generated trajectory of shape [N, D], D >= 2.
        reference: Ground-truth trajectory of shape [M, D], D >= 2.
        cumulative: When true, interpret the first two columns as relative
            displacements and convert both sequences to absolute coordinates
            with a cumulative sum.
        normalize: Divide the accumulated DTW cost by the reference length,
            matching SDT Appendix A.1.1.
        window: Optional Sakoe-Chiba band radius in sequence steps. None
            allows unrestricted alignment.
        squared: Use squared Euclidean point cost. Defaults to Euclidean.
        return_path: Return the optimal alignment indices as an [L, 2]
            integer array in alignment_path.

    Returns:
        A DTWResult containing raw and length-normalized distances.
    """

    generated_points = _as_points(generated, cumulative=cumulative)
    reference_points = _as_points(reference, cumulative=cumulative)
    generated_length = generated_points.shape[0]
    reference_length = reference_points.shape[0]

    if window is not None:
        if window < 0:
            raise ValueError(f"window must be non-negative, got {window}")
        if abs(generated_length - reference_length) > window:
            raise ValueError(
                "The Sakoe-Chiba window is too small for the sequence "
                f"lengths ({generated_length} and {reference_length})"
            )

    point_cost = _pairwise_euclidean(
        generated_points, reference_points, squared=squared
    ).tolist()
    previous = [np.inf] * (reference_length + 1)
    previous[0] = 0.0
    backpointers = (
        [bytearray(reference_length + 1) for _ in range(generated_length + 1)]
        if return_path
        else None
    )

    for generated_index in range(1, generated_length + 1):
        current = [np.inf] * (reference_length + 1)
        row_cost = point_cost[generated_index - 1]
        if window is None:
            reference_start = 1
            reference_end = reference_length
        else:
            reference_start = max(1, generated_index - window)
            reference_end = min(
                reference_length, generated_index + window
            )

        for reference_index in range(reference_start, reference_end + 1):
            diagonal = previous[reference_index - 1]
            vertical = previous[reference_index]
            horizontal = current[reference_index - 1]

            if diagonal <= vertical and diagonal <= horizontal:
                best = diagonal
                step = 1
            elif vertical <= horizontal:
                best = vertical
                step = 2
            else:
                best = horizontal
                step = 3

            current[reference_index] = (
                row_cost[reference_index - 1] + best
            )
            if backpointers is not None:
                backpointers[generated_index][reference_index] = step
        previous = current

    distance = float(previous[reference_length])
    if not np.isfinite(distance):
        raise ValueError("No valid DTW alignment exists for the given window")

    alignment_path = None
    if backpointers is not None:
        generated_index = generated_length
        reference_index = reference_length
        path = []
        while generated_index > 0 and reference_index > 0:
            path.append(
                (generated_index - 1, reference_index - 1)
            )
            step = backpointers[generated_index][reference_index]
            if step == 1:
                generated_index -= 1
                reference_index -= 1
            elif step == 2:
                generated_index -= 1
            elif step == 3:
                reference_index -= 1
            else:
                break
        alignment_path = np.asarray(path[::-1], dtype=np.int64)

    normalized_distance = (
        distance / reference_length if normalize else distance
    )
    return DTWResult(
        distance=distance,
        normalized_distance=float(normalized_distance),
        generated_length=generated_length,
        reference_length=reference_length,
        alignment_path=alignment_path,
    )


def _as_batch(sequences) -> list:
    if isinstance(sequences, np.ndarray):
        if sequences.ndim == 2:
            return [sequences]
        if sequences.ndim == 3:
            return [sequences[index] for index in range(len(sequences))]
        raise ValueError(
            "A sequence batch must have shape [B, N, D] or be a list of "
            f"[N, D] arrays, got {sequences.shape}"
        )
    if isinstance(sequences, (list, tuple)):
        return list(sequences)
    raise TypeError(
        "Expected a sequence batch as a NumPy array or a sequence of "
        f"trajectories, got {type(sequences).__name__}"
    )


def _as_lengths(lengths, batch_size: int, name: str) -> list[int | None]:
    if lengths is None:
        return [None] * batch_size
    if hasattr(lengths, "detach"):
        lengths = lengths.detach().cpu().tolist()
    elif isinstance(lengths, np.ndarray):
        lengths = lengths.tolist()
    lengths = list(lengths)
    if len(lengths) != batch_size:
        raise ValueError(
            f"{name} has {len(lengths)} entries, expected {batch_size}"
        )
    return [int(length) for length in lengths]


def _trim_sequence(sequence, length: int | None, name: str) -> np.ndarray:
    array = np.asarray(sequence)
    if length is None:
        return array
    if length < 0 or length > array.shape[0]:
        raise ValueError(
            f"Invalid {name} length {length} for sequence of length "
            f"{array.shape[0]}"
        )
    return array[:length]


def evaluate_dtw(
    generated: Iterable,
    reference: Iterable,
    *,
    generated_lengths=None,
    reference_lengths=None,
    cumulative: bool = False,
    normalize: bool = True,
    window: int | None = None,
    squared: bool = False,
) -> DTWSummary:
    """Compute SDT-style normalized DTW over a batch of trajectories.

    Generated and reference may be three-dimensional padded arrays
    [B, N, D] or lists of variable-length [N, D] arrays. When padded
    arrays are supplied, pass the corresponding valid lengths through
    generated_lengths and reference_lengths.
    """

    generated_batch = _as_batch(generated)
    reference_batch = _as_batch(reference)
    if len(generated_batch) != len(reference_batch):
        raise ValueError(
            "Generated and reference batches must have the same size: "
            f"{len(generated_batch)} != {len(reference_batch)}"
        )
    if not generated_batch:
        raise ValueError("Cannot evaluate an empty batch")

    batch_size = len(generated_batch)
    generated_lengths = _as_lengths(
        generated_lengths, batch_size, "generated_lengths"
    )
    reference_lengths = _as_lengths(
        reference_lengths, batch_size, "reference_lengths"
    )

    results = []
    for index in range(batch_size):
        generated_sequence = _trim_sequence(
            generated_batch[index],
            generated_lengths[index],
            "generated",
        )
        reference_sequence = _trim_sequence(
            reference_batch[index],
            reference_lengths[index],
            "reference",
        )
        results.append(
            dtw_distance(
                generated_sequence,
                reference_sequence,
                cumulative=cumulative,
                normalize=normalize,
                window=window,
                squared=squared,
            )
        )

    distances = np.asarray(
        [result.distance for result in results], dtype=np.float64
    )
    normalized_distances = np.asarray(
        [result.normalized_distance for result in results],
        dtype=np.float64,
    )
    return DTWSummary(
        mean_distance=float(distances.mean()),
        mean_normalized_distance=float(normalized_distances.mean()),
        std_normalized_distance=float(normalized_distances.std()),
        num_samples=batch_size,
        distances=distances,
        normalized_distances=normalized_distances,
    )
