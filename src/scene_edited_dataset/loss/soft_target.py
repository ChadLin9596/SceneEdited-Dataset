import numpy as np

import py_utils.utils_minkowski as utils_minkowski
import py_utils.utils_segmentation as utils_segmentation


def _estimate_distances(A, B, A_idx, B_idx):

    D = A[A_idx] - B[B_idx]  # (B, 3)
    D = np.linalg.norm(D, axis=-1)  # (B)
    return D


def _map_distance_to_weight(distances, cutoff_distance=5):
    distances = np.minimum(distances, cutoff_distance)
    weights = np.cos(np.pi * distances / 2 / cutoff_distance) ** 2
    weights = np.clip(weights, 0, 1)
    return weights


def soft_targets(A, B, base_kernel_size=7, cutoff_distance=5):

    if len(B) == 0:
        return np.zeros(len(A), dtype=np.float64)

    kg = utils_minkowski.get_cube_kernel_generator(base_kernel_size)
    A_inds, B_inds = utils_minkowski.sparse_tensor_map(A, B, kg)

    weights = np.zeros(len(A), dtype=np.float64)
    if len(A_inds) == 0:
        return weights

    I = np.argsort(A_inds)
    A_inds = A_inds[I]
    B_inds = B_inds[I]

    distances = _estimate_distances(A, B, A_inds, B_inds)
    A_ind_weights = _map_distance_to_weight(
        distances,
        cutoff_distance=cutoff_distance,
    )

    # segmented operation
    splits = np.nonzero(np.diff(A_inds) > 0)[0] + 1
    splits = np.r_[0, splits, len(A_inds)]
    splits = np.unique(splits)
    A_ind_weights = utils_segmentation.segmented_max(
        A_ind_weights,
        s_ind=splits[:-1],
        e_ind=splits[1:],
    )
    weights[A_inds[splits[:-1]]] = A_ind_weights
    return weights


def hard_targets(A, B):

    if len(B) == 0:
        return np.zeros(len(A), dtype=np.float64)

    M = utils_minkowski.A_occupied_by_B(A, B)

    weights = np.zeros(len(A), dtype=np.float64)
    weights[M] = 1
    return weights
