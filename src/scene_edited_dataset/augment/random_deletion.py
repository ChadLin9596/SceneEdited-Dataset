import numpy as np
from collections import deque

import scene_point_etk.utils as scene_utils


def _get_neighbors(connectivity):

    if connectivity not in [6, 18, 26]:
        raise ValueError("Connectivity must be 6, 18, or 26")

    # fmt: off
    kernel_6 = np.array([
        [-1,  0,  0], [1, 0, 0],  # x axis
        [ 0, -1,  0], [0, 1, 0],  # y axis
        [ 0,  0, -1], [0, 0, 1],  # z axis
    ])

    kernel_18 = np.array([
        [-1, -1,  0], [-1,  1, 0], [1, -1,  0], [1, 1, 0],  # xy plane
        [-1,  0, -1], [-1,  0, 1], [1,  0, -1], [1, 0, 1],  # xz plane
        [ 0, -1, -1], [ 0, -1, 1], [0,  1, -1], [0, 1, 1],  # yz plane
    ])
    kernel_18 = np.vstack([kernel_6, kernel_18])

    kernel_26 = np.array([
        [-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
        [ 1, -1, -1], [ 1, -1, 1], [ 1, 1, -1], [ 1, 1, 1],
    ])
    kernel_26 = np.vstack([kernel_18, kernel_26])
    # fmt: on

    map_connectivity_to_kernel = {6: kernel_6, 18: kernel_18, 26: kernel_26}
    return map_connectivity_to_kernel[connectivity]


def _grow_voxel_cluster(
    vox,
    start_index,
    max_size=None,
    region_bounds=[(-np.inf, np.inf), (-np.inf, np.inf), (-np.inf, np.inf)],
    connectivity=18,
):

    neighbors = _get_neighbors(connectivity)

    # prepare a subset of vox: `candidiate_vox` and corresponding indices
    (x_min, x_max), (y_min, y_max), (z_min, z_max) = region_bounds
    # fmt: off
    valid_mask = (
        (vox[:, 0] >= x_min) & (vox[:, 0] <= x_max) &
        (vox[:, 1] >= y_min) & (vox[:, 1] <= y_max) &
        (vox[:, 2] >= z_min) & (vox[:, 2] <= z_max)
    )
    # fmt: on
    valid_inds = np.where(valid_mask)[0]
    valid_voxs = vox[valid_inds]

    # provided start_index is outside of region of interest
    if not np.isin(start_index, valid_inds):
        return np.empty(0, dtype=int)

    # vox -> index
    _map = {tuple(v): i for i, v in enumerate(valid_voxs)}

    sel_vox = vox[start_index]
    valid_start_index = np.nonzero(np.all(valid_voxs == sel_vox, axis=1))[0]
    assert len(valid_start_index) == 1
    valid_start_index = valid_start_index[0]

    valid_selective_indices = [valid_start_index]
    _visited = {valid_start_index}
    _queue = deque([valid_start_index])

    # BFS
    while _queue:

        if max_size and len(valid_selective_indices) >= max_size:
            break

        _idx = _queue.popleft()
        _vox = valid_voxs[_idx]

        for neighbor_offset in neighbors:

            neighbor_vox = tuple(_vox + neighbor_offset)
            if neighbor_vox not in _map:
                continue

            neighbor_idx = _map[neighbor_vox]
            if neighbor_idx in _visited:
                continue

            # a valid neighbor voxel that hasn't been visited yet
            _visited.add(neighbor_idx)
            valid_selective_indices.append(neighbor_idx)
            _queue.append(neighbor_idx)

    I = np.sort(valid_selective_indices)
    return valid_inds[I]


def random_grow_non_ground_clusters(
    voxels,
    voxel_size,
    # infer_ground_points_by_av2_log_id
    scene_id,
    ground_threshold=0.5,
    # clustering kwargs
    num_cluster=5,
    max_size=30000,
    connectivity=26,
    # misc
    return_details=False,
):

    _, ground_I = scene_utils.infer_ground_points_by_av2_log_id(
        scene_id,
        voxels * voxel_size + voxel_size / 2.0,  # center
        threshold=ground_threshold,
        return_indices=True,
    )

    valid_masks = np.ones(len(voxels), dtype=bool)
    valid_masks[ground_I] = False

    # early return: all ground points -> empty non ground cluster
    if np.sum(valid_masks) == 0:
        R = np.empty((0, 3), dtype=voxels.dtype)
        if return_details:
            return R, {}
        return R

    details = {}
    selective_indices = []
    for i in range(num_cluster):

        valid_voxels = voxels[valid_masks]
        start_index = np.random.choice(len(valid_voxels), 1)

        valid_cluster_ind = _grow_voxel_cluster(
            valid_voxels,
            start_index=start_index,
            max_size=max_size,
            connectivity=connectivity,
        )
        valid_indices = np.nonzero(valid_masks)[0]
        indices = valid_indices[valid_cluster_ind]
        valid_masks[indices] = False  # prevent duplicated selection

        # prevent selected all non-ground voxels
        if np.sum(valid_masks) == 0:
            break

        details[i] = indices
        selective_indices.extend(indices.tolist())

    I = np.sort(selective_indices)
    if return_details:
        return voxels[I], details
    return voxels[I]
