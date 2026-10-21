import os
import argparse
import shutil
import py_utils.utils as utils
import scene_edited_dataset.dataset as datasets


def main(scene_id, version, overwrite=False):

    scene = datasets.SingleScene(
        scene_id,
        version=version,
        conf_level=1.0,
    )

    if overwrite:
        paths = [
            # scene._cached_root_img,
            scene._cached_root_edited,
            scene._cached_root_vision,
        ]
        for path in paths:
            if not os.path.exists(path):
                print(f"Skipped {path}")
                continue
            print(f"removed {path}")
            shutil.rmtree(path, ignore_errors=False)

        files = []
        for path in files:
            if not os.path.exists(path):
                print(f"Skipped {path}")
                continue
            print(f"removed {path}")
            os.remove(path)

    scene._cached_DA_info()
    scene._cached_VGGT_info()
    scene._cached_DUST3R_info()
    scene._cached_MAST3R_info()
    scene._cached_YOLO26_info()
    scene._cached_COLMAP_info()
    scene._cached_MapAnything_info()
    scene._cached_YOLO26_semantic_info()
    # scene.deleted_mesh()
    # scene.unchanged_nonground_meshes()
    # scene.unchanged_ground_mesh()

    N = len(scene)

    prog = utils.ProgressTimer()
    prog.tic(N)
    for idx in range(N):

        scene.get_unchanged_vox_nearest_center(idx)
        scene.get_unchanged_vox_nearest_center_rgb(idx)
        scene.get_added_vox_nearest_center(idx)
        scene.get_added_vox_nearest_center_rgb(idx)
        scene.get_deleted_vox_nearest_center(idx)
        scene.get_deleted_vox_nearest_center_rgb(idx)
        scene.get_missed_change_map(idx)
        scene.get_outdated_change_map(idx)
        scene.get_RGB_img(idx)
        scene.get_VGGT_xyz(idx)
        scene.get_MASt3R_xyz(idx)
        scene.get_DUSt3R_xyz(idx)
        scene.get_mapany_xyz(idx)
        scene.get_COLMAP_xyz(idx)
        scene.get_DA_xyz(idx)
        scene.get_DA_sky(idx)
        scene.get_yolo_car(idx)
        scene.get_yolo_semantic(idx)
        scene.get_visible_origin_lidar_sweeps_xyz(idx, ratio=1.0)
        scene.get_visible_edited_lidar_sweeps_xyz(idx, ratio=1.0)
        scene.get_visible_origin_lidar_sweeps_xyz(idx, ratio=0.1)
        scene.get_visible_edited_lidar_sweeps_xyz(idx, ratio=0.1)
        scene.get_visible_origin_lidar_sweeps_indices(idx, ratio=1.0)
        scene.get_visible_origin_lidar_sweeps_indices(idx, ratio=0.1)

        prog.toc()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("scene_id", type=str)
    parser.add_argument("--version", type=str)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    main(args.scene_id, args.version, overwrite=args.overwrite)
