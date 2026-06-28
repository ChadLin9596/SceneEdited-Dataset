import torch
import numpy as np
import py_utils.utils
import scene_point_etk.argoverse2 as argoverse2

# from . import da3 as depth_any_v3  # depth any thing v3
# import scene_edited_vggt           # vggt
# import scene_edited_dust3r         # dust3r
# import scene_edited_mast3r         # mast3r
# import ultralytics                 # yolo


def _prepare_chunk_indices(iterable_objs, chunk_size=5, min_chunk_size=2):

    # chunkify
    indices = np.arange(0, len(iterable_objs), chunk_size)
    indices = np.r_[indices, len(iterable_objs)]

    chunksize = np.diff(indices)
    valid = chunksize >= min_chunk_size
    valid = np.r_[valid, True]  # the last index is preserved
    valid[0] = True  # the first index is preserved

    # drop indices to combine too small chunks
    indices = indices[valid]

    return indices


#############################
# HARDCODED CAMERA SEQUENCE #
#############################

_CAMERAS = ["ring_front_left"]


def _hardcoded_camera_DA3(scene_id):

    global _CAMERAS

    cam_seq = argoverse2.CameraSequence(scene_id, cameras=_CAMERAS)

    for cam in _CAMERAS:
        # how depth anything resize/crop original image
        img_seq = cam_seq.get_a_camera(cam)
        img_seq = img_seq.resize(392, 518)
        cam_seq.set_a_camera(img_seq)

        I = py_utils.utils.sample_from_trajectory(
            img_seq.xyz,
            img_seq.quaternion,
            delta_pos=1.5,
            delta_angle=np.deg2rad(2),
        )
        img_seq = img_seq[I]
        cam_seq.set_a_camera(img_seq)

    return cam_seq


def _hardcoded_camera_vggt(scene_id):

    global _CAMERAS

    cam_seq = argoverse2.CameraSequence(scene_id, cameras=_CAMERAS)

    for cam in _CAMERAS:
        # how VGGT resize/crop original image
        img_seq = cam_seq.get_a_camera(cam)
        img_seq = img_seq.resize(392, 518)
        cam_seq.set_a_camera(img_seq)

        I = py_utils.utils.sample_from_trajectory(
            img_seq.xyz,
            img_seq.quaternion,
            delta_pos=1.5,
            delta_angle=np.deg2rad(2),
        )
        img_seq = img_seq[I]
        cam_seq.set_a_camera(img_seq)

    return cam_seq


def _hardcoded_camera_dust3r(scene_id):

    global _CAMERAS

    cam_seq = argoverse2.CameraSequence(scene_id, cameras=_CAMERAS)

    for cam in _CAMERAS:
        # how DUST3R resize/crop original image
        img_seq = cam_seq.get_a_camera(cam)
        img_seq = img_seq.resize(388, 512)
        img_seq = img_seq.center_crop(384, 512)
        cam_seq.set_a_camera(img_seq)

        I = py_utils.utils.sample_from_trajectory(
            img_seq.xyz,
            img_seq.quaternion,
            delta_pos=1.5,
            delta_angle=np.deg2rad(2),
        )
        img_seq = img_seq[I]
        cam_seq.set_a_camera(img_seq)

    return cam_seq


def _hardcoded_camera_mast3r(scene_id):

    global _CAMERAS

    cam_seq = argoverse2.CameraSequence(scene_id, cameras=_CAMERAS)

    for cam in _CAMERAS:
        # how MAST3R resize/crop original image
        img_seq = cam_seq.get_a_camera(cam)
        img_seq = img_seq.resize(388, 512)
        img_seq = img_seq.center_crop(384, 512)
        cam_seq.set_a_camera(img_seq)

        I = py_utils.utils.sample_from_trajectory(
            img_seq.xyz,
            img_seq.quaternion,
            delta_pos=1.5,
            delta_angle=np.deg2rad(2),
        )
        img_seq = img_seq[I]
        cam_seq.set_a_camera(img_seq)

    return cam_seq


def _hardcoded_camera_yolo26(scene_id):

    global _CAMERAS

    cam_seq = argoverse2.CameraSequence(scene_id, cameras=_CAMERAS)

    for cam in _CAMERAS:
        # how VGGT resize/crop original image
        img_seq = cam_seq.get_a_camera(cam)
        img_seq = img_seq.resize(484, 640)
        cam_seq.set_a_camera(img_seq)

        I = py_utils.utils.sample_from_trajectory(
            img_seq.xyz,
            img_seq.quaternion,
            delta_pos=1.5,
            delta_angle=np.deg2rad(2),
        )
        img_seq = img_seq[I]
        cam_seq.set_a_camera(img_seq)

    return cam_seq


##########
# GETTER #
##########


def _get_depth_from_DA3(scene_id):

    from . import da3 as depth_any_v3

    results = {}

    camera_seq = _hardcoded_camera_DA3(scene_id)
    for img_seq in camera_seq.list_image_sequences():

        rgb_images = [img_seq.get_an_image(i) for i in range(len(img_seq))]
        depths = depth_any_v3.inference_depth(rgb_images)
        results[img_seq.camera] = depths

    depth_any_v3.clear_model()
    return results


def _get_sky_from_DA3(scene_id):

    from . import da3 as depth_any_v3

    results = {}

    camera_seq = _hardcoded_camera_DA3(scene_id)
    for img_seq in camera_seq.list_image_sequences():

        rgb_images = [img_seq.get_an_image(i) for i in range(len(img_seq))]
        skies = depth_any_v3.inference_sky(rgb_images)
        results[img_seq.camera] = skies

    depth_any_v3.clear_model()
    return results


def _get_info_from_vggt(scene_id):

    import scene_edited_vggt

    results = {}

    camera_seq = _hardcoded_camera_vggt(scene_id)
    for img_seq in camera_seq.list_image_sequences():

        indices = _prepare_chunk_indices(img_seq)

        rs = {
            "dense_pts3d": [],
            "dense_confs": [],
        }
        H, W = img_seq.figsize
        for start, end in zip(indices[:-1], indices[1:]):
            rgb_images = [img_seq.get_an_image(i) for i in range(start, end)]
            rgb_images = [img[..., :3] / 255.0 for img in rgb_images]
            rgb_images = np.stack(rgb_images, axis=0)
            rgb_images = torch.from_numpy(rgb_images).permute(0, 3, 1, 2)
            rgb_images = rgb_images.cuda().float()

            N = len(rgb_images)
            info = scene_edited_vggt.get_reconstruction_from_images(rgb_images)
            rs["dense_pts3d"].append(info["dense_pts3d"].reshape(N, H, W, 3))
            rs["dense_confs"].append(info["dense_confs"].reshape(N, H, W))

        rs = {k: np.concatenate(v, axis=0) for k, v in rs.items()}
        results[img_seq.camera] = rs

    scene_edited_vggt._clear_model()
    return results


def _get_info_from_mast3r(scene_id):

    import scene_edited_mast3r

    results = {}

    camera_seq = _hardcoded_camera_mast3r(scene_id)
    for img_seq in camera_seq.list_image_sequences():

        indices = _prepare_chunk_indices(img_seq)

        rs = {
            "dense_pts3d": [],
            "dense_confs": [],
        }
        _files = img_seq._files
        H, W = img_seq.figsize
        for start, end in zip(indices[:-1], indices[1:]):

            image_files = [_files[i] for i in range(start, end)]
            info = scene_edited_mast3r.get_reconstruction_from_image_files(
                image_files
            )
            N = len(image_files)
            rs["dense_pts3d"].append(info["dense_pts3d"].reshape(N, H, W, 3))
            rs["dense_confs"].append(info["dense_confs"].reshape(N, H, W))

        rs = {k: np.concatenate(v, axis=0) for k, v in rs.items()}
        results[img_seq.camera] = rs

    scene_edited_mast3r._clear_model()
    return results


def _get_info_from_dust3r(scene_id):

    import scene_edited_dust3r

    results = {}

    camera_seq = _hardcoded_camera_dust3r(scene_id)
    for img_seq in camera_seq.list_image_sequences():

        indices = _prepare_chunk_indices(img_seq)

        rs = {
            "dense_pts3d": [],
            "dense_confs": [],
        }
        _files = img_seq._files
        H, W = img_seq.figsize
        for start, end in zip(indices[:-1], indices[1:]):

            image_files = [_files[i] for i in range(start, end)]
            info = scene_edited_dust3r.get_reconstruction_from_image_files(
                image_files
            )
            N = len(image_files)
            rs["dense_pts3d"].append(info["dense_pts3d"].reshape(N, H, W, 3))
            rs["dense_confs"].append(info["dense_confs"].reshape(N, H, W))

        rs = {k: np.concatenate(v, axis=0) for k, v in rs.items()}
        results[img_seq.camera] = rs

    scene_edited_dust3r._clear_model()
    return results


def _get_info_from_yolo26(scene_id):

    import ultralytics

    target_classes = [
        "person",
        "bicycle",
        "car",
        "motorcycle",
        "train",
        "truck",
    ]

    yolo_model = ultralytics.YOLO("yolo26n-seg.pt")

    results = {}

    camera_seq = _hardcoded_camera_yolo26(scene_id)
    for img_seq in camera_seq.list_image_sequences():

        N = len(img_seq)
        H, W = img_seq.figsize

        rgb_images = [img_seq.get_an_image(i) for i in range(N)]
        outputs = yolo_model.predict(rgb_images)

        img_mask_seq = []
        for n, output in enumerate(outputs):

            img_mask = np.zeros((H, W), dtype=bool)
            # iterate detected objects
            for i, cls_id in enumerate(output.boxes.cls.tolist()):
                class_name = output.names[int(cls_id)]
                if class_name not in target_classes:
                    continue

                mask = output.masks.data[i]

                # precompute results, assume H is 484, and mask.shape[0] = 512
                mask = mask[14:-14].cpu().numpy()
                assert mask.shape == img_mask.shape

                img_mask = img_mask | (mask > 0)

            img_mask_seq.append(img_mask)
        img_mask_seq = np.stack(img_mask_seq)  # (N, H, W)

        results[img_seq.camera] = img_mask_seq
    return results
