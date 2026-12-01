# SceneEdited-Dataset

a dataset wrapper using ScenePoint-ETK to support change detection and point cloud refinement tasks

### Installation

* [MinkowskiEngine](https://github.com/NVIDIA/MinkowskiEngine)
* [Depth-Anything-3](https://github.com/bytedance-seed/depth-anything-3)
* [YOLO](https://github.com/ultralytics/ultralytics)

```bash
# this repo
git clone https://github.com/ChadLin9596/SceneEdited-Dataset

# dependent repo
git clone https://github.com/ChadLin9596/python_utils
git clone https://github.com/ChadLin9596/ScenePoint-ETK
git clone https://github.com/ChadLin9596/SceneEdited-VGGT-baseline --recursive
git clone https://github.com/ChadLin9596/SceneEdited-MASt3R-baseline --recursive
git clone https://github.com/ChadLin9596/SceneEdited-DUSt3R-baseline --recursive

# create a Python 3.9-3.12 virtual environment
$ source <directory of virtual environment>/bin/activate
(env)$ pip install -e ./ScenePoint-ETK
(env)$ pip install -e ./SceneEdited-VGGT-baseline
(env)$ pip install -e ./SceneEdited-MASt3R-baseline
(env)$ pip install -e ./SceneEdited-DUSt3R-baseline

# path setting
# modify ScenePoint-ETK/src/scene_point_etk/config.json
# modify SceneEdited-Dataset/config.json

# precompute any needed files (check SceneEdited-Dataset/scripts/cached.single_scene.py)
(env)$ python SceneEdited-Dataset/scripts/cached.single_scene.py \
        <scene_id> --version <version>
```

### TODO

* [ ] complete installation instruction
* [ ] automate installation via pyproject.toml (pip install this repo)
* [ ] unittest for each mixin

### Citation

Please use the following citation for any work relies on the SceneEdited dataset or the ScenePoint-ETK toolkit.

```
@INPROCEEDINGS{SceneEdited,
    author       = {Lin, Chun-Jung and Chin, Tat-Jun and Garg, Sourav and Dayoub, Feras},
    title        = {SceneEdited: A City-Scale Benchmark for 3D HD Map Updating via Image-Guided Change Detection},
    booktitle    = {2026 IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
    year         = {2026},
    pages        = {6330-6339},
    organization = {IEEE},
    doi          = {10.1109/WACV61042.2026.00612}
}
```

