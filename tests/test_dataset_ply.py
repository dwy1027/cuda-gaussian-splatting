from pathlib import Path

import numpy as np
import torch

from gaussian_splatting.dataset_colmap import load_colmap_scene
from gaussian_splatting.dataset_nerf import load_nerf_synthetic
from gaussian_splatting.model import GaussianModel
from gaussian_splatting.procedural import build_procedural_scene


def test_procedural_scene_shapes():
    train, test, xyz, rgb = build_procedural_scene(16, 16, n_train=4, n_test=2)
    assert len(train) == 4 and len(test) == 2
    assert train[0].image.shape == (16, 16, 3)
    assert xyz.shape[1] == 3 and rgb.shape[1] == 3
    assert train[0].image.max() <= 1.0


def test_ply_roundtrip(tmp_path: Path):
    model = GaussianModel(sh_degree=3)
    pts = np.random.randn(8, 3).astype(np.float32)
    cols = np.random.rand(8, 3).astype(np.float32)
    model.init_from_points(pts, cols)
    path = tmp_path / "g.ply"
    model.save_ply(str(path))
    loaded = GaussianModel(sh_degree=3)
    loaded.load_ply(str(path))
    assert loaded.num_points == 8
    assert torch.allclose(loaded.means, model.means, atol=1e-5)


def test_nerf_loader_minimal(tmp_path: Path):
    scene = tmp_path / "lego"
    (scene / "train").mkdir(parents=True)
    img = np.zeros((4, 4, 4), dtype=np.uint8)
    img[..., 0] = 255
    img[..., 3] = 255
    from PIL import Image

    Image.fromarray(img, mode="RGBA").save(scene / "train" / "r_0.png")
    meta = {
        "camera_angle_x": 0.6911,
        "frames": [
            {
                "file_path": "./train/r_0",
                "transform_matrix": [
                    [1, 0, 0, 0],
                    [0, 1, 0, 0],
                    [0, 0, 1, 4],
                    [0, 0, 0, 1],
                ],
            }
        ],
    }
    import json

    (scene / "transforms_train.json").write_text(json.dumps(meta))
    cams = load_nerf_synthetic(scene, "train")
    assert len(cams) == 1
    assert cams[0].image.shape == (4, 4, 3)


def test_colmap_txt_loader(tmp_path: Path):
    sparse = tmp_path / "sparse" / "0"
    images = tmp_path / "images"
    sparse.mkdir(parents=True)
    images.mkdir()
    (sparse / "cameras.txt").write_text(
        "# cams\n1 PINHOLE 8 8 8.0 8.0 4.0 4.0\n"
    )
    (sparse / "images.txt").write_text(
        "# imgs\n1 1 0 0 0 0 0 2 1 view.png\n0 0 -1\n"
    )
    (sparse / "points3D.txt").write_text(
        "# pts\n1 0.0 0.0 0.0 255 0 0 0.1\n"
    )
    from PIL import Image

    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(images / "view.png")
    cams, xyz, rgb = load_colmap_scene(tmp_path)
    assert len(cams) == 1
    assert cams[0].fx == 8.0
    assert xyz.shape == (1, 3)
