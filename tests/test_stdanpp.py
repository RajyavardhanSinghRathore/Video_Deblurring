"""Focused tests for the native STDAN++-style model and adapter."""
import tempfile
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
import yaml

from src.evaluation.infer_stdanpp import infer_test_blur
from src.models.stdanpp_adapter import STDANPPAdapter
from src.models.stdanpp_arch import STDANPP
from src.training.train_stdanpp import train_stdanpp


def test_stdanpp_output_shape_for_even_and_odd_sizes():
    model = STDANPP(num_feat=8, num_blocks=1, num_points=2)
    for height, width in ((32, 32), (31, 35)):
        output = model(torch.rand(1, 5, 3, height, width))
        assert output.shape == (1, 3, height, width)


def test_stdanpp_backward_produces_finite_gradients():
    model = STDANPP(num_feat=8, num_blocks=1, num_points=2)
    video = torch.rand(1, 5, 3, 24, 24)
    loss = model(video).mean()
    loss.backward()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def test_stdanpp_adapter_collates_paired_and_unpaired_samples():
    adapter = STDANPPAdapter(
        config={
            "model": {"num_feat": 8, "num_frame": 3, "num_blocks": 1, "num_points": 2},
            "train": {},
        }
    )
    image = Image.new("RGB", (16, 16), color=(128, 64, 32))
    sample = {
        "blur_frames": [image, image, image],
        "sharp_frame": image,
        "sequence_id": "000",
    }
    batch = adapter.collate_fn([sample])
    video, target = adapter.prepare_batch(batch, torch.device("cpu"))
    assert video.shape == (1, 3, 3, 16, 16)
    assert target is not None and target.shape == (1, 3, 16, 16)
    assert torch.allclose(video[:, :, :, 0, 0], torch.tensor([128, 64, 32]).view(1, 1, 3) / 255)

    unpaired = adapter.collate_fn([{"blur_frames": [image, image, image]}])
    test_video, test_target = adapter.prepare_batch(unpaired, torch.device("cpu"))
    assert test_video.shape == (1, 3, 3, 16, 16)
    assert test_target is None


def test_stdanpp_adapter_checkpoint_round_trip():
    config = {
        "model": {
            "num_feat": 8,
            "num_frame": 3,
            "num_blocks": 1,
            "num_points": 2,
            "center_frame_idx": 1,
        },
        "train": {"loss": {"eps": 1e-12}},
    }
    first = STDANPPAdapter(config=config)
    second = STDANPPAdapter(config=config)
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "stdanpp.pth"
        first.save_checkpoint(checkpoint, step=17)
        metadata = second.load_checkpoint(checkpoint)
    assert metadata["step"] == 17
    for first_parameter, second_parameter in zip(
        first.model.parameters(), second.model.parameters()
    ):
        assert torch.equal(first_parameter, second_parameter)


def test_stdanpp_one_step_training_and_test_blur_inference(tmp_path):
    config = {
        "experiment": {"seed": 42},
        "data": {"boundary_policy": "replicate"},
        "model": {
            "num_feat": 8,
            "num_frame": 3,
            "num_blocks": 1,
            "num_points": 2,
            "center_frame_idx": 1,
        },
        "train": {
            "total_steps": 1,
            "patch_size": [16, 16],
            "batch_size": 1,
            "use_amp": False,
            "optimizer": {"lr": 1e-4},
            "scheduler": {"t_max": 1, "eta_min": 1e-6},
        },
        "validation": {"frequency": 1, "frames_per_sequence": 1},
        "checkpoint": {"save_latest_every": 1},
    }
    config_path = tmp_path / "configs" / "stdanpp.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    (tmp_path / "data" / "manifests").mkdir(parents=True)
    manifest = pd.DataFrame(
        [
            {"sequence_id": "000", "partition": "train"},
            {"sequence_id": "001", "partition": "val"},
            {"sequence_id": "002", "partition": "inference_test"},
        ]
    )
    manifest.to_csv(tmp_path / "data" / "manifests" / "sequence_split.csv", index=False)
    image = Image.new("RGB", (16, 16), color=(96, 128, 160))
    for partition, sequence in (
        ("train_blur", "000"),
        ("train_sharp", "000"),
        ("val_blur", "001"),
        ("val_sharp", "001"),
        ("test_blur", "002"),
    ):
        sequence_dir = tmp_path / "data" / "raw" / partition / sequence
        sequence_dir.mkdir(parents=True)
        image.save(sequence_dir / "00000000.png")

    run_dir = tmp_path / "run"
    summary = train_stdanpp(
        config_path=config_path,
        total_steps=1,
        val_freq=1,
        batch_size=1,
        save_dir=run_dir,
        project_root=tmp_path,
    )
    checkpoint = run_dir / "checkpoints" / "best_checkpoint.pth"
    assert summary["total_steps"] == 1
    assert checkpoint.exists()

    predictions = tmp_path / "predictions"
    infer_test_blur(
        checkpoint,
        predictions,
        project_root=tmp_path,
        config_path=config_path,
    )
    assert (predictions / "002" / "00000000.png").exists()
