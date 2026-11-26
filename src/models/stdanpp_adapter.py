"""Adapter for training and checkpointing the native STDAN++-style model."""
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import yaml
from PIL import Image

from src.data.config_utils import get_project_root
from src.models.stdanpp_arch import STDANPP


class CharbonnierLoss(nn.Module):
    """Differentiable L1-like reconstruction loss."""

    def __init__(self, eps: float = 1e-12):
        super().__init__()
        self.eps = eps

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.sqrt((prediction - target).square() + self.eps).mean()


class STDANPPAdapter(nn.Module):
    """Convert REDS loader batches, run STDANPP, and persist compatible checkpoints."""

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        config_path: Optional[Path] = None,
        project_root: Optional[Path] = None,
    ):
        super().__init__()
        self.project_root = project_root or get_project_root()
        if config is None:
            config_path = config_path or self.project_root / "configs" / "stdanpp.yaml"
            with open(config_path, "r", encoding="utf-8") as file:
                config = yaml.safe_load(file)
        self.cfg = config
        model_config = self.cfg.get("model", {})
        self.num_frame = int(model_config.get("num_frame", 5))
        self.center_frame_idx = int(
            model_config.get("center_frame_idx", self.num_frame // 2)
        )
        self.arch_signature = {
            "num_in_ch": int(model_config.get("num_in_ch", 3)),
            "num_out_ch": int(model_config.get("num_out_ch", 3)),
            "num_feat": int(model_config.get("num_feat", 32)),
            "num_frame": self.num_frame,
            "num_blocks": int(model_config.get("num_blocks", 4)),
            "num_points": int(model_config.get("num_points", 4)),
            "max_offset": float(model_config.get("max_offset", 4.0)),
            "center_frame_idx": self.center_frame_idx,
        }
        self.model = STDANPP(
            num_in_ch=self.arch_signature["num_in_ch"],
            num_out_ch=self.arch_signature["num_out_ch"],
            num_feat=self.arch_signature["num_feat"],
            num_frame=self.num_frame,
            num_blocks=self.arch_signature["num_blocks"],
            num_points=self.arch_signature["num_points"],
            center_frame_idx=self.center_frame_idx,
            max_offset=self.arch_signature["max_offset"],
        )
        loss_config = self.cfg.get("train", {}).get("loss", {})
        self.criterion = CharbonnierLoss(float(loss_config.get("eps", 1e-12)))

    @staticmethod
    def _to_tensor(image: Union[Image.Image, np.ndarray, torch.Tensor]) -> torch.Tensor:
        if isinstance(image, torch.Tensor):
            tensor = image.float()
            if tensor.ndim != 3:
                raise ValueError(f"Expected image tensor (C, H, W), got {tuple(tensor.shape)}")
            return tensor / 255.0 if tensor.max() > 1.0 else tensor
        if isinstance(image, Image.Image):
            array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        elif isinstance(image, np.ndarray):
            array = image.astype(np.float32)
            if array.max() > 1.0:
                array /= 255.0
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")
        if array.ndim != 3:
            raise ValueError(f"Expected an HWC or CHW image, got shape {array.shape}")
        if array.shape[-1] in (1, 3):
            array = np.ascontiguousarray(array.transpose(2, 0, 1))
        elif array.shape[0] in (1, 3):
            array = np.ascontiguousarray(array)
        else:
            raise ValueError(f"Unsupported image array shape: {array.shape}")
        return torch.from_numpy(array)

    def collate_fn(self, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
        blur = [
            torch.stack([self._to_tensor(frame) for frame in sample["blur_frames"]])
            for sample in samples
        ]
        batch: Dict[str, Any] = {
            "blur_frames": torch.stack(blur),
            "sequence_id": [sample.get("sequence_id", "") for sample in samples],
            "center_index": [sample.get("center_index", -1) for sample in samples],
            "center_filename": [sample.get("center_filename", "") for sample in samples],
        }
        targets = [
            self._to_tensor(sample["sharp_frame"])
            for sample in samples
            if sample.get("sharp_frame") is not None
        ]
        if targets:
            if len(targets) != len(samples):
                raise ValueError("A batch cannot mix paired and unpaired REDS samples")
            batch["sharp_frame"] = torch.stack(targets)
        return batch

    def prepare_batch(
        self, batch: Dict[str, Any], device: Optional[torch.device] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        device = device or next(self.model.parameters()).device
        blur = batch["blur_frames"]
        if not isinstance(blur, torch.Tensor):
            if blur and isinstance(blur[0], (Image.Image, np.ndarray, torch.Tensor)):
                blur = torch.stack(
                    [self._to_tensor(frame) for frame in blur]
                ).unsqueeze(0)
            else:
                blur = torch.stack(
                    [
                        torch.stack([self._to_tensor(frame) for frame in sample])
                        for sample in blur
                    ]
                )
        if blur.ndim == 4:
            blur = blur.unsqueeze(0)
        if blur.ndim != 5:
            raise ValueError(f"Expected batched video (B, T, C, H, W), got {tuple(blur.shape)}")
        if blur.shape[1] != self.num_frame:
            raise ValueError(
                f"Expected {self.num_frame} frames, got {blur.shape[1]}"
            )
        target = batch.get("sharp_frame")
        if target is not None and not isinstance(target, torch.Tensor):
            target = self._to_tensor(target).unsqueeze(0)
        return blur.to(device), target.to(device) if target is not None else None

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        return self.model(video)

    def compute_loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.criterion(prediction, target)

    def save_checkpoint(
        self,
        path: Union[str, Path],
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        scaler: Optional[Any] = None,
        step: int = 0,
        best_val_psnr: Optional[float] = None,
    ) -> Path:
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        state: Dict[str, Any] = {
            "step": step,
            "best_val_psnr": best_val_psnr,
            "model_state_dict": self.model.state_dict(),
            "config": self.cfg,
            "arch_signature": self.arch_signature,
            "rng_state": {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
        }
        if optimizer is not None:
            state["optimizer_state_dict"] = optimizer.state_dict()
        if scheduler is not None:
            state["scheduler_state_dict"] = scheduler.state_dict()
        if scaler is not None:
            state["scaler_state_dict"] = scaler.state_dict()
        torch.save(state, save_path)
        return save_path

    def load_checkpoint(
        self,
        path: Union[str, Path],
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        scaler: Optional[Any] = None,
    ) -> Dict[str, Any]:
        load_path = Path(path)
        if not load_path.exists():
            raise FileNotFoundError(f"Checkpoint not found at: {load_path}")
        state = torch.load(load_path, map_location="cpu")
        if "model_state_dict" not in state:
            raise KeyError("Checkpoint is missing 'model_state_dict'")
        saved_signature = state.get("arch_signature")
        if saved_signature is not None and saved_signature != self.arch_signature:
            raise ValueError(
                "Checkpoint architecture does not match the configured STDANPP model: "
                f"saved={saved_signature}, current={self.arch_signature}"
            )
        self.model.load_state_dict(state["model_state_dict"], strict=True)
        for object_, key in (
            (optimizer, "optimizer_state_dict"),
            (scheduler, "scheduler_state_dict"),
            (scaler, "scaler_state_dict"),
        ):
            if object_ is not None and key in state:
                object_.load_state_dict(state[key])
        rng_state = state.get("rng_state", {})
        if rng_state.get("torch") is not None:
            torch.set_rng_state(rng_state["torch"])
        if torch.cuda.is_available() and rng_state.get("cuda") is not None:
            torch.cuda.set_rng_state_all(rng_state["cuda"])
        return {
            "step": int(state.get("step", 0)),
            "best_val_psnr": state.get("best_val_psnr"),
        }
