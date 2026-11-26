"""Run STDANPP on the unpaired official REDS test_blur partition."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data.config_utils import get_project_root
from src.data.dataset import REDSVideoDeblurDataset
from src.models.stdanpp_adapter import STDANPPAdapter


@torch.no_grad()
def infer_test_blur(
    checkpoint: Path,
    output_dir: Path,
    project_root: Path | None = None,
    config_path: Path | None = None,
) -> Path:
    root = project_root or get_project_root()
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    adapter = STDANPPAdapter(config_path=config_path, project_root=root).to(device)
    adapter.load_checkpoint(checkpoint)
    adapter.eval()
    dataset = REDSVideoDeblurDataset(
        partition="inference_test",
        project_root=root,
        window_size=adapter.num_frame,
        boundary_policy="replicate",
    )
    if not dataset.samples:
        raise RuntimeError("No test_blur frames found; check the split manifest and data/raw/test_blur")
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=adapter.collate_fn)
    output_dir.mkdir(parents=True, exist_ok=True)
    for batch in loader:
        video, _ = adapter.prepare_batch(batch, device)
        prediction = adapter(video).float().clamp(0.0, 1.0)[0]
        image = prediction.permute(1, 2, 0).mul(255.0).round().byte().cpu().numpy()
        sequence_id = batch["sequence_id"][0]
        filename = batch["center_filename"][0]
        sequence_dir = output_dir / sequence_id
        sequence_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB").save(
            sequence_dir / filename
        )
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    arguments = parser.parse_args()
    root = get_project_root()
    output_dir = arguments.output_dir or root / "experiments" / "stdanpp_test_blur"
    result = infer_test_blur(
        arguments.checkpoint, output_dir, config_path=arguments.config
    )
    print(f"Saved test_blur predictions under {result}")


if __name__ == "__main__":
    main()
