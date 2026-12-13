"""Polyp-PVT evaluate entry point for seed 42."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if __name__ == "__main__":
    from dirags.cross_backbone.backbone_3_cli import main
    main(evaluation=True)
