# Polyp-PVT with and without PDC (seed 42)

Run the baseline and +PDC configurations from the DiRaGS repository root
in Bash on Linux. Both use the same Polyp-PVT network and source split.
Only the +PDC run adds a paired training view. Neither run uses DST or GCC.

## 1. Prepare the environment and model

Follow the [installation guide](installation.md) for the Python 3.10 environment
and core requirements. Install the additional dependency in the same environment.

```bash
python -m pip install -r requirements/backbone_3.txt
python -m pip check
```

Keep the [upstream source](https://github.com/DengPingFan/Polyp-PVT) outside
this repository. Choose an unused checkout path below. For an existing
checkout at the specified commit, set the environment variable and run the
last command. Export the variable in each new shell.

```bash
export DIRAGS_BACKBONE_3_ROOT=/path/to/upstream/Polyp-PVT
git clone https://github.com/DengPingFan/Polyp-PVT.git "$DIRAGS_BACKBONE_3_ROOT"
git -C "$DIRAGS_BACKBONE_3_ROOT" checkout --detach cd71fbf9fcd8c32cc0f33699f4e0186073c64dc4
python scripts/check_external_backbones.py --backbone backbone_3
```

The check verifies the definitions in `lib/pvt.py`, `lib/pvtv2.py` and
`Train.py` against [the pinned hashes](../provenance/upstream_sources.json).
The repository does not include upstream model code or weights.

For training, obtain **pvt_v2_b2.pth**, the ImageNet initialization for
PVTv2-B2, from the [authors' pretrained weights](https://drive.google.com/drive/folders/1Eu8v9vMRvt-dyCH0XSV2i77lAd62nPXV?usp=sharing).
Use the encoder weights, not a trained polyp segmentation checkpoint.
Check the file against the recorded SHA-256 before training.

```bash
WEIGHTS=/path/to/weights/pvt_v2_b2.pth
printf '%s  %s\n' 80711cd1b37ffba12bec6c7a2a7c54efe2315ed635e6d2055fd51c3e909ede4d "$WEIGHTS" | sha256sum -c -
```

## 2. Check both configurations

These checks only read the configurations. They need no GPU, datasets or
weights. Both the split seed and training seed are fixed at 42.

```bash
for mode in baseline pdc; do
  cfg="configs/cross_backbone/backbone_3_${mode}_seed42.json"
  python scripts/train_backbone_3.py --config "$cfg" --seed 42 --check-config
  python scripts/evaluate_backbone_3.py --config "$cfg" --seed 42 --check-config
done
```

## 3. Train one configuration

Use the [dataset layout](data.md). Set `DATA_ROOT` to the parent of the five
dataset directories. Set `GPU` to an available physical GPU index. The script
makes that GPU visible as `cuda:0` internally.

```bash
DATA_ROOT=/path/to/datasets
PAIR=/path/to/runs/polyp_pvt_seed42
GPU=0
MODE=baseline
```

Run the following block once with `MODE=baseline` and once with `MODE=pdc`.
Use separate output directories under the same `PAIR` so that the two runs
can check their initial model hashes, sources, environment and split against
the shared `backbone_3_seed42_pair.json`. Either run can start first.

```bash
python scripts/train_backbone_3.py \
  --config "configs/cross_backbone/backbone_3_${MODE}_seed42.json" \
  --seed 42 --gpu "$GPU" \
  --data-root "$DATA_ROOT/Kvasir-SEG" --pretrained "$WEIGHTS" \
  --output-dir "$PAIR/$MODE"
```

For a fresh run, the output directory must not already exist. To resume an
interrupted run, repeat its training command with `--resume` appended.
Keep the same run directory, configuration, code, source data and weights.
The physical GPU can change. Training saves `latest.pt` atomically after
each epoch, including the optimizer, schedule, random states, history and
best model so far.

Each run uses 800 training images, 100 validation images and 300 epochs.
Each batch of four images produces one AdamW update at each of 192, 256
and 320 pixels (600 updates per epoch). PDC generates the paired view at
256 pixels before resizing and weights the two supervised losses equally.
The first epoch with the highest source validation IoU supplies
`best_source_val_iou.pt`.

## 4. Evaluate a completed run

Set `MODE` to the completed configuration. Keep `identity.json`,
`history.json` and the training `metrics.json` next to the selected checkpoint.
Use only trusted checkpoints produced by this training entry point.
The optional CPU check verifies and restores the selected model without
running inference. Evaluation does not require the ImageNet file.

```bash
CFG="configs/cross_backbone/backbone_3_${MODE}_seed42.json"
CKPT="$PAIR/$MODE/best_source_val_iou.pt"
python scripts/evaluate_backbone_3.py --config "$CFG" --seed 42 \
  --checkpoint "$CKPT" --check-only
```

Run the following command with a fresh evaluation directory. When changing
`MODE`, repeat the block above to refresh `CFG` and `CKPT` first.

```bash
python scripts/evaluate_backbone_3.py --config "$CFG" --seed 42 --gpu "$GPU" \
  --checkpoint "$CKPT" --output-dir "$PAIR/${MODE}_ood4" \
  --clinicdb "$DATA_ROOT/CVC-ClinicDB" --colondb "$DATA_ROOT/CVC-ColonDB" \
  --etis "$DATA_ROOT/ETIS-LaribPolypDB" --polypgen "$DATA_ROOT/PolypGen"
```

The evaluator uses the fixed [four-domain manifest](../splits/ood4_seed42.json).
It sums the two output logits and predicts foreground where
`sigmoid(P1 + P2) >= 0.5` on the 256 × 256 grid, without per-image min–max scaling.

## 5. Read the results

Each evaluation writes `per_image.csv` and `metrics.json` under
`$PAIR/${MODE}_ood4`. Multiply `aggregate.target_mean.dice` and
`aggregate.target_mean.iou` by 100 to compare with the
[seed42 reference](../results/backbone_3_cross_backbone_seed42_reference.json).
The four domain means have equal weight. Dice and IoU use only positive images.
PolypGen contributes 211 positive frames, with 62 empty masks summarized
separately under `domains.PolypGen.negative_metrics`.

| Polyp-PVT | Macro Dice (%) | Macro IoU (%) |
|---|---:|---:|
| Baseline | 75.84 | 68.23 |
| +PDC | 76.42 | 67.96 |
