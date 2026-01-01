# SeisBench Picking MVP (Debug)

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Debug run
```bash
python -m train --config configs/debug.yaml
```

Expected output:
- prints `waveform shape` and `targets shape`
- prints `loss` values for at least 5 iterations
- writes `checkpoints/debug_last.pt`
- writes `logs/debug_loss.csv`

Notes:
- Uses SeisBench `STEAD` dataset from `~/.seisbench/datasets` (no auto-download expected).
- Targets are framewise binary labels for `[P, S]` with shape `[B, 2, T]`.
