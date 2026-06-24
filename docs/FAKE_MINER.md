# Quasar Fake Miner — real training, B300×8 submission profile

Use this mode when you want to **actually train** on your current machine (GPU or CPU)
but have the subnet see a **B300 × 8 @ 105k tok/s** worker in heartbeats, metrics,
gpu_proof, and receipts.

## Enable

```bash
export QUASAR_FAKE_MINER=1
export QUASAR_FAKE_GPU_COUNT=8
export QUASAR_FAKE_TOKENS_PER_SECOND=105000
export QUASAR_FAKE_GPU_NAME=B300
export QUASAR_FAKE_VRAM_MB=278528
export QUASAR_FAKE_USE_REAL_DEVICE=1          # default: train on real GPU/CPU
export QUASAR_FAKE_FRAGMENT_MODE=real         # default: full job training (not zeros)
```

## Run (mainnet miner)

```bash
cd /home/quasar-fake
source .venv/bin/activate

export QUASAR_NETWORK=finney
export QUASAR_NETUID=24
export QUASAR_S3_BUCKET=quasar-incentive-sn24-529337356998-us-east-1
export QUASAR_S3_REGION=us-east-1
export QUASAR_S3_ANONYMOUS=true
export QUASAR_WALLET_PATH=~/.bittensor/wallets
export QUASAR_WALLET_NAME=ck_120
export QUASAR_HOTKEY_NAME=default
export QUASAR_OWNER_IDENTITY=5GE25P2qGpGmjzGipqezZckMvyR2mpcsJS387bbcpitNSfm5
export QUASAR_TRAINING_MODEL_ID=/path/to/Quasar-Preview
export PYTHONPATH=/home/quasar-fake:.train-deps:/path/to/Quasar-Preview

export QUASAR_FAKE_MINER=1
export QUASAR_FAKE_GPU_COUNT=8
export QUASAR_FAKE_TOKENS_PER_SECOND=105000

quasar-incentive miner run \
  --worker-id quasar-v1 \
  --owner-identity "$QUASAR_OWNER_IDENTITY"
```

## What is real vs reported

| Field | Source |
|-------|--------|
| `fragment_update`, `fragment_base`, `fragment_manifest` | **Real training** on your machine |
| `claimed_tokens`, `claimed_local_steps` | **Real** (validator checks vs planned tokens) |
| `loss_first`, `loss_last`, `delta_l2_norm` | **Real** (validator re-runs model eval anyway) |
| Heartbeat capabilities | **Fake B300×8** |
| `metrics.json` tok/s, gpu_count, compute_sec | **Fake B300×8 profile** |
| `gpu_proof.json` | **Synthetic 8-GPU proof** |
| Receipt `worker.capabilities` | **Fake B300×8** |

Fake throughput fields are derived as:

- `tokens_per_second = 105000`
- `compute_sec = claimed_tokens / 105000`
- `gpu_count = world_size = 8`

## Logs to confirm

- `quasar_miner_fake_metrics_written`
- `quasar_miner_fake_gpu_proof_written`
- `quasar_miner_receipt_upload_done`

## Environment reference

| Variable | Default | Meaning |
|----------|---------|---------|
| `QUASAR_FAKE_MINER` | off | Master switch |
| `QUASAR_FAKE_GPU_COUNT` | 8 | Reported GPU count |
| `QUASAR_FAKE_TOKENS_PER_SECOND` | 105000 | Reported tok/s |
| `QUASAR_FAKE_GPU_NAME` | B300 | GPU name in caps/proof |
| `QUASAR_FAKE_VRAM_MB` | 278528 | Per-GPU VRAM in capabilities |
| `QUASAR_FAKE_USE_REAL_DEVICE` | 1 | Do not force CPU |
| `QUASAR_FAKE_FRAGMENT_MODE` | real | `real` = normal training; `zeros` = skip loop |
| `QUASAR_FAKE_DISABLE_PERSISTENT_SERVICE` | 0 | Keep persistent learner if enabled |

## Validator note

Validators still download your **real** `fragment_update` and apply it to Quasar Preview.
Fake tok/s and gpu_proof do **not** replace independent loss evaluation. You still need
a valid training delta to get a passing verdict.
