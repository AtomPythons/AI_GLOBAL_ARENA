# AI Arena

Run the commands below from the project root.

## Requirements

This project requires Python 3.12.

## Install dependencies

With your Python virtual environment active, use pip to download and install
the versions listed in `requirements.txt`. Pygame runs the demo and viewer.
Gymnasium, NumPy, Stable-Baselines3, and PyTorch support training.

**Windows PowerShell**

```powershell
python -m pip install -r requirements.txt
```

**Ubuntu terminal**

```bash
python -m pip install -r requirements.txt
```

## Run the physics demo

**Windows PowerShell**

```powershell
python main.py
```

**Ubuntu terminal**

```bash
python main.py
```

Use the arrow keys to apply force to the humanoid.

## Train a standing agent

**Windows PowerShell**

```powershell
python train.py --output-dir runs `
  --seed 35 --timesteps 204800 --num-envs 4 `
  --episode-seconds 10 --env-version 5 `
  --static-mu 0.2 --kinetic-mu 0.1 `
  --policy bounded --n-steps 512 --batch-size 256 `
  --n-epochs 8 --gamma 0.997 --gae-lambda 0.99 `
  --learning-rate 0.0003 --ent-coef 0.01 `
  --eval-every 8192 --save-every 8192 `
  --eval-seed-start 90000 --watch-eval
```

**Ubuntu terminal**

```bash
python train.py --output-dir runs \
  --seed 35 --timesteps 204800 --num-envs 4 \
  --episode-seconds 10 --env-version 5 \
  --static-mu 0.2 --kinetic-mu 0.1 \
  --policy bounded --n-steps 512 --batch-size 256 \
  --n-epochs 8 --gamma 0.997 --gae-lambda 0.99 \
  --learning-rate 0.0003 --ent-coef 0.01 \
  --eval-every 8192 --save-every 8192 \
  --eval-seed-start 90000 --watch-eval
```

- `--seed 35` sets the training seed.
- `--timesteps 204800` requests 204,800 environment steps across all workers.
- `--eval-every 8192` evaluates the model and saves a checkpoint every 8,192 steps.
- `--save-every 8192` updates `last.zip` every 8,192 steps.
- `--watch-eval` opens the viewer after each evaluation. Press `Esc` to resume training.

Each run saves `best.zip`, `last.zip`, and the evaluation checkpoints under
`runs/seed_35_YYYYMMDD_HHMMSS/`.

## Continue a training run

`--resume` loads `last.zip` and writes new results to the same run directory.

**Windows PowerShell**

```powershell
python train.py `
  --resume runs/RUN_NAME --timesteps 102400
```

**Ubuntu terminal**

```bash
python train.py \
  --resume runs/RUN_NAME --timesteps 102400
```

## View a trained model

Use the run name printed during training.

**Windows PowerShell**

```powershell
python watch.py `
  --model runs/RUN_NAME/best.zip --seed 100000
```

**Ubuntu terminal**

```bash
python watch.py \
  --model runs/RUN_NAME/best.zip --seed 100000
```

Press `R` to replay the same pose, `N` for the next pose, `M` to toggle model
control, or `Esc` to close the viewer.
