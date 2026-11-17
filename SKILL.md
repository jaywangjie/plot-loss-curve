---
name: plot-loss-curve
description: Parse LLM training logs (MindSpeed-MM, Megatron-LM, HF Trainer) into CSV and plot loss curves — raw loss plus moving average, optional grad-norm twin axis, multi-run comparison. Use when the user asks to plot/draw/visualize training loss or grad-norm curves, check training progress from logs (画loss曲线 / 绘制训练曲线 / 查看训练进度), or compare several training runs.
---

# Plot Loss Curve

Two steps, each a standalone script in `scripts/`:

1. `parse_log.py` — training log → `iter,loss,grad_norm` CSV
2. `plot_loss.py` — CSV → PNG (+ one-line stats per run)

Both need only Python 3; plotting needs matplotlib. Run them with `python3`.

## 1. Parse the training log

```bash
python3 scripts/parse_log.py /path/to/train.log > loss_run1.csv
```

- CSV goes to stdout, stats to stderr — redirect freely.
- Live/huge logs: add `--tail-mb 64` to only read the last 64 MB.
- Multiple logs (e.g. one file per node) can be passed at once; rows are concatenated in order.
- If stderr reports `no loss lines matched`, sample the log first (`grep -m3 loss train.log`), confirm the format, and adapt the regex in `parse_log.py` rather than hand-editing CSV.

## 2. Plot

```bash
# single run: thin light raw loss + bold moving average
python3 scripts/plot_loss.py loss_run1.csv -o loss_run1.png -t "run title"

# compare runs
python3 scripts/plot_loss.py loss_a.csv loss_b.csv --label A B -o cmp.png

# grad norm on the right axis (auto-skipped if the CSV lacks the column)
python3 scripts/plot_loss.py loss_run1.csv --grad-norm -o loss_run1.png
```

Tuning: `--ma W` changes the moving-average window (default 9).

## Typical remote-training workflow

Training logs usually live on a remote box or inside a container. Fetch first,
then parse and plot locally:

```bash
scp user@host:/path/train_*.log /tmp/            # or: ssh cat / docker cp
python3 scripts/parse_log.py /tmp/train_*.log > /tmp/loss.csv
python3 scripts/plot_loss.py /tmp/loss.csv -o loss.png -t "…"
```

Equivalently, copy `scripts/parse_log.py` to the remote host, run it there
(stdlib only, no deps), and bring back just the CSV — preferable when logs are
gigabytes.

Always report the stats line (n / start / min / end / MA_end) alongside the
PNG; it answers "is the loss still going down" without opening the image.
