#!/usr/bin/env python3
"""Plot training loss curves from CSV(s) produced by parse_log.py (or any
`iter,loss[,grad_norm]` CSV).

- Single CSV: raw loss as a thin light line + moving average as a bold line.
- Multiple CSVs: comparison mode, one color per run (raw faint + MA bold).
- --grad-norm: twin-axis gray grad-norm trace when the column exists.
Prints a one-line summary per run (n / start / min / end / MA end).
"""
import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# colorblind-safe: raw line uses the light variant, MA the bold variant
PALETTE = [("#93c5fd", "#1d4ed8"),  # blue
           ("#fecaca", "#dc2626"),  # red
           ("#a7f3d0", "#059669"),  # green
           ("#fde68a", "#d97706"),  # amber
           ("#ddd6fe", "#7c3aed"),  # violet
           ("#a5f3fc", "#0891b2")]  # cyan


def moving_average(xs, w):
    return [sum(xs[max(0, i - w + 1):i + 1]) /
            len(xs[max(0, i - w + 1):i + 1]) for i in range(len(xs))]


def load(path):
    iters, losses, gns = [], [], []
    with open(path, newline="") as f:
        for row in csv.reader(line for line in f if not line.startswith("#")):
            if not row or row[0].lower() == "iter":
                continue
            try:
                iters.append(int(float(row[0])))
                losses.append(float(row[1]))
                gns.append(float(row[2]) if len(row) > 2 and row[2] else None)
            except (ValueError, IndexError):
                sys.exit("error: bad CSV row %r in %s" % (row, path))
    return iters, losses, gns


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+", help="loss CSV file(s), format: iter,loss[,grad_norm]")
    ap.add_argument("-o", "--out", default="loss.png", help="output PNG path")
    ap.add_argument("--ma", type=int, default=9, metavar="W", help="moving-average window (default 9)")
    ap.add_argument("-t", "--title", default="", help="plot title")
    ap.add_argument("--grad-norm", action="store_true",
                    help="plot grad norm on a twin (right) axis when present")
    ap.add_argument("--label", nargs="*", default=None, metavar="NAME",
                    help="legend labels, one per CSV (default: file names)")
    args = ap.parse_args()

    labels = args.label or [os.path.splitext(os.path.basename(p))[0] for p in args.csvs]
    if len(labels) != len(args.csvs):
        sys.exit("error: %d labels for %d CSVs" % (len(labels), len(args.csvs)))

    fig, ax = plt.subplots(figsize=(10, 5), dpi=130)
    ax2 = None
    for i, (path, label) in enumerate(zip(args.csvs, labels)):
        it, loss, gn = load(path)
        ma = moving_average(loss, args.ma)
        light, bold = PALETTE[i % len(PALETTE)]
        ax.plot(it, loss, color=light, lw=1, marker="o", ms=4, alpha=0.85,
                label="%s loss" % label, zorder=2)
        ax.plot(it, ma, color=bold, lw=2.2, label="%s MA(%d)" % (label, args.ma),
                zorder=3)
        if args.grad_norm and any(v is not None for v in gn):
            if ax2 is None:
                ax2 = ax.twinx()
                ax2.set_ylabel("grad norm", color="#6b7280")
                ax2.tick_params(axis="y", colors="#6b7280")
            pts = [(x, v) for x, v in zip(it, gn) if v is not None]
            ax2.plot(*zip(*pts), color="#9ca3af", lw=1, alpha=0.6,
                     label="%s grad norm" % label, zorder=1)
        print("%s: n=%d start=%.4f min=%.4f end=%.4f MA_end=%.4f"
              % (label, len(it), loss[0], min(loss), loss[-1], ma[-1]))

    ax.set_xlabel("iteration")
    ax.set_ylabel("loss")
    ax.grid(alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    if ax2 is not None:
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right")
    else:
        ax.legend(loc="upper right")
    if args.title:
        ax.set_title(args.title)
    fig.tight_layout()
    fig.savefig(args.out)
    print("saved: %s" % args.out)


if __name__ == "__main__":
    main()
