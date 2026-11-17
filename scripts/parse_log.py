#!/usr/bin/env python3
"""Parse LLM training logs into a loss CSV: iter,loss,grad_norm.

Supported line formats:
  1. MindSpeed-MM / Megatron-LM:
     [Rank 0 | Local Rank 0] ... iteration   11/     600 | consumed samples: ... |
       elapsed time per iteration (ms): 6534.8 | learning rate: 7.9E-07 | global
       batch size: 32 | loss: 4.675942E-01 | grad norm: 3.757 |
  2. HF transformers Trainer (fallback, iteration = line occurrence order):
     {'loss': 0.4231, 'grad_norm': 1.987, 'learning_rate': ..., 'epoch': 0.01}

CSV goes to stdout (redirect to a file); parse stats go to stderr, so
`parse_log.py train.log > loss.csv` always yields a clean CSV.
"""
import argparse
import re
import sys

MINDSPEED = re.compile(
    r"iteration\s+(\d+)\s*/\s*\d+.*?\bloss:\s*([0-9.]+(?:[eE][+-]?\d+)?)"
    r"(?:\s*\|\s*grad norm:\s*([0-9.]+(?:[eE][+-]?\d+)?))?"
)
HF_TRAINER = re.compile(
    r"\{'loss':\s*([0-9.eE+-]+)(?:,\s*'grad_norm':\s*([0-9.eE+-]+))?"
)


def tail_lines(path, mb):
    """Yield lines from the last `mb` megabytes of the file (0 = whole file)."""
    with open(path, "rb") as f:
        if mb <= 0:
            for line in f:
                yield line.decode("utf-8", errors="ignore")
            return
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - mb * 1024 * 1024))
        f.readline()  # drop the partial line at the cut
        for line in f:
            yield line.decode("utf-8", errors="ignore")


def parse(paths, mb=0):
    rows = []
    fallback_iter = 0
    for path in paths:
        for line in tail_lines(path, mb):
            if "memory (MB)" in line:  # memory-report lines repeat loss fields
                continue
            m = MINDSPEED.search(line)
            if m:
                it, loss = int(m.group(1)), float(m.group(2))
                gn = float(m.group(3)) if m.group(3) else ""
                rows.append((it, loss, gn))
                continue
            m = HF_TRAINER.search(line)
            if m:
                fallback_iter += 1
                loss = float(m.group(1))
                gn = float(m.group(2)) if m.group(2) else ""
                rows.append((fallback_iter, loss, gn))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("logs", nargs="+", help="training log file(s)")
    ap.add_argument("--tail-mb", type=float, default=0, metavar="N",
                    help="only read the last N MB of each log (for huge live logs); 0 = read all")
    args = ap.parse_args()

    rows = parse(args.logs, args.tail_mb)
    out = ["iter,loss,grad_norm"]
    out += ["%d,%s,%s" % r for r in rows]
    sys.stdout.write("\n".join(out) + "\n")

    if rows:
        losses = [r[1] for r in rows]
        lo = min(range(len(rows)), key=lambda i: rows[i][1])
        sys.stderr.write(
            "parsed %d rows: start=%.4f  min=%.4f @iter %d  end=%.4f\n"
            % (len(rows), losses[0], losses[lo], rows[lo][0], losses[-1])
        )
    else:
        sys.stderr.write("WARNING: no loss lines matched in %d log(s)\n" % len(args.logs))
        sys.exit(1)


if __name__ == "__main__":
    main()
