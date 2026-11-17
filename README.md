# plot-loss-curve

一个 [Claude Code](https://claude.com/claude-code) skill：把 LLM 训练日志解析成 CSV，并画出 loss 曲线（原始值 + 移动平均，可选 grad norm 双轴、多 run 对比）。

出自昇腾 A5 上 Qwen 微调的日常实践：训练日志在远程容器里、动辄几个 GB，需要快速回答"loss 还在不在降"。

## 功能

- **`scripts/parse_log.py`** — 训练日志 → `iter,loss,grad_norm` CSV
  - 支持 MindSpeed-MM / Megatron-LM 行格式，兜底支持 HF Trainer 格式
  - `--tail-mb N` 只读大日志的最后 N MB（跟踪进行中的训练）
  - 多个日志文件一起解析（如多节点各一份日志）
  - 纯标准库，无依赖，可直接扔到训练机上跑
- **`scripts/plot_loss.py`** — CSV → PNG
  - 单 run：浅色细线画原始 loss + 深色粗线画移动平均（默认 MA(9)，`--ma` 可调）
  - 多 run：`plot_loss.py a.csv b.csv --label A B` 叠加对比
  - `--grad-norm`：右侧坐标轴画 grad norm（CSV 无该列时自动跳过）
  - 输出每个 run 的摘要：`n / start / min / end / MA_end`

## 安装

```bash
git clone https://github.com/jaywangjie/plot-loss-curve ~/.claude/skills/plot-loss-curve
```

之后在 Claude Code 里说"画一下训练 loss 曲线 / plot the training loss"即可触发；也可以脱离 Claude 直接用脚本：

```bash
python3 ~/.claude/skills/plot-loss-curve/scripts/parse_log.py train.log > loss.csv
python3 ~/.claude/skills/plot-loss-curve/scripts/plot_loss.py loss.csv -o loss.png -t "my run"
```

画图依赖 matplotlib（`pip install matplotlib`），解析脚本无任何依赖。

## 效果

原始 loss（浅色，带标记）+ MA(9)（深色粗线）：

![loss curve example](https://raw.githubusercontent.com/jaywangjie/plot-loss-curve/main/example/loss_example.png)

## License

MIT
