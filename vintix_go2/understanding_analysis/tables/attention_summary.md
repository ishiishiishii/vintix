# D3 Attention summary (All_onegroup 0015_epoch)

- Checkpoint: `vintix_go2/all_robots_onegroup_20260601/checkpoints/0015_epoch`
- Window: last **256** steps of late H5 chunk
- Attention: mean over transformer layers × heads, **last query** row
- OOD tasks registered via `add_task` into `quadruped_locomotion` (stats from window)

| Case | Regime | Entropy [nats] | Mass last 1 | Mass last 16 | Mass last 64 | Mass >64 | Peak lookback | Window reward mean |
|------|--------|----------------|-------------|--------------|--------------|----------|---------------|--------------------|
| Go1 (ID) | in_distribution | 4.643 | 0.053 | 0.481 | 0.741 | 0.259 | 0 | 0.0227 |
| Go2 (ID) | in_distribution | 4.659 | 0.051 | 0.480 | 0.739 | 0.261 | 0 | 0.0216 |
| DR seed007 (OOD) | out_of_distribution | 4.622 | 0.049 | 0.468 | 0.727 | 0.273 | 5 | 0.0193 |
| DR seed086 (OOD) | out_of_distribution | 4.613 | 0.066 | 0.468 | 0.741 | 0.259 | 0 | 0.0192 |

Uniform entropy for L=256: **5.545** nats.

## Reading
- High mass on last 1–16 steps → mostly local / ALiBi-local bias.
- Non-trivial mass beyond 64 → uses longer context (in-context-like).
- ID vs OOD: compare entropy and distant mass; large drop on OOD → history usage collapses outside training robots.
