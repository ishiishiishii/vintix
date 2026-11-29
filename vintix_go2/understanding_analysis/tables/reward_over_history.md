# Episode return early vs late (AD H5, env_0000)

Episode = contiguous segment between `step_num==0` resets. Early/late = first/last 10% of episodes (min 10).

| robot | n_ep | return mean±std | early→late return | Δ return | early→late len | frac≥900 early→late |
|-------|------|-----------------|-------------------|----------|----------------|---------------------|
| go1 | 29478 | 0.2±2.6 | -0.6→3.8 | **+4.4** | 12→192 | 0.00→0.13 |
| go2 | 15993 | 0.4±3.7 | -0.6→7.5 | **+8.1** | 12→394 | 0.00→0.29 |
| a1 | 20569 | 0.5±3.2 | -0.3→5.9 | **+6.2** | 11→325 | 0.00→0.26 |
| minicheetah | 15377 | 0.3±3.6 | -0.5→7.3 | **+7.8** | 11→504 | 0.00→0.46 |
