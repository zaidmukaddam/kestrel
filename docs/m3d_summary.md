# M3d Clean Ablation Results (`looped-slm/m3d-g4`)

- **Hardware:** 1× NVIDIA A100-SXM4-40GB (Google Colab, ~22h 48m total including data prep + 6 arms)
- **Setup:** 2B tokens per arm (7,629 steps, `seq=2048`, `window=512`, `batch=128`, `micro=16`, WSD schedule with 300-step warmup + 20% linear decay), 16 clean pretrain splits (`7.19B` total prepared tokens), 8-task downstream benchmark (500 items/task).

## Final 6-Arm Comparison

| Arm | Unique Params | Eff. Layers | Setup | Val@k1 | Val@k2 | Val@k4 | Δ vs `B_unsh8` | Gap to `D_unsh18` Closed | Bench@k1 | Bench@k2 | Bench@k4 | tok/s | Wall Time |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B_unsh8` | 41.4M | 8.0 | Unshared 8L (param-matched) | 2.7614 | — | — | 0.0000 | 0% | 34.33 | — | — | 284K | 2h 00m |
| `Q_k4mix` | 41.4M | 18.0 | `add`, `k~[1,1,0,8]`, `lr=1.5e-3` | 2.8235 | 2.7323 | 2.7003 | -0.0611 | 42.5% | 33.50 | 33.38 | 33.35 | 176K | 3h 25m |
| `N_depth_k4mix` | 41.4M | 18.0 | `depth`, `k~[1,1,0,8]`, `lr=1.5e-3` | 2.8178 | 2.7357 | 2.6942 | -0.0672 | 46.8% | 34.80 | 34.10 | 33.98 | 159K | 3h 46m |
| `Q_k4mix_lr3e3` | 41.4M | 18.0 | `add`, `k~[1,1,0,8]`, `lr=3e-3` | 2.8185 | 2.7246 | 2.6930 | -0.0684 | 47.6% | 35.10 | 34.42 | 34.55 | 175K | 3h 24m |
| **`P_fixed4`** | **41.4M** | **20.0** | **`add`, `fixed-k 4`, `lr=1.5e-3`** | 3.7463 | 3.7289 | **2.6718** | **-0.0896** | **62.4%** | 32.00 | 33.58 | **35.58** | 156K | 3h 40m |
| `D_unsh18` | 72.2M | 18.0 | Unshared 18L (FLOP-matched) | 2.6177 | — | — | -0.1437 | 100% | 35.73 | — | — | 177K | 3h 10m |

## Key Findings

1. **Looping works decisively (GO for full training):** Every single 41.4M looped arm beat the 41.4M unshared baseline `B_unsh8` (`2.7614`) across all 16/16 domains by `-0.061` to `-0.090` nats.
2. **Fixed `k=4` (`P_fixed4`) vs Elastic `k~[1,1,0,8]` (`Q_k4mix` / `Q_k4mix_lr3e3`):**
   - `P_fixed4` is the clear raw quality winner at `k=4`: **`2.6718` val loss** (`-0.0285` ahead of `Q_k4mix` at the same LR, closing **62.4%** of the gap to the 72.2M unshared `D_unsh18`) and **`35.58` bench avg** (within **0.15 points** of 72.2M `D_unsh18`'s `35.73`, beating `D_unsh18` on HellaSwag `30.2 vs 29.0`, WinoGrande `51.4 vs 51.0`, OpenBookQA `28.8 vs 27.8`, and MMLU `28.0 vs 26.8`).
   - The trade-off: `P_fixed4` sacrifices `k=1`/`k=2` completely (`3.75`/`3.73`, so no adaptive depth or LoopCD contrastive decoding). If you want elastic depth / LoopCD, `Q_k4mix_lr3e3` (`2.6930`, bench `34.55`, `-0.126` elastic gain `k=1→4`) is the best elastic recipe.
3. **Peak LR `3e-3` beats `1.5e-3` cleanly under WSD:** `Q_k4mix_lr3e3` beat `Q_k4mix` at every `k` (`-0.0073` val at `k=4`, `+1.20` bench at `k=4`) with zero instability (`gnorm ~0.09–0.19`). (For larger models, scale peak LR down modestly, e.g. `2e-3` at ~120M–135M or `1.5e-3` at ~228M.)
4. **`add` vs `depth` injection:** `N_depth_k4mix` gave a modest `-0.0061` val improvement over `Q_k4mix` at `k=4`, but cost ~10% throughput (`159K` vs `176K tok/s`) and was outperformed by simply raising LR on plain `add` (`Q_k4mix_lr3e3`: `2.6930` vs `2.6942`, `+0.57` bench, 10% faster). Stick with **`add` + `prelude_norm`**.
