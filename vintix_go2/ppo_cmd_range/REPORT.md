# PPO 指令速度レンジ学習（#34）— 実験レポート

> やったこと: ±1 指令で 8 機を 1000 iter 学習（成功5／失敗寄り1／失敗2）。失敗機の高さ探索を完了（Go1 全滅／MC は h0.90× のみ成功／B1 は h1.00× のみ成功）。  
> これから: Go2 高さ確認（成功機代表）→ 姿勢対照 →（必要なら）狭い指令格子 → 本線 0.5 固定を維持するか判断。  
> Issue: [#34](https://github.com/ishiishiishii/vintix/issues/34)　｜　Notion（研究進捗・M1 直下）: [実験レポート](https://app.notion.com/p/34-PPO-1-8-432d65e6123f81428d29c48f40bb2674)  
> 形式: [`REPORT_FORMAT.md`](../../REPORT_FORMAT.md)

---

### 概要

legged_gym / unitree_rl_gym 系の **vx/vy/yaw ∈ [-1, 1]** で専門家を作り直すと、同じ 1000 iter・4096 env でも **成功 5 / 失敗寄り 1（B1）/ 失敗 2（Go1・Mini Cheetah）** に分かれた。失敗機の高さ探索では **Go1 は全滅**、**Mini Cheetah は h0.90× のみ成功**、**B1 は h1.00×（基準高さの再実行）のみ成功**。高さ感度は機体依存。本線固定 0.5（Go1 reward≈22.3）との差は大きい。Issue #34 は姿勢対照・Go2 高さ確認が残っており、**完了ではない**。

### 目的

- **問い:** 本線の前後 0.5 m/s 固定ではなく、公開 RL 多数派の ±1 範囲学習にした専門家は、機体ごとにどれだけ歩けるか。
- **仮説:** ±1 は指令追従の幅を広げる一方、難易度が上がり一部機体では崩れる。崩れた機体は指令幅・高さ・姿勢の再設計が要る。
- **比較相手:** 本線 `*-walking`（固定 0.5）の TensorBoard 最終付近。公開 cfg（unitree_rl_gym 親）の指令帯。

### 方法

1. `train.py` に `--cmd_*_range` / `--save_one_based` を追加（実験ブランチ `exp/ppo-cmd-range`）。
2. 各機体を `*-walking-cmdpm1` ログで 1000 iter・4096 env 学習。
3. TB `Train/mean_reward` の後半窓で収束 ckpt を選び、ランダム ±1 と前進 1.0 m/s の動画を撮る。
4. 〜5000 延長は不要と判断して中止（2026-12-10）。
5. 失敗機の `base_height_target` × {0.90, 1.00, 1.10} 完了。姿勢対照は未実施。Go2 高さ確認を起動。

### 実験内容・設定

| 項目 | 値 |
|------|-----|
| 指令 | vx/vy/yaw = **[-1, 1]** |
| 反復 | **1000**（この区切り。延長は別区切り） |
| 保存 | `save_interval=100` + `--save_one_based` → `model_99…999` |
| 並列環境 | **4096** |
| seed | 1 |
| ログ | `Genesis/logs/<robot>-walking-cmdpm1/` |
| メトリクス | TensorBoard（PPO 標準） |
| 成功の目安（本区切り） | ep_len≥900 かつ mean reward≥8 |

機体ごとの `base_height_target`（本線 cfg・この区切りでは未変更）: Go2 0.30 / Go1 0.32 / A1 0.27 / Aliengo 0.36 / B1 0.56 / Mini Cheetah 0.30 / ANYmal-B 0.55 / ANYmal-C 0.48。

### 結果（中間・1000 iter 一巡）

判定の目安: ep_len≥900 かつ mean reward≥8 → 成功。根拠量は **シード 1・学習 TB の収束窓**（評価エピソード格子の完走率ではない）。

| 機体 | 収束 iter | mean reward | エピソード長 | tracking_lin | 判定 | 本線固定0.5（参考） |
|------|----------:|------------:|-------------:|-------------:|------|---------------------|
| Aliengo | 999 | **18.49** | **991** | 0.933 | 成功 | （本線ログなし） |
| Go2 | 999 | **14.76** | **997** | 0.895 | 成功 | reward≈**21.58** / len=1001 @1000 |
| A1 | 999 | **14.04** | **987** | 0.897 | 成功 | reward≈**20.75** / len=1001 @353 |
| ANYmal-B | 999 | **12.31** | **948** | 0.836 | 成功 | （本線ログなし） |
| ANYmal-C | 999 | **11.60** | **932** | 0.803 | 成功 | reward≈**20.09** / len≈999 @5000 |
| B1 | 999 | 1.38 | 346 | 0.181 | 失敗寄り | （本線ログなし） |
| Mini Cheetah | 899 | 0.20 | 42 | 0.026 | 失敗 | reward≈**20.90** / len=1001 @2990 |
| Go1 | 899 | -0.02 | **4** | 0.001 | 失敗 | reward≈**22.34** / len=1001 @2000 |

![±1 指令の学習曲線（報酬・エピソード長）](figures/cmdpm1_train_curves_all8.png)

- **読み方:** 上=平均報酬、下=平均エピソード長。横軸は PPO iteration。
- **要点:** Aliengo が最速で高原。Go2/A1/ANYmal-B は長さは頭打ちでも報酬は 1000 付近でなお上昇気味。ANYmal-C は ≈550 以降に立ち上がる。Go1 は長さ≈4 のまま。Mini Cheetah・B1 は長さが伸びない／半端。

![収束 ckpt の報酬とエピソード長](figures/cmdpm1_final_reward_eplen_bars.png)

- **読み方:** 左=収束 mean reward、右=その時点のエピソード長。点線は最大長 1000。

**動画（前進 1.0 m/s）**

- Notion では 8 機すべてをページ内再生（コンパクト版 `figures/videos/notion_demo/`、SHA `f36a43b9`）
- 成功例（フル）: `figures/videos/aliengo_forward_1p0.mp4` / `anymalb_forward_1p0.mp4` / `anymalc_forward_1p0.mp4` / `go2_forward_1p0.mp4` / `a1_forward_1p0.mp4`
- 失敗例（フル）: `figures/videos/go1_forward_1p0.mp4` / `b1_forward_1p0.mp4` / `minicheetah_forward_1p0.mp4`
- ランダム ±1 も同ディレクトリに全機あり。

生データ: `results/final_pipeline_summary.json`、各 `results/*_converged_ckpt.json`、TB は各 `Genesis/logs/*-walking-cmdpm1/`。完了印: `logs/PIPELINE_ROBOTS_DONE`（2026-12-09 21:11 UTC）。

### 高さ探索（Go1・2026-12-10）

±1 指令を固定し、Go1 の `base_height_target` だけを本線 0.32 m の 0.90/1.00/1.10× に変えて 1000 iter・4096 env・seed=1。

| 条件 | height [m] | mean reward @999 | ep_len @999 | 判定 |
|------|-----------:|-----------------:|------------:|------|
| 本線固定 0.5（対照） | 0.32 | **22.34** | **1001** | 成功 |
| ±1 h0.90× | 0.288 | -0.052 | 4.0 | 失敗 |
| ±1 h1.00× | 0.32 | -0.028 | 4.0 | 失敗 |
| ±1 h1.10× | 0.352 | -0.007 | 4.0 | 失敗 |

![Go1 高さ探索（報酬・エピソード長）](figures/go1_cmdpm1_height_reward_eplen_bars.png)

- **読み方:** 左=最終 mean reward、右=最終 mean episode length。緑=本線固定0.5、赤=±1＋高さ。点線は成功目安（reward≥8 / ep_len≥900）。
- **要点:** 高さ 3 点とも ep_len≈4。報酬はわずかに上がるが成功線に遠い。
- 生データ: `results/param_height/go1_height_summary.json`、TB `Genesis/logs/go1-walking-cmdpm1-h*`

### 高さ探索（Mini Cheetah・2026-12-10）

±1 指令を固定し、Mini Cheetah の `base_height_target` だけを本線基準 0.30 m の 0.90/1.00/1.10× に変えて 1000 iter・4096 env・seed=1。

| 条件 | height [m] | mean reward @999 | ep_len @999 | 判定 |
|------|-----------:|-----------------:|------------:|------|
| 本線固定 0.5（対照） | — | **20.90** | **1001** | 成功 |
| ±1 元（高さ未変更） | 0.30 | 0.14 | 39.4 | 失敗 |
| ±1 h0.90× | 0.27 | **10.69** | **923.9** | **成功** |
| ±1 h1.00× | 0.30 | -0.05 | 6.3 | 失敗 |
| ±1 h1.10× | 0.33 | 0.38 | 89.7 | 失敗 |

![Mini Cheetah 高さ探索（報酬・エピソード長）](figures/minicheetah_cmdpm1_height_reward_eplen_bars.png)

- **読み方:** 左=最終 mean reward、右=最終 mean episode length。緑=本線固定0.5、青=±1＋高さで成功、赤=失敗。点線は成功目安（reward≥8 / ep_len≥900）。
- **要点:** **h0.90×（0.27 m）だけ**が成功線を超える。基準・高めは即失敗寄り。Go1（高さでは救えない）と対照的。
- 生データ: `results/param_height/minicheetah_height_summary.json`、TB `Genesis/logs/minicheetah-walking-cmdpm1-h*`

### 高さ探索（B1・2026-12-11）

±1 指令を固定し、B1 の `base_height_target` だけを本線基準 0.56 m の 0.90/1.00/1.10× に変えて 1000 iter・4096 env・seed=1。本線固定 0.5 の TB ログは無し。

| 条件 | height [m] | mean reward @999 | ep_len @999 | 判定 |
|------|-----------:|-----------------:|------------:|------|
| ±1 元（高さ未変更） | 0.56 | 1.38 | 346.3 | 失敗寄り |
| ±1 h0.90× | 0.504 | 3.65 | 548.4 | 失敗 |
| ±1 h1.00× | 0.56 | **8.61** | **907.3** | **成功** |
| ±1 h1.10× | 0.616 | 7.08 | 876.5 | 失敗（境界下） |

![B1 高さ探索（報酬・エピソード長）](figures/b1_cmdpm1_height_reward_eplen_bars.png)

- **読み方:** 左=最終 mean reward、右=最終 mean episode length。青=成功、赤=失敗。点線は成功目安（reward≥8 / ep_len≥900）。
- **要点:** **h1.00×（基準高さの再実行）だけ**が成功線超え。低めは失敗、高めは境界下。元 ±1 と同高さでも結果が分かれた（seed=1・非決定性の余地）。
- 生データ: `results/param_height/b1_height_summary.json`、TB `Genesis/logs/b1-walking-cmdpm1-h*`

### 高さ探索（Go2・成功機確認・2026-12-11）

±1 指令を固定し、Go2 の `base_height_target` だけを本線基準 0.30 m の 0.90/1.00/1.10× に変えて 1000 iter・4096 env・seed=1。

| 条件 | height [m] | mean reward @999 | ep_len @999 | 判定 |
|------|-----------:|-----------------:|------------:|------|
| 本線固定 0.5（対照） | 0.30 | **21.58** | **1001** | 成功 |
| ±1 元（高さ0.30） | 0.30 | **14.76** | **997** | 成功 |
| ±1 h0.90× | 0.27 | **13.46** | **979** | 成功 |
| ±1 h1.00× | 0.30 | **14.42** | **970** | 成功 |
| ±1 h1.10× | 0.33 | -0.019 | **4.0** | 失敗 |

![Go2 高さ探索（報酬・エピソード長）](figures/go2_cmdpm1_height_reward_eplen_bars.png)

- **読み方:** 左=最終 mean reward、右=最終 mean episode length。青=成功、赤=失敗。点線は成功目安（reward≥8 / ep_len≥900）。
- **要点:** **h1.10× だけ即死。** 低め・基準は元 ±1 と同程度に成功。成功機でも高さの上側に崖がある。
- 生データ: `results/param_height/go2_height_summary.json`、TB `Genesis/logs/go2-walking-cmdpm1-h*`

### うまくいかなかったこと → 修正

| 事象 | 対応 |
|------|------|
| Go1 / Mini Cheetah が ±1・1000 で即失敗 | パイプラインは止めず 8 機完走。高さ探索へ |
| Go1 高さ ±10% でも即死 | 高さだけでは不足と記録。姿勢・狭い指令へ進む前提 |
| Mini Cheetah は基準高さのまま失敗 | h0.90× で成功。高さ感度は機体依存と記録 |
| B1 元 ±1 が長さ≈346 で停滞 | 高さ探索の h1.00× 再実行では成功。同条件のばらつきを注記 |
| Go2 h1.10× が即死 | 成功機でも高さ上側に崖。低め・基準は成功のまま記録 |
| 1000 で「最終」と書いて #11 へ戻した | ユーザー指摘後に撤回。#11 に STOP 再設置 |
| Notion が方針メモ止まりになった | 本レポート＋ Notion を必須チェックに沿って厚く書き直し |

### 考察・いま言えること

- **±1 を全機一律は危険。** 成功 5 / 失敗寄り 1 / 失敗 2。公開互換だからといって本線置き換えはできない。
- **本線固定 0.5 は健在。** とくに Go1・Mini Cheetah は固定 0.5 で reward≈21–22・長さ 1001 なのに、±1 側（高さ未調整）はほぼ歩けない。
- **Go1 の崩壊は高さ ±10% では救えない。** 3 点すべて ep_len≈4（seed=1）。
- **Mini Cheetah は高さ 0.90× で ±1 が立ち上がる。** reward≈10.7・ep_len≈924。基準・高めは失敗。
- **B1 は基準高さの再実行で成功線超え。** h1.00× reward≈8.61 / ep_len≈907。低め失敗・高め境界下。元 ±1 と同高さでも結果が分かれた。
- **Go2（成功機）でも h1.10× は即死。** h0.90/h1.00× は元 ±1 と同程度に成功。成功機にも高さ上側の崖がある。
- **高さ感度は機体依存。** Go1＝無効／MC＝低め／B1＝基準付近／Go2＝高めだけ崩れる。
- **まだ言えないこと:** 姿勢変更・狭い指令で Go1 が救えるか。MC/B1 成功点の seed 再現性。

### 次の予定

1. **進行中:** Go1 姿勢対照（MorFiC 立位・`run_param_search_pose_go1.sh`）。
2. **必須:** 姿勢結果を見て、必要なら狭い指令格子（`PARAM_SEARCH.md`）。
3. 区切りごとに Notion / 本レポートへ追記。これなしに #34 を完了にしない。
4. #11 履歴収集は STOP 維持（seed5 **72**/100）。#34 完了まで主作業を戻さない。

---

<details>
<summary>詳細（設定・数値・再現）</summary>

### 文献・設計の採否

| 出典 | 変える量 | 本実験への採否 |
|------|----------|----------------|
| legged_gym / unitree_rl_gym 親 cfg | vx/vy ∈[-1,1], yaw∈[-1,1] | **採用**（この区切りの指令） |
| HIMLoco | 同系 ±1 | 参考 |
| MorFiC 共有 cfg | vx/vy ∈[-0.6,0.6] | 第二候補（失敗機の次手） |
| PARAMETER_DESIGN.md | 単一点 vs 範囲 | 評価は前進 1.0 も残す |
| Walk These Ways 等 | 指令スイープ | 動画条件の参考 |

### 再現コマンド

```bash
# 1000 iter 一巡（完了済み）
bash vintix_go2/ppo_cmd_range/run_pipeline.sh

# 高さ探索（失敗機 Go1→MC→B1）
bash vintix_go2/ppo_cmd_range/run_param_search_height.sh
```

### ブランチ・関連

- ブランチ: `exp/ppo-cmd-range`
- 実験ディレクトリ: `vintix_go2/ppo_cmd_range/`
- 図コミット例: `557b7da0`（8機一巡）／本区切りの高さ図は同一ブランチの後続コミット

### 実行ログ（要約）

- **2026-12-09:** #11 STOP → Go2 から 8 機パイプライン開始。
- **2026-12-09 22:30 JST:** Go2/A1 成功、Go1/MC 失敗の中間集計。
- **2026-12-10 06:11 JST:** 8 機 train+動画完了。誤って「最終」＋#11 再開。
- **2026-12-10 15:35 JST:** ユーザー指摘反映。5000・パラメータ探索必須、#11 STOP 再設置。
- **2026-12-10 15:50 JST:** 〜5000 延長中止。高さ探索開始。
- **2026-12-10 19:35 JST:** Go1 高さ 3 点いずれも即死。MC h0.90× 学習中。

</details>
