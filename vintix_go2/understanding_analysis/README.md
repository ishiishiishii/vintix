# 現状理解解析（ロボット・エキスパート・AD）

Issue: [#28](https://github.com/ishiishiishii/vintix/issues/28)（完了・closed）  
ブランチ: [`exp/understanding-analysis`](https://github.com/ishiishiishii/vintix/tree/exp/understanding-analysis)（tip `aa457b5f`）  
Notion: [現状理解解析（ロボット・エキスパート・AD）](https://app.notion.com/p/AD-427d65e6123f81fba42fe48264faf374)（page_id `427d65e6-123f-81fb-a42f-e48264faf374`）  
まとめ: [`report.md`](report.md)

## 目的

学習コードは変えず、四足ロボット（Go1 / Go2 / A1 / MiniCheetah）とエキスパート・アルゴリズム蒸留（AD）の
**中身を数値と図で把握する**。仮説「絶対行動だから分布外へ外挿しにくい」などを、実装前にデータで検証する材料にする。

## 共通ルール

1. **既存の学習コードは変更しない**。解析スクリプトは本ディレクトリの `scripts/` に置く。
2. 各項目で表・図・数値を `tables/` `figures/` `results/` に保存し、最後に `report.md` へまとめる。
3. 配列は必ず **shape / min / max / mean / std / 単位** を出す。単位不明なら生成箇所をコード追跡する。

## 項目一覧

| ID | 内容 | 主な成果物 |
|----|------|------------|
| A1 | ロボット仕様一覧表 | `tables/robot_specs.csv`（**済**） |
| A2 | 観測ベクトル内訳 | `tables/obs_layout.md`（**済**） |
| A3 | 行動の意味・範囲・統計 | `tables/action_stats.csv`（**済**） |
| A4 | 関節分布ヒストグラム | `figures/joint_*_hist.png`（**済**） |
| A5 | 無次元化後の比較 | `figures/joint_*_nondim_hist.png`（**済**） |
| B1 | 同一入力でのエキスパート出力差 | `tables/expert_same_input.csv`（**済**） |
| B2 | PCA / UMAP・t-SNE | `figures/embedding_*.png`（**済**・PCA+t-SNE） |
| B3 | 歩容比較 | `tables/gait_metrics.csv`（**済**・H5 オフライン） |
| B4 | 中間表現 CKA（任意） | `tables/cka.csv` |
| C1 | AD データセット構造 | `results/batch_sample.json`（**済**） |
| C2 | 履歴の改善プロット | `figures/reward_over_history_*.png`（**済**） |
| C3 | 報酬スケール比較 | `tables/reward_scale.csv`（**済**） |
| D1 | 論文↔コード対応表 | `tables/ad_paper_code_map.md`（**済**） |
| D2 | 順伝播 shape 追跡 | `results/forward_shapes.json`（**済**） |
| D3 | Attention 可視化 | `figures/attention_*.png`（**済**） |
| — | まとめレポート | `report.md`（**済**・B4 スキップ） |

## 実行方法

各スクリプトは `scripts/` に追加していく。稼働中の学習プロセスには触れない。

```bash
cd /workspace/vintix_go2/understanding_analysis
# 例: python scripts/a1_robot_specs.py
# D3: python scripts/d3_attention_viz.py
```

## 実行ログ

### 2026-11-29 22:00 UTC — D3 Attention 可視化 + report.md
- **分かったこと:** All_onegroup 0015_epoch の last-query Attention は直近寄り（last 16 ≈**48%**）だが **>64 にも ≈26%**。エントロピー ≈**4.62–4.66** nats（均一 5.55）。Go1/Go2（ID）と DR narrow seed007/086（OOD・`add_task`）で質量配分はほぼ同じ → OOD 失敗の主因は「注意の崩壊」ではなさそう。頭 0 は尖り（熵≈2.5）、頭 2–3 は広い
- **実行内容:** `scripts/d3_attention_viz.py`（CPU）。学習済み ckpt をロード。Attention はプロセス内 monkey-patch で捕捉（ディスク上の学習コード未変更）。窓 L=256・後期 H5。`report.md` に A1〜D3 を要約（B4 スキップ）
- **結果:** `figures/attention_*.png`（5 枚）、`tables/attention_summary.md`、`results/d3_attention.json`、`report.md`
- **次:** #28 完了条件を満たしたため close。本線は #11 seed4 完了待ち → seed5

### 2026-11-29 21:25 UTC — D2 順伝播 shape 追跡
- **分かったこと:** 本線 1 回の順伝播は obs/acs/rew 埋め込み（127+127+2）→ SAR トークン **`[1,1024,256]`** → Transformer 3 層（各段同 shape）→ 頭で **`[1024,12]`**。`inner_ep_pos_enc=False` のためエピソード PE は無く、位置は ALiBi のみ。All_onegroup はグループ **1** なのでエンコーダもデコーダも **1 組**（4 機共有）。総パラメータ **1,231,706**（うち Transformer **991,616**）。「デコーダがロボット差を担う」はグループ分割時にのみ構造上分離される
- **実行内容:** `scripts/d2_forward_shapes.py`（CPU）。`train_config.yaml` で `Vintix.init_model`（重み未ロード・shape のみ）。メタデータは All_onegroup 0015_epoch。学習コード未変更
- **結果:** `tables/forward_shapes.md`、`results/forward_shapes.json`
- **次:** D3（Attention 可視化）

### 2026-11-29 20:52 UTC — D1 論文↔コード対応表
- **分かったこと:** 本リポの歩行 AD は **Vintix 実装**（AD の連続行動版）。AD 原論文との主な差は **1 step=1 トークン（SAR スタック）**・損失 **MSE**・位置 **ALiBi**。本線は context_len=**1024** / depth=**3** / hidden=**256**（公式 Vintix は L=8192 / depth 20 / dim 1024）。データ収集は (A) ε ノイズ蒸留（`collect_ad_data_parallel.py`・既存 4 機）と (B) 真の PPO 学習履歴（#11 `dr_robots_multiseed_history`）の 2 系統。`body_conditioning` は論文外の拡張
- **実行内容:** `scripts/d1_paper_code_map.py`（CPU）。参照: arXiv:2210.14215 / 2501.19400 と `vintix/vintix.py`・encoder/head/model・設定。学習コード未変更
- **結果:** `tables/ad_paper_code_map.md`（12 行）、`results/d1_paper_code_map.json`
- **次:** D2（順伝播 shape 追跡）

### 2026-11-29 20:17 UTC — C3 報酬スケール比較
- **分かったこと:** 1 ステップ報酬の raw std は機体間で最大/最小 **1.50×**（Go1 0.0235 / A1 0.0156）。mean は A1 が Go1 の **1.70×**（負側テールが薄いため）。`reward_scale` は全機 **1.0**。エンコーダは観測・行動と違い報酬を mean/std 正規化せず `reward_scale * prev_reward` のみ（`individual_task_encoder.py`）。中央値は近い（p50 ≈0.014–0.018）ので、成功時の報酬天井は揃い、差は失敗ステップの量に出る
- **実行内容:** `scripts/c3_reward_scale.py`（CPU）。H5 `env_0000` の全ステップ＋同名 JSON の meta。学習コード未変更
- **結果:** `figures/reward_scale_per_step_hist_overlay.png` / `_zscored_hist_overlay.png` / `_mean_std_by_robot.png`、`tables/reward_scale.*`、`results/c3_reward_scale.json`
- **次:** D1（論文↔コード対応表）

### 2026-11-29 19:42 UTC — C2 履歴の改善プロット
- **分かったこと:** 4 機ともエピソード累積報酬は収集順で**明確に改善**する（early→late の Δ return: Go1 **+4.4** / Go2 **+8.1** / A1 **+6.2** / MiniCheetah **+7.8**）。初期は短い転倒（len≈11–12、return≈−0.5）が大半で、エピソード番号の後半 10% で return と完走寄り長さが跳ねる（frac≥900: 0→0.13〜0.46）。AD の「上達の履歴」前提はデータ上は満たされる。ただしエピソード数ベースでは改善が末尾に集中し、窓の一様サンプルでは成功区間の重みがステップ数に比例して増える
- **実行内容:** `scripts/c2_reward_over_history.py`（CPU）。H5 `env_0000` を `step_num==0` で分割しエピソード return / length を収集順プロット。学習コード未変更
- **結果:** `figures/reward_over_history_episode_return.png` / `_episode_length.png` / `_rolling_overlay.png`、`tables/reward_over_history.*`、`results/c2_reward_over_history.json`
- **次:** C3（報酬スケール比較）


### 2026-11-29 19:06 UTC — C1 AD データセット構造
- **分かったこと:** 学習設定どおり 1 サンプルは長さ **1024** の連続窓（`observation` `[1024,33]`、`action`/`prev_action` `[1024,12]`、`prev_reward` `[1024,1]`）。バッチは `[4, 1024, …]`。トークンは **1 ステップ＝1 トークン**で `(prev_reward, prev_action, observation) → action`（emb 127+127+2=256）。H5 は 4 機とも chunks 21・proprio 33 次元。Go1 sample0 では `step_num==0` が **82** 回（学習初期の短い転倒エピソードが連なる）。Go1 窓数 **624635**
- **実行内容:** `scripts/c1_batch_sample.py`（CPU）。`FoundationMapDataset` / `MultiTaskMapDataset`。参照: `configs/train_config.yaml` + `all_onegroup_config.yaml`。学習コード未変更
- **結果:** `tables/ad_batch_structure.md`、`results/batch_sample.json`
- **次:** C2（履歴の改善プロット）

### 2026-11-29 18:35 UTC — B3 歩容比較（H5 オフライン）
- **分かったこと:** Go1 / A1 はストライド周期 **0.30 s**・対角脚ほぼ同位相で **trot**（trot スコア 0.93 / 0.97）。Go2 は周期 **0.60 s**（倍周期の可能性）だが対角は同位相寄りで trot 扱い。MiniCheetah は自己相関ピークが弱く（0.10）周期 **1.0 s** は不確実、位相差は pace 寄り（スコア 0.70）。振幅では MiniCheetah の hip が他機より大きく、calf が小さい。真の接地デューティ・胴体高さ・速度追従誤差は H5 に無く未測
- **実行内容:** `scripts/b3_gait_metrics.py`（CPU）。学習後半 H5 から thigh 自己相関・相互相関。dt=0.02 s。学習コード未変更。GPU 再 sim は未実施（#11 占有）
- **結果:** `tables/gait_metrics.csv` / `.md`、`figures/gait_stride_period_by_robot.png` / `gait_leg_phase_distance_by_robot.png` / `gait_joint_amp_p05_p95_by_role.png`、`results/b3_gait_metrics.json`
- **次:** B4 は任意スキップ可 → C1（AD データセット構造）← 済

### 2026-11-29 18:00 UTC — B2 PCA / t-SNE 埋め込み
- **分かったこと:** 学習後半の走行をロボット色で 2 次元化したところ、点単位の silhouette は全ビューで **≈0**（重なり大）。一方で観測の PCA では MiniCheetah が外側の環、Go2 が内側、Go1/A1 がその間、という歩行周期の入れ子構造が見える。行動のみでも MiniCheetah は上側ループに寄り、Unitree 3 機は中央帯で重なる。B1（同一入力で出力が違う）と併せると、「自然走行の点雲はかなり重なるが、同じ状態への写像は機体ごとに違う」という切り分けになる
- **実行内容:** `scripts/b2_embeddings.py`（CPU）。各機 2500 点・学習後半。ビュー: action（12・オフセット rad）/ observation（33）/ obs+action（45）。StandardScaler → PCA(2) と PCA(≤50)+t-SNE。UMAP 未導入のため t-SNE を使用。学習コード未変更
- **結果:** `figures/embedding_{pca,tsne}_{action,observation,obs_action}.png`、`results/b2_embeddings.json`
- **次:** B3（歩容比較）

### 2026-11-29 17:25 UTC — B1 同一入力でのエキスパート出力差
- **分かったこと:** 同じ 45 次元観測を 4 機のエキスパートに入れても、相対オフセット（`action×0.25`）の平均ペアワイズ L2 は **≈1.16–1.21 rad**（Unitree 3 機だけでも **≈0.73–0.91 rad**）。Go1 学習後半観測（n=2000）では Go1–A1 が最も近く **0.53 rad**、Go1–Go2 は **1.23 rad**。役割平均では calf が Go1 **+0.223** / Go2 **−0.172** / MiniCheetah **−0.207** rad と符号が分かれる。相対でも差が大きい → 単なる default 姿勢オフセットでは説明できない戦略差の候補
- **実行内容:** `scripts/b1_same_input.py`（CPU のみ）。ckpt: Go1 `model_2000` / Go2 `1000` / A1 `350` / MiniCheetah `2990`。入力セット: 合成 8 状態、Go1 学習後半 2000、4 機プール 2000。学習コード未変更
- **結果:** `tables/expert_same_input.csv` / `.md`、`figures/expert_same_input_*_{pairwise_l2_offset_rad,role_mean_offset_rad}.png`、`results/b1_same_input.json`
- **次:** B2（行動・観測の PCA / UMAP）← 済

### 2026-11-29 16:50 UTC — A5 無次元化後の比較
- **分かったこと:** 角速度を ω0=√(g/L) で割っても機体間の分布差はほぼ縮まない（役割別 mean の std 比 = shrink_ratio: hip **0.99** / thigh **1.06** / calf **0.97**）。脚長は 0.400–0.485 m と近いため ω0 差は小さい。関節角・行動オフセットはもともと \[rad\]（無次元）で、A4 の thigh/calf 山ずれはスケールでは説明できない
- **実行内容:** `scripts/a5_nondim_compare.py`。定義: ˙q* = ˙q / √(g/L)、角度・行動は再スケールなし。学習コード未変更
- **結果:** `figures/joint_role_dof_vel_before_after_nondim.png` / `joint_role_dof_vel_nondim_hist.png` / `joint_dof_vel_nondim_hist.png`、`results/a5_nondim_compare.json`
- **次:** B1（同一入力でのエキスパート出力差）

### 2026-11-29 16:15 UTC — A4 関節分布ヒストグラム
- **分かったこと:** 役割別（hip/thigh/calf）に重ねると、**thigh の関節角オフセット**で MiniCheetah が +0.3〜0.5 rad 側に別山、**calf** で A1 が −0.5〜−0.3 rad 側に別山。行動オフセットでも calf は Go1 寄り正・MiniCheetah 寄り負で山がずれ、A3 の平均差が分布形状としても見える。H5 の `proprio_observation` は **33 次元**（前回行動なし）。`dof_vel` は観測スケール 0.05 を戻して [rad/s] で描画
- **実行内容:** `scripts/a4_joint_histograms.py`。各機学習後半 ≈5×10⁴ step。12 関節パネル＋役割集約図。学習コードは未変更
- **結果:** `figures/joint_dof_pos_offset_hist.png` / `joint_dof_vel_hist.png` / `joint_action_offset_hist.png` / `joint_role_dof_pos_offset_hist.png` / `joint_role_action_offset_hist.png`、`results/a4_joint_histograms.json`
- **次:** A5（無次元化後の比較）

### 2026-11-29 15:35 UTC — A3 行動パイプライン + 走行統計
- **分かったこと:** 行動はトルクではなく `target_dof_pos = clip(action) * 0.25 + default_dof_pos`。学習後半のオフセット平均 [rad] は Go1 **+0.082** / Go2 **+0.041** / A1 **≈0** / MiniCheetah **-0.121**（機体間差 ≈0.20 rad）。前脚 calf の平均は Go1 正・A1 負。MiniCheetah は関節名が異なり横断比較には役割対応が必要
- **実行内容:** `scripts/a3_action_stats.py` を追加・実行。各機 `data/*_trajectories` の env_0000・学習後半 2 チャンク（各 ≈5×10⁴ step、報酬 mean ≈0.020–0.022）を集計。学習コードは未変更
- **結果:** `tables/action_pipeline.md` / `tables/action_stats.csv` / `results/a3_action_stats.json`
- **次:** A4（関節ごとのヒストグラム）

### 2026-11-29 15:00 UTC — A1 仕様表 + A2 観測レイアウト
- **分かったこと:** Go1/Go2/A1/MiniCheetah の質量は **13.1 / 15.0 / 13.7 / 8.3 kg**、脚長は **0.426 / 0.426 / 0.400 / 0.485 m**。制御は 4 機とも **kp=20, kd=0.5, action_scale=0.25**。DR narrow 100 体の質量は **10.6–19.5 kg**（mean 14.9）、脚長 **0.21–0.76 m**（mean 0.44）。観測は 4 機とも **同一 45 次元**（角速度3・重力3・指令3・関節角12・関節速度12・前回行動12）。線形速度は観測に入っていない
- **実行内容:** `scripts/a1_robot_specs.py` を追加・実行（URDF=`embodiment_schema.parse_urdf_physics`、制御=`train.py` の `get_*_cfgs`）。A2 は各 `*_env.py` の `obs_buf` を照合して `tables/obs_layout.md` を作成。学習コードは未変更
- **結果:** `tables/robot_specs.csv` / `.md`、`results/a1_robot_specs.json`、`tables/obs_layout.md`
- **次:** A3（行動の意味・エキスパート走行の統計）

### 2026-11-29 23:57 JST — Issue 起票と解説ページ
- Issue [#28](https://github.com/ishiishiishii/vintix/issues/28)（`task` + `autopilot`）を作成
- Notion 解説ページを新設（用語集・A〜D 詳細）: https://app.notion.com/p/AD-427d65e6123f81fba42fe48264faf374
- ローカル詳細ガイド: `GUIDE.md`
- autopilot を `schedule_mode=active`（約 30 分間隔）にして消化開始
- 次: A1（ロボット仕様一覧表）
