# 現状理解解析レポート（Issue #28）

学習コードは変更していない。成果物は本ディレクトリの `tables/` `figures/` `results/`。
Notion: [現状理解解析](https://app.notion.com/p/AD-427d65e6123f81fba42fe48264faf374)

## 全体の結論（短く）

1. **観測は 4 機とも同じ 45 次元**（H5 の proprio は 33）。行動は `action×0.25 + default` の角度オフセット。
2. **同一入力でもエキスパート出力は機体間で ≈1.2 rad** 違う（相対オフセット）。点雲は重なるが写像は違う。
3. **√(g/L) 無次元化では角速度差は縮まない。** 差はスケールだけでは説明できない。
4. **AD データは「上達の履歴」**（early→late で return +4〜+8）。1 サンプルは 1024 ステップ窓、1 step=1 token。
5. **All_onegroup はエンコーダもデコーダも 4 機共有。** 「デコーダが機体差を担う」は構造上成立しない。
6. **Attention は直近寄りだが遠い履歴も使う**（last-query で last 16 ≈48%、>64 ≈26%）。**ID と DR-OOD で質量配分はほぼ同じ**（エントロピー ≈4.6 nats）。OOD 失敗の主因は「注意の崩壊」ではなさそう。

B4（CKA）は任意のためスキップ。

---

## A. ロボットの中身

### A1 仕様
- 質量 [kg]: Go1 13.1 / Go2 15.0 / A1 13.7 / MiniCheetah 8.3
- 脚長 [m]: 0.426 / 0.426 / 0.400 / 0.485
- 制御: 全機 `kp=20, kd=0.5, action_scale=0.25`
- DR narrow 100 体: 質量 10.6–19.5 kg、脚長 0.21–0.76 m
- 成果物: `tables/robot_specs.csv`

### A2 観測
- 環境観測 **45 次元**同一（角速度3・重力3・指令3・関節角12・関節速度12・前回行動12）。線形速度なし。
- H5 `proprio_observation` は **33 次元**（前回行動なし）。
- 成果物: `tables/obs_layout.md`

### A3 行動
- `target_dof_pos = clip(action) * 0.25 + default_dof_pos`
- 学習後半オフセット平均 [rad]: Go1 **+0.082** / Go2 **+0.041** / A1 **≈0** / MiniCheetah **−0.121**
- 成果物: `tables/action_pipeline.md` / `action_stats.csv`

### A4 関節分布
- thigh 角で MiniCheetah が +0.3〜0.5 rad に別山、calf で A1 が −0.5〜−0.3 rad に別山。
- 成果物: `figures/joint_*_hist.png`

### A5 無次元化
- ˙q* = ˙q/√(g/L) でも役割別 mean の機体間ばらつきはほぼ不変（shrink_ratio ≈0.97–1.06）。
- 成果物: `figures/joint_role_dof_vel_before_after_nondim.png`

**気づき:** 「絶対行動で外挿しにくい」は、(1) オフセット＋機体固有 default、(2) 同一入力での出力差、(3) 分布の山ずれ、で支持される。単純な形態スケール正規化だけでは足りない。

---

## B. エキスパート比較

### B1 同一入力
- 相対オフセット平均ペアワイズ L2 ≈ **1.16–1.21 rad**（Unitree のみでも ≈0.73–0.91）。
- Go1 後半観測: Go1–A1 **0.53**、Go1–Go2 **1.23** rad。
- 成果物: `tables/expert_same_input.csv`

### B2 埋め込み
- silhouette ≈0（点単位は重なる）。観測 PCA で MiniCheetah が外側環、Go2 が内側。
- 「分布は重なるが写像は違う」と B1 が両立。
- 成果物: `figures/embedding_{pca,tsne}_*.png`

### B3 歩容
- Go1/A1: 周期 **0.30 s**・trot（スコア 0.93/0.97）。Go2: 0.60 s だが trot 寄り。MiniCheetah: 周期不確実・pace 寄り（0.70）。
- 接地デューティ・高さ・速度追従は H5 に無く未測。
- 成果物: `tables/gait_metrics.csv`

### B4
- スキップ（任意）。

---

## C. AD データセット

### C1 構造
- 1 サンプル: `[1024, 33]` obs 等。バッチ `[4,1024,…]`。1 step=1 token（emb 127+127+2=256）。
- Go1 sample0 で `step_num==0` が **82** 回（初期の短転倒が密集）。
- 成果物: `tables/ad_batch_structure.md`

### C2 改善
- early→late Δ return: Go1 **+4.4** / Go2 **+8.1** / A1 **+6.2** / MiniCheetah **+7.8**
- AD の「上達の履歴」前提はデータ上満たされる。
- 成果物: `figures/reward_over_history_*.png`

### C3 報酬スケール
- raw std 最大/最小 **1.50×**。mean は A1/Go1 **1.70×**。`reward_scale=1.0`。エンコーダは報酬を z 正規化しない。
- 成果物: `tables/reward_scale.csv`

---

## D. AD モデル

### D1 論文↔コード
- 歩行 AD = **Vintix**。AD 原論文との差: 1token / MSE / ALiBi。本線 L=1024 / depth3 / dim256。
- データ系統: (A) ε 蒸留 4 機、(B) 真の PPO 履歴（#11）。`body_conditioning` は論文外。
- 成果物: `tables/ad_paper_code_map.md`

### D2 順伝播 shape
- SAR `[1,1024,256]` → Transformer×3 → `[1024,12]`。All_onegroup はグループ **1**（共有エンコーダ／デコーダ）。総パラ **1.23M**。
- 成果物: `tables/forward_shapes.md`

### D3 Attention（学習済み All_onegroup 0015_epoch）
- 窓 L=**256**（後期 H5）。ID: Go1/Go2。OOD: DR narrow seed007/086（`add_task` で登録、All_onegroup 学習軌跡外）。
- last-query（層×頭平均）:

| Case | Entropy [nats] | Mass last 16 | Mass >64 |
|------|----------------|--------------|----------|
| Go1 (ID) | 4.643 | 0.481 | 0.259 |
| Go2 (ID) | 4.659 | 0.480 | 0.261 |
| DR007 (OOD) | 4.622 | 0.468 | 0.273 |
| DR086 (OOD) | 4.613 | 0.468 | 0.259 |

- 均一分布は 5.545 nats。ピークはほぼ現在ステップ。頭 0 は尖り（熵≈2.3–2.7）、頭 2–3 は広い（≈4.9–5.3）。
- **読み:** 直近だけではない（>64 に ≈26%）。一方 ID/OOD で質量配分はほぼ同じ → OOD での歩行失敗は「注意が履歴を見なくなる」だけでは説明しにくい（表現・デコーダ側の候補が残る）。
- 成果物: `figures/attention_*.png`、`tables/attention_summary.md`、`results/d3_attention.json`

---

## 主仮説への含意

| 仮説・疑問 | この解析での位置づけ |
|------------|----------------------|
| 絶対行動だから OOD に外挿しにくい | **支持**（B1・A3・A4） |
| 無次元化で揃う | **不支持**（A5） |
| AD 履歴に改善があるか | **支持**（C2） |
| デコーダが機体差を担う | All_onegroup では **構造上不成立**（D2） |
| Attention が OOD で崩れるか | **今回の指標では崩れていない**（D3） |

次の実験設計（身体条件付け・グループ分割・DR 履歴学習）は、上記の「言える／言えない」を前提にする。
