# 形態ベクトル寸法チャンネル学習アブレーション（設計のみ・未承認）

Issue: [#40](https://github.com/ishiishiishii/vintix/issues/40)  
比較: [#39](https://github.com/ishiishiishii/vintix/issues/39)（評価時摂動・完了） / [#30](https://github.com/ishiishiishii/vintix/issues/30)（obs concat） / [#38](https://github.com/ishiishiishii/vintix/issues/38)（FiLM・後回し推奨） / [#21](https://github.com/ishiishiishii/vintix/issues/21)（形態なし）  
状態: **学習は未着手**（`needs-decision`。学習見積もり ≈16 h、合計 20–24 h → 12 h ガード超過のため自動起動しない）。`scripts/build_mass_only_body_params.py`・`configs/body_params_mass_only.json`・`train.sh`・評価入口（`eval_go1_*` / `scaled_go1_body_params.py`）は準備済（2026-12-18）

## いま分かっていること（#39 から）

同じ #30 重み・同じ物理で、評価時に渡す 8 次元だけを変えた結果（5 seed、完走率 % / return）:

| 物理 | true | zero | mismatch | mass_only | size_only |
|------|-----:|-----:|---------:|----------:|----------:|
| 質量 1.25× | **0** / 4.04 | 100 / 9.08 | 93.2 / 8.05 | （≡true） | （≡mismatch） |
| 大きさ 1.1× | **0** / 2.17 | 100 / 8.82 | 98.8 / 7.93 | **98.8** / 7.93 | **0** / 2.17 |

読み取り:

1. 真の形態ベクトルを渡すこと自体が両崖で害（仮説「zero で崩壊」は棄却）。
2. 大きさ崖の直接原因は **寸法 6 次元の告知**（`size_only`≡`true`、`mass_only`≡`mismatch`）。
3. したがって次の本線は「入れ方（FiLM）」より **学習時から寸法チャンネルを落とす／固定する**（本 Issue）。

出典 CSV: `../dr_narrow_morph_vec_ablation/results/ablation_summary.csv`

## 設計の推奨回答（判断待ち 3 点）

| # | 問い | **推奨** | 理由 |
|---|------|----------|------|
| 1 | 第1波は mass_only のみか、size_fixed_mean も同時か | **mass_only のみ** | GPU ≈16 h×2 を避ける。#39 で「寸法を真にしない」効果が既に強い。B は A が崖を動かすか見てから |
| 2 | 次元を 2 に落とすか、8 次元マスクか | **8 次元マスク**（寸法 6 を学習セット平均＝z≈0 に固定） | #30 と Encoder 入力次元・共通フラグをそのまま共有できる。共通コード改変ゼロ。評価時も同じマスク規則 |
| 3 | #38 FiLM は待つか | **待つ** | 同じ 8 次元の乗法化だけでは、寸法告知の害を消せる見込みが薄い（#39） |

## 条件の定義（承認後）

スキーマは `scripts/embodiment_schema.py` の `BODY_PARAM_NAMES`（8）:

`total_mass_kg`, `base_mass_kg`, `base_length_m`, `base_width_m`, `base_height_m`, `thigh_length_m`, `calf_length_m`, `leg_length_m`

### 条件 A（第1波・推奨）: `mass_only`（8 次元マスク）

- 学習・評価とも raw ベクトルを作ったあと、寸法 6 次元を **学習セット `body_stats.mean` の raw 値**に置き換える（質量 2 だけタスク／評価体の真値）。
- z-score 正規化は #30 と同じ `body_stats`（マスク後に適用でも、平均固定なら寸法の z≈0）。
- 物理シミュレーション側の大きさ・質量スケールは従来どおり。**告知だけ**寸法を平均に固定。

### 条件 B（第2波・任意）: `size_fixed_mean` との差は実質 A と同型

Issue 本文の B は「8 次元のまま寸法を学習平均固定」。推奨の A（マスク）と実装が一致する。  
本当に次元を 2 に落とす案は、共通の `obs_body_concat` が body_dim を読むためフラグ改変が要り、**第1波ではやらない**。

### 対照

| 対照 | 意味 |
|------|------|
| #30 `0004`（または追加 epoch 採用 ckpt） | 学習時も真の 8 次元 |
| #21 | 形態なし |
| #39 評価時 `mass_only` / `true` | 学習は真 8 次元・評価だけ切った場合 |

## 実装方針（承認後・共通コードは触らない）

| 部品 | 方針 |
|------|------|
| `configs/body_params.json` | #30 からコピーしたうえで、全 train task の寸法 6 を mean に置換するビルドスクリプトを本ディレクトリに置く |
| 学習 | #30 `train.sh` をコピーし、上記 json と `save_dir` だけ差し替え（`obs_body_concat=true` 維持） |
| 評価 | #30 `eval_go1_worker` / `scaled_go1_body_params` を継承し、スケール後ベクトルにも同じ寸法マスクを適用 |
| ブランチ | `exp/dr-narrow-morph-mass-only`（承認後に `main` から切る） |
| W&B | `WANDB_MODE` を disabled にしない（キー無ければ offline） |

差し替えだけで足りる根拠: #39 も `body_params.json` の中身だけ変えて評価した。学習側も同じ経路。

## 評価プロトコル

| 項目 | 値 |
|------|-----|
| 格子 | Go1 質量・大きさ。#21/#30 と同型。早期打ち切り（崖で完走≈0 なら遠方スキップ） |
| 指標 | **完走率＋ return**（片方だけ禁止） |
| シード | 評価 0–9（または本線に合わせて 10）。学習 seed=5 |
| epochs | 5（#30 初期と同型）。頭打ち判定は別 Issue |

成功の見方（事前登録）:

- 大きさ 1.1× で完走が #30 true（0%）より明確に回復（#39 mass_only の 98.8% に近づく）→ 仮説支持
- 質量 1.25× も改善するなら、寸法チャンネルが質量崖にも寄与していた可能性
- どちらも #30 と同程度に崩れる → 「学習時も寸法を見ていた」以外の要因（連結そのもの等）を疑う

## 見積もりとガード

- 学習 ≈16 h ＋ Go1 評価 ≈4–8 h → **20–24 h**（`MAX_NEW_GPU_HOURS=12` 超過）
- 自動起動しない。承認後に `autopilot` 付与または手動起動
- #30 追加 epoch は完了済み（採用 ep5）。GPU が空いても 12 h ガードのため自動起動はしない

### 任意の第0波プローブ（12 h ガード内・承認時の選択肢）

本線（5 epoch＋全格子）とは別に、承認だけ先に取りたい場合の短い案:

| 項目 | 値 |
|------|-----|
| 学習 | **3 epoch**（#30 実績 ≈3.2 h/epoch → ≈**9.6 h**） |
| 評価 | 大きさ **1.1×** と基準 **1.0×** のみ（各 5 seed 程度）。質量格子は本線へ回す |
| 合計見積もり | ≈**11 h**（学習＋煙評価） |
| 判定 | 1.1× 完走が #30 true（0%）より明確に上がれば本線 5 epoch へ進む材料。上がらなければ「学習時マスクでも足りない」疑いが強まる |

本線推奨は依然 **5 epoch・mass_only・全格子**。プローブは「承認を 12 h 内ジョブに載せる」ための選択肢。

## 承認後の作業チェックリスト

- [ ] 上記推奨でよいか Issue で確認（または修正指示）
- [ ] `exp/dr-narrow-morph-mass-only` ブランチ＋本ディレクトリに train/eval オーケストレーション
- [ ] body マスク json 生成スクリプト
- [ ] 5 epoch 学習 → Go1 mass+size 評価 → 図（完走＋return）
- [ ] Notion「形態情報付きAD」・README 実行ログ・#38 への含意コメント

## 文献（Issue #40 本文の表を正とする）

MorFiC（質量・関節中心）／GenLoco（相関付きサイズ）／HIB（特権の絞り込み）を主採用。McARL の長さ次元は #39 と衝突するため無条件採用しない。

## 出典パス

- #39 集計: `../dr_narrow_morph_vec_ablation/results/ablation_summary.csv`
- #30 設定: `../dr_narrow_morph_obs_concat/configs/body_params.json`、`train.sh`
- スキーマ: `../scripts/embodiment_schema.py`
- FiLM 設計（後段）: `../dr_narrow_morph_film/DESIGN.md`
