# 形態ベクトル寸法チャンネル学習アブレーション

Issue: [#40](https://github.com/ishiishiishii/vintix/issues/40)  
状態: **設計＋学習用 body マスク＋`train.sh`＋評価入口まで**。学習・評価はユーザー承認後（`needs-decision`・見積もり 20–24 h）。**このディレクトリから学習を起動しない。**

詳細設計・推奨判断・見積もりは [`DESIGN.md`](DESIGN.md) を正とする。

## 準備済みアーティファクト（学習は未起動）

| 部品 | パス |
|------|------|
| マスク付き body_params | `configs/body_params_mass_only.json`（66 task・寸法6＝train mean・質量2＝真値） |
| ビルド脚本 | `scripts/build_mass_only_body_params.py`（#30 `body_params.json` から生成） |
| 学習入口 | `train.sh`（#30 と同型・`body_params`/`save_dir`/`group` のみ差替。W&B は online/offline、disabled 既定なし） |
| 評価入口 | `eval_go1_worker.py` / `eval_go1_pipeline.py` / `run_eval_and_report.sh` / `scripts/scaled_go1_body_params.py`（スケール後に寸法 mean マスク） |

承認後: `setsid nohup bash train.sh` → 完了後 `setsid nohup bash run_eval_and_report.sh`（共通コードは触らない）。

## 実行ログ

### 2026-12-19（tick 20261219_012520）

- **分かったこと / やったこと:** `DESIGN.md` に任意の**第0波プローブ**（3 epoch ≈9.6 h＋1.0×/1.1× 煙評価 ≈合計 11 h）を追記。本線は 5 epoch のまま。学習は未起動（`needs-decision`）。
- **並行:** #11 seed5 収集を `--seeds 5` で再開（残り ≈10.3 h・GPU 占有）。本ディレクトリの学習は起動していない。

### 2026-12-18（tick 20261218_170120）

- **分かったこと / やったこと:** 承認後の評価まで一気に回せるよう、#30 と同型の Go1 mass+size 評価入口を置いた。スケール後ベクトルにも寸法 mean マスクを適用する（机上検証: size 1.1× で寸法 z=0、mass 1.25× で質量だけ ×1.25）。学習・評価ジョブは起動していない。
- **並行:** #30 追加 epoch は `0013` 済・いま ep14 ≈48%（親 PID 1210488）。本ディレクトリの作業は未接触。

### 2026-12-18（tick 20261218_135801）

- **分かったこと / やったこと:** 承認後すぐ起動できるよう `train.sh` を置いた（`obs_body_concat=true`・`--body_params_path=configs/body_params_mass_only.json`・5 epoch・seed=5）。学習ジョブは起動していない。
- **並行:** #30 追加 epoch は `0012` 済・いま ep13 ≈53%（親 PID 1210488）。本ディレクトリの作業は未接触。

### 2026-12-18（tick 20261218_092232）

- **分かったこと / やったこと:** DESIGN 推奨の第1波（8 次元マスク mass_only）向けに、学習用 `body_params_mass_only.json` を生成する脚本を置いた。検証: 全 66 task で寸法 z≈0、質量は #30 と同じ。学習ジョブは起動していない。
- **並行:** #30 追加 epoch は `0011` 済・いま ep12 ≈11%（親 PID 1210488）。本作業は未接触。

### 2026-12-17（tick 20261217_181007）

- **分かったこと / やったこと:** #39 の大きさ崖＝寸法告知が害、という結果を前提に、FiLM（#38）と同型の机上 `DESIGN.md` を書いた。第1波は **8 次元マスクの mass_only のみ**（共通コード改変なし）、#38 は結果待ちを推奨。GPU ジョブは起動していない（見積もり 20–24 h・`needs-decision`）。
- **並行:** #30 追加 epoch は `0007` 済・いま ep8 ≈12%（GPU 占有）。本ディレクトリの作業は学習ジョブ未接触。
