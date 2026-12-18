# 形態ベクトル寸法チャンネル学習アブレーション

Issue: [#40](https://github.com/ishiishiishii/vintix/issues/40)  
状態: **設計＋学習用 body マスク準備まで**。学習・評価はユーザー承認後（`needs-decision`・見積もり 20–24 h）。

詳細設計・推奨判断・見積もりは [`DESIGN.md`](DESIGN.md) を正とする。

## 準備済みアーティファクト（学習は未起動）

| 部品 | パス |
|------|------|
| マスク付き body_params | `configs/body_params_mass_only.json`（66 task・寸法6＝train mean・質量2＝真値） |
| ビルド脚本 | `scripts/build_mass_only_body_params.py`（#30 `body_params.json` から生成） |

承認後の学習は #30 の `train.sh` をコピーし、`--body_params_path` と `save_dir` だけ差し替える（共通コードは触らない）。

## 実行ログ

### 2026-12-18（tick 20261218_092232）

- **分かったこと / やったこと:** DESIGN 推奨の第1波（8 次元マスク mass_only）向けに、学習用 `body_params_mass_only.json` を生成する脚本を置いた。検証: 全 66 task で寸法 z≈0、質量は #30 と同じ。学習ジョブは起動していない。
- **並行:** #30 追加 epoch は `0011` 済・いま ep12 ≈11%（親 PID 1210488）。本作業は未接触。

### 2026-12-17（tick 20261217_181007）

- **分かったこと / やったこと:** #39 の大きさ崖＝寸法告知が害、という結果を前提に、FiLM（#38）と同型の机上 `DESIGN.md` を書いた。第1波は **8 次元マスクの mass_only のみ**（共通コード改変なし）、#38 は結果待ちを推奨。GPU ジョブは起動していない（見積もり 20–24 h・`needs-decision`）。
- **並行:** #30 追加 epoch は `0007` 済・いま ep8 ≈12%（GPU 占有）。本ディレクトリの作業は学習ジョブ未接触。
