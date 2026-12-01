# 形態情報付き AD（DR narrow 履歴 → Go1 体スケール評価）

Issue: [#29](https://github.com/ishiishiishii/vintix/issues/29)  
ブランチ: `exp/dr-narrow-morph-conditioned`  
比較相手: [#21](https://github.com/ishiishiishii/vintix/issues/21) / `dr_narrow_vintix_bodyscale/`（形態なし）  
Notion: [形態情報付きAD（DR履歴→Go1評価）](https://app.notion.com/p/AD-DR-Go1-428d65e6123f816993faec2cc9b65518)（`428d65e6-123f-8169-93fa-ec2cc9b65518`）

## 目的・問い

多様な体（DR）の成功履歴で Vintix を学習するとき、**コンテキスト先頭に形態ベクトルを明示**すると、形態なし（#21）より Go1 の質量／大きさ／密度一定評価で適応が良くなるか。

## 仮説

履歴だけから体差を読むより、質量・脚長などの要約を明示した方が崖が外側へずれる、または学習分布内の急落が緩和される。

## 文献調査（実装前・5本以上）

| 論文 | 変える量 / 入れ方 | 指標 | 正規化 | 採否 |
|------|-------------------|------|--------|------|
| MorFiC (arXiv:2603.14554) | 質量・関節可動域など要約 → FiLM | 速度・走行 | [-1,1] | 情報の選び方を**採用**。入れ方はまず prepend |
| QWM (arXiv:2604.08780) | 静的形態塔＋毎ステップ再注入 | ゼロショット | スケール不変特徴 | **採用**: 静的信号を埋もれさせない |
| Rapid Embodiment (arXiv:2608.01506) | 関節限界・トルク・質量（oracle／推定） | 横断適応 | 明示／潜在 | **参考** |
| Morphology-Aware Transfer (arXiv:2508.03660) | Transformer **prefix token** | 新形態転送 | PEFT | **採用**: 先頭固定 |
| PolyMorph (arXiv:2610.19615) | 関節–リンク単位トークン＋URDF mask | 多形態歩行 | pad | **参考**（同テンプレでは過剰） |
| ModuMorph (arXiv:2302.11070) | hypernetwork／形態固定 attention | ゼロショット | ノード文脈 | **参考**（次段） |
| Vintix / AD | 履歴蒸留（形態なし） | in-context | グループ | **採用**: #21 と同枠 |

設計決定:

1. **URDF 全文は入れない** — 質量・寸法・脚長などの要約ベクトル（既存 `embodiment_schema` 8 次元を第一候補）。
2. **先頭 body token で開始** — 本リポの `body_conditioning`（系列先頭 prepend）。効きが弱い場合に FiLM／静的塔を検討。
3. **比較は #21 と同条件** — データ（narrow 成功 65 体）、epochs=5、context=2048、sparsity=128、Go1 3 軸・シード 10。

## 方法・設定

| 項目 | 値 |
|------|-----|
| データ | `dr_robots_ppo_history` narrow、reward_last ≥ 15 |
| 形態ベクトル | `scripts/embodiment_schema.py`（URDF SI）± GenLoco morphology 係数（要検討） |
| 学習 | `train_vintix.py --body_conditioning true`（`body_dropout` デフォルトは 0。付けない） |
| 評価 | #21 と同じ `eval_go1` 格子 |
| 起動 | ユーザー合意: #11 の**現ジョブ区切り**で STOP → 学習（シード5の 100 待ちではない） |
| 評価 | `eval_go1_pipeline.py`（#21 と同格子・early-stop）。倍率付き Go1 の body token は `scripts/scaled_go1_body_params.py` |

## 状態

- [x] Issue #29・本 README・Notion ページ作成
- [x] 形態ベクトル定義と `configs/body_params.json` 固定（成功 65 + Go1 holdout、z-score）
- [x] 学習開始（`train.sh`・epochs=5・`body_conditioning=true`）
- [x] 評価パイプライン用意（`eval_go1_pipeline.py` / `run_eval_and_report.sh` / `wait_train_then_eval_resume.sh`）
- [x] 学習 5/5 epoch 完了（`0004_epoch`、2026-12-01 00:40 UTC）
- [x] Go1 評価（mass 1.0× 10 seed + 1.1× 6 seed）→ **基準 1.0×で全滅**のため early-stop で打ち切り
- [x] #11 collect 再開（シード5の 24/100・`dr_narrow_seed024` から、PID 要確認）
- [x] 形態条件付けの失敗原因の一次切り分け（CPU・`DIAGNOSIS.md`）→ 再学習／共通コードは判断待ち

## 形態ベクトル（第1波）

- 定義: `configs/BODY_VECTOR.md`
- データ: `configs/body_params.json`（再生成: `python dr_narrow_morph_conditioned/scripts/build_body_params.py`）
- 学習起動: `train.sh`（READY マーカー必須）
- 評価時スケール: `scripts/scaled_go1_body_params.py`（mass / size / size_density）

## 実行ログ

### 2026-12-01 11:40 UTC: body_dropout をデフォルトオフへ

- **分かったこと:** 第1波は旧デフォルト 0.2 で学習していた。以降は dropout を付けない
- **実行内容:** `train_vintix.py` の `body_dropout` デフォルトを **0.0** に変更（`--body_dropout 0` をわざわざ渡さない）
- **結果:** 予約中の ID 評価には影響なし
- **次:** ID 評価結果待ち

### 2026-12-01 11:25 UTC: 訓練整合 ID 評価を収集1ジョブ区切り後に予約

- **分かったこと:** Go1 評価は未知タスク経路。次の切り分けは学習体内＋既知タスク＋学習時 body（T=1 の未学習スロット行動はスキップ）
- **実行内容:** `scripts/eval_id_train_matched.py` を追加。`STOP` 配置＋ waiter（`logs/wait_collect_job_then_id_eval.sh`）起動。現ジョブ `dr_narrow_seed051` seed5 完了後に morph/base を seed0-2・5envs・5ep で評価し、#11 を再開
- **結果:** 評価は未実施（待機中）。稼働中 collect には kill せず区切り待ち
- **次:** 評価完了後に completion を Issue #29 / 本 README に追記

### 2026-12-01 11:05 UTC: データ／結果の深掘り — 運用ミス否定、未知タスク×body 置換が本体

- **分かったこと:** stats は #21 と完全一致。Go1 body は学習分布の内側寄り。ID タスクでは教師強制・自己フィードとも #21 に近い。一方 **Go1 未知タスク**では morph と #21 の行動が逆相関（cos≈−0.3）。実評価は中央値 15 step で転倒（n=1600）。T=1 で未学習 body スロットを使う非対称はあるが、初手ゼロでも逆相関は残る
- **実行内容:** CPU `analyze_collapse_deep.py` / body ablation。#11 collect には未接触
- **結果:** `DIAGNOSIS.md` 更新。次は GPU 空き時の ID 閉ループ短評価が最優先の切り分け
- **次:** Issue #29 に調査コメント。再学習／共通コードは ID 結果待ち

### 2026-12-01 01:35 UTC: CPU 切り分け — ID 教師強制は #21 と同程度、閉ループ差は未解消

- **分かったこと:** 学習軌跡（`dr_narrow_seed001` 256 step）上の教師強制 MSE は形態あり **0.946** / #21 **0.946** でほぼ同じ。body を正規化・生値・Go1・ゼロに差し替えても MSE はほとんど動かない。一方 body token の L2（≈19）は SAR（≈12）より大きい。先頭は「prepend」ではなく**最初の SAR を捨てて置換**。Go1 未知タスク経路でも行動は有限だが、#21 との行動相関は中程度（≈0.44）で、閉ループの 0% vs 100% は説明しきれない
- **実行内容:** `scripts/diagnose_baseline_collapse.py`（CPU）→ `results/diagnose_baseline_collapse.json` + `DIAGNOSIS.md`。稼働中の #11 collect には未接触
- **結果:** 「ロード破綻」「完全未学習」は否定寄り。次は (1) 学習体内の短評価（GPU 空き時）(2) 実験ディレクトリ再学習（dropout=0 等）(3) 共通コードの真 prepend／スケール揃え、の順で判断が必要
- **次:** Issue #29 の `needs-decision` を具体化して待機。#11 seed5 は **24/100**（`dr_narrow_seed025` 学習中）

### 2026-12-01 00:56 UTC: 学習完了したが Go1 1.0×で完走率 0%（#21 は 100%）

- **分かったこと:** 形態あり Vintix（5 epoch）は Go1 質量 **1.0×** で完走率 **0%**（シード 10/10、平均エピソード長 ≈**16.5** step）。#21 形態なし同条件は完走率 **100%**・長さ 1000。質量 1.1× も 0%（6 seed）。仮説「形態明示で崖が外へ」は**この第1波では検証不能**（基準体で立てない）
- **実行内容:** 学習は 00:40 UTC に `0004_epoch` 到達。waiter が評価開始。基準全滅を確認後、実験ディレクトリの early-stop を「mass@1.0 が死んでいれば全軸 cliff=1.0」に修正し、残り 454 ジョブをスキップして評価終了。#11 STOP を外し `collect.py` を再開（seed5 **23→24** へ）
- **結果:** `eval_go1_status.json`: done=16 / skipped=454 / cliffs 全軸 lo=hi=1.0。CPU 診断では body encoder・順伝播は有限でグループも `quadruped_locomotion` 共有（単純な load 破綻ではなさそう）
- **次:** 失敗が「学習が歩行を獲得していない」のか「body token 推論の系列ずれ」なのかを切り分け。共通コード改修が必要なら `needs-decision`。Issue #29

### 2026-11-30 14:51 UTC: 学習が epoch 2/5、評価パイプラインを先行実装

- **分かったこと:** #11 を seed5 **23/100**（`dr_narrow_seed023` 完了後）で区切り、形態あり学習が進行中。1 epoch ≈**3.35 h**（85280 steps）。ckpt `0000_epoch`（11:21 UTC）・`0001_epoch`（14:43 UTC）済み。いま 3 周目（≈3%）。完了見込み ≈**2026-12-01 00:46 UTC**
- **実行内容:** 学習プロセスには未接触（親 PID **2375928** / `train_vintix.py`）。CPU 側で `eval_go1_worker.py`・`eval_go1_pipeline.py`・`run_eval_and_report.sh`・`logs/wait_train_then_eval_resume.sh` を追加し、waiter PID **2389729** を起動（0004 待ち → 評価 → #11 再開）
- **結果:** `body_conditioning=true`・`body_dim=8` を ckpt config で確認。スケール後 Go1 ベクトルは mass 1.3× で総質量 13.1→**17.0 kg**、size_density 1.2× で質量×1.2³・脚長×1.2
- **次:** 学習完了を待つ。評価後に #21 と比較表を更新。#11 は STOP のまま

### 2026-11-30 06:45 UTC: 形態ベクトルを実験ディレクトリに固定

- **分かったこと:** 第1波は URDF SI 8 次元（質量・胴寸法・脚長）。学習は narrow 成功 65 体の z-score。Go1 は同じ統計の holdout
- **実行内容:** `scripts/build_body_params.py` で `configs/body_params.json` を生成。`train.sh` を用意（GPU 起動はしていない）
- **結果:** 成功 65 タスク + `go1_walking_ad`。総質量レンジ ≈10.6–19.5 kg、脚長 ≈0.21–0.59 m
- **次:** #11 シード5完了 → READY 後に `train.sh`

### 2026-11-30: 設計・記録のみ（学習は待機）

- 文献調査と設計決定を Issue / README / Notion に記録
- #11 はシード5 収集中のため GPU 学習は開始しない
