# 形態 FiLM 条件付け AD（設計のみ・未承認）

Issue: [#38](https://github.com/ishiishiishii/vintix/issues/38)  
比較: [#21](https://github.com/ishiishiishii/vintix/issues/21) / [#29](https://github.com/ishiishiishii/vintix/issues/29) / [#30](https://github.com/ishiishiishii/vintix/issues/30)  
状態: **実装・学習は未着手**（`needs-decision`。学習見積もり ≈16 h）

## いま分かっていること（2026-12-16 机上）

### 1. #30 の質量崖は「形態ベクトルが学習分布外」では説明できない

学習セット（narrow 成功 65 体）の body z-score L2: 平均 2.69 / P95 4.00 / 最大 5.02。  
Go1 基準 raw 質量 13.10 kg（学習質量帯 10.63–19.52 kg の内側）。

| 質量倍率 | raw 総質量 | z(total_mass) | body L2 | 学習体のうち L2 がより大きい割合 |
|---------:|----------:|--------------:|--------:|--------------------------------:|
| 1.0× | 13.10 kg | −0.56 | 1.86 | 78.5% |
| **1.25×（#30 崖）** | **16.38 kg** | **0.70** | **2.61** | **55.4%** |
| 1.5×（#21 崖） | 19.65 kg | 1.95 | 3.91 | 9.2% |

#30 が完走 0% になる **1.25×** では、形態ベクトルは学習分布の中央寄り。  
したがって「スケール後 Go1 の 8 次元が未知すぎて壊れた」は主因にならない。  
可能性として残るのは、(a) 形態条件付けが ID 寄りに効いて OOD 物理を悪化させる、(b) 入れ方（連結）が乗法相互作用を持たない、(c) ベクトル内容そのものが有害／無関係、の切り分け。

大きさ軸では 1.1× で L2≈3.39（P95 付近）、1.2× で L2≈5.13（学習最大超え）。大きさ崖は分布外寄りの寄与もありうるが、質量崖とは別議論。

### 2. 共通コード改変の要否（#30 と同型）

#29/#30 はどちらも `vintix_go2/vintix/` と `scripts/train_vintix.py` / `save_vintix.py` にフラグを足した。  
実験ディレクトリ差し替えだけでは、学習ループが読む `IndividualTaskEncoderNew` / dataloader に届かない。

**FiLM を入れるときの最小共通タッチ面（案）:**

| 箇所 | 変更 |
|------|------|
| `vintix/nn/individual_task_encoder.py` | `body_film=True` 時、`BodyParamEncoder` の出力を token ではなく γ,β（obs emb 次元）にし、`obs_emb` に `γ⊙h+β`。既存 `body_conditioning`（先頭）・`obs_body_concat` とは排他 |
| `scripts/train_vintix.py` | フラグ `body_film`、config 保存、`body_params_path` 必須 |
| `vintix/data/torch_dataloaders.py` | `body_param` をサンプルに載せる（#29 と同経路。観測次元は増やさない） |
| `scripts/save_vintix.py` | 評価時に body を渡す（concat ではなく conditioning） |
| `vintix/vintix.py` | conf から `body_film` / `body_dim` を Encoder へ |

実験ディレクトリ側: `train.sh` / `eval_go1_*` / `scaled_go1_body_params.py`（#30 からコピー）のみ。  
**結論:** #30 と同程度の共通コード改変が必要。差し替えだけで済む現実的な経路は無い。承認時は「フラグ追加を許可する」決定が要る。

### 3. 層の推奨（承認用）

1. **第一候補:** 観測エンコーダ出力（`obs_emb`）への FiLM — 行動を出す塔の直前で形態依存の再パラメータ化（MorFiC / MorphMimic の趣旨を Vintix に移植）
2. **やらない:** critic-only FiLM（本リポの蒸留経路に critic が無い）
3. **後回し:** Transformer 全層 FiLM（改変面が広い）

ベクトルは #29/#30 と同じ 8 次元 z-score のまま（入れ方だけ変える）。FiLM でも崖が #30 より外側へ出なければ、次はベクトル内容／条件付け自体の是非へ切り替える。

## 承認後の作業（まだやらない）

- [ ] 共通フラグ実装（上記表）
- [ ] `vintix_go2/dr_narrow_morph_film/` に学習・評価オーケストレーション
- [ ] epochs=5・narrow 65・Go1 mass+size（#21/#30 同条件）
- [ ] 完走率＋ return の図、Notion「形態情報付きAD」追記

## 出典

- body 統計: `dr_narrow_morph_conditioned/configs/body_params.json`
- スケール手順: `dr_narrow_morph_obs_concat/scripts/scaled_go1_body_params.py`
- 文献表: Issue #38 本文
