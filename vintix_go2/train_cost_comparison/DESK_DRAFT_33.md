# PPO vs Vintix 訓練コスト比較（机上）
Issue: [#33](https://github.com/ishiishiishii/vintix/issues/33)

単位の注意: PPO はオンライン相互作用（環境ステップ）、Vintix はオフライン蒸留（遷移数・更新）。併記するが単純な「どちらが安い」にはしない。

## Go1 PPO（`go1-walking`）
| 項目 | 300 iter | 2000 iter |
|---|---:|---:|
| num_envs × steps/env | 4096 × 24 | 同左 |
| 環境ステップ目安 | 2.95e7 | 1.97e8 |
| 近似更新回数（iter×2? 要確認） | 記載は iter 数 300 / 2000 | 同左 |
| 近似パラメータ（actor+critic MLP） | ≈3.77e5 | 同左 |
| 壁時計（既存計測） | ≈0.87 h | ≈4.24 h |

出典メモ: `vintix_go2/train_cost_comparison/go1_desk_raw.json`

## Go1 系 Vintix（5 epoch・同型設定）
共通設定の目安: context=2048, sparsity=128, batch=8, grad_accum=8, epochs=5。`Steps per epoch: 85280`（#30 学習ログ）。

| ラン | データ | パラメータ数（state_dict） | 壁時計（ckpt mtime） | 備考 |
|---|---|---:|---:|---|
| #30 観測連結 | narrow 成功 65 体 | **1,232,722** | ≈**16.0 h**（2026-12-01 13:27 → 12-02 05:27） | obs concat で #21 より +1016 |
| #29 専用エンコーダ | 同上 | **1,301,082** | ≈**16.7 h**（11-30 08:00 → 12-01 00:40） | body encoder で #21 より +6.9e4 |
| #21 形態なし | 同上 | **1,231,706** | ckpt mtime 同一で壁時計不明 | `go1_data1M` と同数 |
| `go1_data1M_5epochs` | 10×1e6 transitions | **1,231,706** | ログから追記予定 | #31 の比較先 |

パラメータは各 `0004_epoch` の `torch.load` → tensor `numel` 合計（2026-12-02 計測）。

## #31 向け合算の書き方（案）
- **PPO 300×10 本:** 壁時計 ≈0.87×10 ≈ **8.7 h**（直列想定。並列なら短縮）＋環境ステップ ≈2.95e7×10
- **ノイズ蒸留データ:** 10×1e6 transitions（専門家学習とは別コスト）
- **Vintix 5 epoch:** 上記 ≈16 h 前後（実測で置き換え）
- 比較表では「専門家学習」「データ収集」「蒸留学習」を列で分ける

## まだ足りないこと
- `go1_data1M_5epochs` の実壁時計・更新回数
- #30/#29 の正確なパラメータ数
- PPO の「更新回数」定義（iter か epoch 内 optimizer step か）を本文で固定
