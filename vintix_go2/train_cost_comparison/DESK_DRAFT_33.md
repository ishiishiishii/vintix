# PPO vs Vintix 訓練コスト比較（机上）
Issue: [#33](https://github.com/ishiishiishii/vintix/issues/33)

単位の注意: PPO はオンライン相互作用（環境ステップ）、Vintix はオフライン蒸留（遷移数・更新）。併記するが単純な「どちらが安い」にはしない。

## Go1 PPO（`go1-walking`）
| 項目 | 300 iter | 2000 iter |
|---|---:|---:|
| num_envs × steps/env | 4096 × 24 | 同左 |
| 環境ステップ目安 | 2.95e7 | 1.97e8 |
| 近似更新回数 | ≈6000（iter×推定 minibatch） | ≈40000 |
| 近似パラメータ（actor+critic MLP） | ≈3.77e5 | 同左 |
| 壁時計（既存計測） | ≈0.87 h | ≈4.24 h |

出典メモ: `vintix_go2/train_cost_comparison/go1_desk_raw.json`

## Go1 系 Vintix（5 epoch・同型設定）
共通設定の目安: context=2048, sparsity=128, batch=8, grad_accum=8, epochs=5。

| ラン | データ | steps/epoch | パラメータ数（state_dict） | 壁時計 | 備考 |
|---|---|---:|---:|---:|---|
| #30 観測連結 | narrow 成功 65 体 | 85280 | **1,232,722** | ≈**16.0 h**（2026-12-01 13:27 → 12-02 05:27） | obs concat で #21 より +1016 |
| #29 専用エンコーダ | 同上 | （同系） | **1,301,082** | ≈**16.7 h**（11-30 08:00 → 12-01 00:40） | body encoder で #21 より +6.9e4 |
| #21 形態なし | 同上 | （同系） | **1,231,706** | （#30 と同規模想定） | `go1_data1M` と同数 |
| `go1_data1M_5epochs` | 10×1e6 transitions | **9750** | **1,231,706** | ≈**1.83 h**（ckpt mtime: 0000→0004 間隔≈22 min×5） | #31 の比較先。データ量が狭いため #30 より速い |

パラメータは各 `0004_epoch` の `torch.load` → tensor `numel` 合計（2026-12-02 計測）。
`go1_data1M` 壁時計は `same_body_scale_zeroshot/models/go1_data1M_5epochs/.../000*_epoch/model.pth` の mtime 差から推定。

## #31 向け合算の書き方（案）
- **PPO 300×10 本:** 壁時計 ≈0.87×10 ≈ **8.7 h**（直列想定。並列なら短縮）＋環境ステップ ≈2.95e7×10
- **ノイズ蒸留データ:** 10×1e6 transitions（専門家学習とは別コスト）
- **Vintix 5 epoch:** `go1_data1M` 規模なら ≈**1.8 h**、narrow 65 体規模なら ≈**16 h**
- 比較表では「専門家学習」「データ収集」「蒸留学習」を列で分ける

## まだ足りないこと
- PPO の「更新回数」定義（iter か epoch 内 optimizer step か）を本文で固定（いまは近似）
- 論文表用に「公平条件」の注記（Vintix は専門家＋収集を前提）を短文化
