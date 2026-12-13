# ロール／ピッチ終了条件の厳しさ — 実験レポート

> やったこと: 文献比較のうえ、±1 失敗機（Go1 / Mini Cheetah / B1）で終了閾値を 25° に緩和。**3 機すべて成功。**  
> これから: タスク3（#31 のロス・エポック調査）。本線デフォルトを 25° にするかは任意。  
> Issue: [#35](https://github.com/ishiishiishii/vintix/issues/35)　｜　Notion: https://app.notion.com/p/35-PPO-434d65e6123f81498012e3e1c7959d42  
> ブランチ: `exp/ppo-term-orient`

---

### 概要

転倒終了 `|roll|,|pitch| > 10°`（B1 のみ 20°）は文献上厳しめ。Go1・MC・B1 の ±1 指令では **θ=25° に緩めるだけで成功線（reward≥8 かつ ep_len≥900）を超える**。

### 目的

終了条件が厳しすぎないか文献と実証で確かめる。失敗機を歩けるようにする。

### 方法

- 文献 9 件。サイド実験: 指令 ±1・他条件固定で θ を変更。
- 成功判定: #34 と同じ。

### 結果

| 機体 | 既定 term | reward / ep_len | term25 reward / ep_len | 判定 |
|------|-----------|-----------------|------------------------|------|
| Go1 | 10° | -0.025 / 4.0 | **15.16 / 982.7** | 失敗→成功 |
| Mini Cheetah | 10° | 0.14 / 39.4 | **13.35 / 995.3** | 失敗→成功 |
| B1 | 20° | 1.38 / 346.3 | **8.99 / 956.0** | 失敗寄り→成功 |

![Go1 閾値スイープ](figures/go1_cmdpm1_term_reward_eplen_bars.png)

![失敗機 既定 vs term25](figures/failrobots_cmdpm1_term25_reward_eplen_bars.png)

Go1 の θ=45° も成功（15.73 / 1001.0）。25° で十分。

### 考察

- 文献どおり 10° は厳しすぎる。採用候補 **25°**。
- #34 の高さ／初期 z 救済とは独立経路。term 緩和だけで ±1 失敗が潰せる。
- B1 はもともと 20° でも 25° で成功（報酬は成功線ぎりぎり）。

### 次の予定

1. タスク3: #31（10専門家 Vintix）ロス・エポック調査。
2. 任意: 本線デフォルトを全機 25° にするか。

<details>
<summary>詳細</summary>

文献表・生データパスは README / Notion 詳細トグル参照。  
`results/go1_term_sweep_summary.json` / `results/failrobots_term25_summary.json`

</details>

---
Notion page_id: `434d65e6-123f-8149-8012-e3e1c7959d42`
