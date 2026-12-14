## PPO 専門家の妥当性（#34 指令レンジ・高さ・姿勢 ＋ #35 終了条件）
正本: [#34](https://app.notion.com/p/432d65e6123f81428d29c48f40bb2674) ／ [#35](https://app.notion.com/p/35-PPO-434d65e6123f81498012e3e1c7959d42)
### 目的
- ±1 指令で PPO 専門家が機体ごとに歩けるか。歩けないとき、高さ・姿勢・転倒終了（ロール／ピッチ）のどれが効くか。
- 今後の履歴収集で終了閾値 25° を採用してよいか判断する。
### 実験内容
- #34: 8 機を ±1・1000 iter・4096 env・seed=1 で学習。失敗機は高さ格子・Go1 姿勢／寄与分離。成功目安: ep_len≥900 かつ mean reward≥8。
- #35: 失敗 3 機は θ=25° で成功。成功機のうち Go2 / A1 / Aliengo の term25 も完了（副作用なし）。ANYmal-B（≈448 iter）/ ANYmal-C は一時停止中。
### 結果・考察
#### ±1 指令レンジ（#34・1000 iter）
![±1 指令レンジ学習の報酬とエピソード長（8機）](https://raw.githubusercontent.com/ishiishiishii/vintix/557b7da034a629e479c4cb3969c43b6335c63e28/vintix_go2/ppo_cmd_range/figures/cmdpm1_train_curves_all8.png)
- **読み方:** 上=平均報酬、下=平均エピソード長。横軸は PPO iteration。
- **要点:** Aliengo が最速・最高報酬。Go1 は長さ≈4。MC・B1 は伸びない／半端。
![収束時の報酬とエピソード長（棒）](https://raw.githubusercontent.com/ishiishiishii/vintix/557b7da034a629e479c4cb3969c43b6335c63e28/vintix_go2/ppo_cmd_range/figures/cmdpm1_final_reward_eplen_bars.png)
<table header-row="true">
<tr>
<td>機体</td>
<td>収束 iter</td>
<td>mean reward</td>
<td>エピソード長</td>
<td>判定</td>
<td>本線固定0.5（参考）</td>
</tr>
<tr>
<td>Aliengo</td>
<td>999</td>
<td>**18.49**</td>
<td>**991**</td>
<td>成功</td>
<td>—</td>
</tr>
<tr>
<td>Go2</td>
<td>999</td>
<td>**14.76**</td>
<td>**997**</td>
<td>成功</td>
<td>reward≈**21.58** / len=1001</td>
</tr>
<tr>
<td>A1</td>
<td>999</td>
<td>**14.04**</td>
<td>**987**</td>
<td>成功</td>
<td>reward≈**20.75** / len=1001</td>
</tr>
<tr>
<td>ANYmal-B</td>
<td>999</td>
<td>**12.31**</td>
<td>**948**</td>
<td>成功</td>
<td>—</td>
</tr>
<tr>
<td>ANYmal-C</td>
<td>999</td>
<td>**11.60**</td>
<td>**932**</td>
<td>成功</td>
<td>reward≈**20.09** / len≈999</td>
</tr>
<tr>
<td>B1</td>
<td>999</td>
<td>1.38</td>
<td>346</td>
<td>失敗寄り</td>
<td>—</td>
</tr>
<tr>
<td>Mini Cheetah</td>
<td>899</td>
<td>0.20</td>
<td>42</td>
<td>失敗</td>
<td>reward≈**20.90** / len=1001</td>
</tr>
<tr>
<td>Go1</td>
<td>899</td>
<td>-0.02</td>
<td>**4**</td>
<td>失敗</td>
<td>reward≈**22.34** / len=1001</td>
</tr>
</table>
**前進 1.0 m/s の動画（収束 ckpt・500 step）**
成功:
<video src="https://cdn.jsdelivr.net/gh/ishiishiishii/vintix@f36a43b92ffd708c3d4711144d24d0cd5ed0f9c4/vintix_go2/ppo_cmd_range/figures/videos/notion_demo/aliengo_forward_1p0.mp4">Aliengo / 成功</video>
<video src="https://cdn.jsdelivr.net/gh/ishiishiishii/vintix@f36a43b92ffd708c3d4711144d24d0cd5ed0f9c4/vintix_go2/ppo_cmd_range/figures/videos/notion_demo/go2_forward_1p0.mp4">Go2 / 成功</video>
<video src="https://cdn.jsdelivr.net/gh/ishiishiishii/vintix@f36a43b92ffd708c3d4711144d24d0cd5ed0f9c4/vintix_go2/ppo_cmd_range/figures/videos/notion_demo/a1_forward_1p0.mp4">A1 / 成功</video>
<video src="https://cdn.jsdelivr.net/gh/ishiishiishii/vintix@f36a43b92ffd708c3d4711144d24d0cd5ed0f9c4/vintix_go2/ppo_cmd_range/figures/videos/notion_demo/anymalb_forward_1p0.mp4">ANYmal-B / 成功</video>
<video src="https://cdn.jsdelivr.net/gh/ishiishiishii/vintix@f36a43b92ffd708c3d4711144d24d0cd5ed0f9c4/vintix_go2/ppo_cmd_range/figures/videos/notion_demo/anymalc_forward_1p0.mp4">ANYmal-C / 成功</video>
失敗・失敗寄り:
<video src="https://cdn.jsdelivr.net/gh/ishiishiishii/vintix@f36a43b92ffd708c3d4711144d24d0cd5ed0f9c4/vintix_go2/ppo_cmd_range/figures/videos/notion_demo/go1_forward_1p0.mp4">Go1 / 失敗</video>
<video src="https://cdn.jsdelivr.net/gh/ishiishiishii/vintix@f36a43b92ffd708c3d4711144d24d0cd5ed0f9c4/vintix_go2/ppo_cmd_range/figures/videos/notion_demo/minicheetah_forward_1p0.mp4">Mini Cheetah / 失敗</video>
<video src="https://cdn.jsdelivr.net/gh/ishiishiishii/vintix@f36a43b92ffd708c3d4711144d24d0cd5ed0f9c4/vintix_go2/ppo_cmd_range/figures/videos/notion_demo/b1_forward_1p0.mp4">B1 / 失敗寄り</video>
#### 高さ探索（#34）
![Go1 高さ探索](https://raw.githubusercontent.com/ishiishiishii/vintix/a84cd2c4c93f38def7f8109a85472a8e7f3d60a2/vintix_go2/ppo_cmd_range/figures/go1_cmdpm1_height_reward_eplen_bars.png)
- Go1: 高さ 0.90/1.00/1.10× いずれも ep_len≈4 で失敗（目標高さ±10%では救えない）。
![Mini Cheetah 高さ探索](https://raw.githubusercontent.com/ishiishiishii/vintix/51418af346ed0e37bf6c059973f03cd7ff764293/vintix_go2/ppo_cmd_range/figures/minicheetah_cmdpm1_height_reward_eplen_bars.png)
- Mini Cheetah: **h0.90×（0.27 m）だけ成功**（reward≈10.69 / ep_len≈924）。
![B1 高さ探索](https://raw.githubusercontent.com/ishiishiishii/vintix/b5aa820a5a301d8fb6c7e1dfbf2f435d3fdd60bc/vintix_go2/ppo_cmd_range/figures/b1_cmdpm1_height_reward_eplen_bars.png)
- B1: **h1.00× 再実行だけ成功**（reward≈8.61 / ep_len≈907）。
![Go2 高さ探索](https://raw.githubusercontent.com/ishiishiishii/vintix/76b80af4a073145df532327210501f50256b9650/vintix_go2/ppo_cmd_range/figures/go2_cmdpm1_height_reward_eplen_bars.png)
- Go2: **h1.10× だけ即死**。h0.90/h1.00× は元 ±1 と同程度に成功。
#### 姿勢・寄与分離（Go1・#34）
![Go1 MorFiC 姿勢](https://raw.githubusercontent.com/ishiishiishii/vintix/10186c3bd9cf28929bb2f8a7a1fb7d9e5257fcf3/vintix_go2/ppo_cmd_range/figures/go1_cmdpm1_pose_reward_eplen_bars.png)
<video src="https://cdn.jsdelivr.net/gh/ishiishiishii/vintix@d7e79f69/vintix_go2/ppo_cmd_range/figures/videos/go1_pose_morfic_forward_1p0.mp4">Go1 MorFiC / 前進 1.0</video>
<video src="https://cdn.jsdelivr.net/gh/ishiishiishii/vintix@d7e79f69/vintix_go2/ppo_cmd_range/figures/videos/go1_pose_morfic_random_cmd_pm1.mp4">Go1 MorFiC / ランダム ±1</video>
![Go1 姿勢寄与分離](https://raw.githubusercontent.com/ishiishiishii/vintix/0ac1d6258c14934d21bad1b50fded2aa2d9d6ac8/vintix_go2/ppo_cmd_range/figures/go1_cmdpm1_pose_factor_ablation_reward_eplen_bars.png)
<video src="https://cdn.jsdelivr.net/gh/ishiishiishii/vintix@0ac1d625/vintix_go2/ppo_cmd_range/figures/videos/go1_pose_height_only_forward_1p0.mp4">Go1 height-only / 前進 1.0</video>
<video src="https://cdn.jsdelivr.net/gh/ishiishiishii/vintix@0ac1d625/vintix_go2/ppo_cmd_range/figures/videos/go1_pose_height_only_random_cmd_pm1.mp4">Go1 height-only / ランダム ±1</video>
<table header-row="true">
<tr>
<td>条件</td>
<td>mean reward</td>
<td>ep_len</td>
<td>tracking_lin</td>
<td>判定</td>
</tr>
<tr>
<td>本線固定 0.5</td>
<td>**22.34**</td>
<td>**1001**</td>
<td>0.991</td>
<td>成功</td>
</tr>
<tr>
<td>±1 基準姿勢</td>
<td>-0.025</td>
<td>4.0</td>
<td>0.001</td>
<td>失敗</td>
</tr>
<tr>
<td>±1 関節のみ</td>
<td>-0.028</td>
<td>4.0</td>
<td>0.001</td>
<td>失敗</td>
</tr>
<tr>
<td>±1 高さ+初期 z 0.34 のみ</td>
<td>**15.02**</td>
<td>**986.1**</td>
<td>**0.888**</td>
<td>**成功**</td>
</tr>
<tr>
<td>±1 MorFiC フル</td>
<td>**14.64**</td>
<td>**959.6**</td>
<td>**0.858**</td>
<td>**成功**</td>
</tr>
</table>
- **Go1 の ±1 救済の本命は高さ+初期 z=0.34 m。** 関節のみは即死。先の「高さ全滅」は目標高さだけ動かした条件。
#### 転倒終了 25°（#35）
![Go1 終了閾値スイープ](https://raw.githubusercontent.com/ishiishiishii/vintix/6a49ba3bd2726bb7a9d66bea43c2655518c8d219/vintix_go2/ppo_term_orient/figures/go1_cmdpm1_term_reward_eplen_bars.png)
![失敗機 既定 vs term25](https://raw.githubusercontent.com/ishiishiishii/vintix/6a49ba3bd2726bb7a9d66bea43c2655518c8d219/vintix_go2/ppo_term_orient/figures/failrobots_cmdpm1_term25_reward_eplen_bars.png)
<table header-row="true">
<tr>
<td>機体</td>
<td>±1 既定 term</td>
<td>term25°</td>
<td>他の救済（#34）</td>
</tr>
<tr>
<td>Go1</td>
<td>失敗（-0.02 / 4）</td>
<td>成功（15.16 / 983）</td>
<td>高さ+初期 z=0.34 でも成功</td>
</tr>
<tr>
<td>Mini Cheetah</td>
<td>失敗（0.14 / 39）</td>
<td>成功（13.35 / 995）</td>
<td>h0.90× でも成功</td>
</tr>
<tr>
<td>B1</td>
<td>失敗寄り（1.38 / 346）</td>
<td>成功（8.99 / 956）</td>
<td>h1.00× 再実行でも成功</td>
</tr>
<tr>
<td>Go2</td>
<td>成功（14.76 / 997）</td>
<td>成功（15.18 / 995）</td>
<td>—</td>
</tr>
<tr>
<td>A1</td>
<td>成功（14.04 / 987）</td>
<td>成功（14.48 / 986）</td>
<td>—</td>
</tr>
<tr>
<td>Aliengo</td>
<td>成功（18.49 / 991）</td>
<td>成功（19.15 / 1001）</td>
<td>—</td>
</tr>
<tr>
<td>ANYmal-B / C</td>
<td>成功</td>
<td>一時停止（再開予定）</td>
<td>—</td>
</tr>
</table>
- 既定 10°（B1 は 20°）は文献上も厳しめ。失敗 3 機は **終了を 25° にするだけで成功線を超える**。
- **判断:** 今後の ±1 系収集・再学習では **終了 25° を採用する（暫定確定）**。成功機でも報酬は維持〜微増。
- ディレクトリ: `vintix_go2/ppo_cmd_range/`（#34）、`vintix_go2/ppo_term_orient/`（#35）
## #31 補足: 10専門家の loss・エポック（#36）
正本: [#36](https://app.notion.com/p/36-10-Vintix-434d65e6123f819c8d95d4abd100acb9)
### 目的
- #31 が基準質量 1.0× で崩れるとき、追加 epoch で imitation loss と歩行が改善するか。改善した 15 epoch モデルの質量 OOD はどうか。
### 実験内容
- 同一 AD・seed=5 で 15 epoch 再学習。loss を W&B offline から抽出。
- 質量 1.0× を epoch 5/10/15（ckpt 0004/0009/0014）×10 シードで評価済み。
- **進行中:** `0014_epoch` の質量格子（順序: 1.0 → 重い側 → 1.0 から軽い側。#31 と同格子・early-stop）。
- **メモ（未着手）:** エポックをさらに増やして頭打ちを見極め、そこで評価する（Issue #36 コメント）。
### 結果・考察
![#36 質量1.0の完走と return（epoch 別）](https://raw.githubusercontent.com/ishiishiishii/vintix/e847622259d6adca217eff30c19fdaef510a4e83/vintix_go2/go1_multiexpert_loss_diag/figures/go1_multiexpert_mass1_completion_return_vs_epoch_mean_std.png)
![15 epoch の action loss](https://raw.githubusercontent.com/ishiishiishii/vintix/9fc203f8/vintix_go2/go1_multiexpert_loss_diag/figures/go1_multiexpert_15epochs_action_loss.png)
<table header-row="true">
<tr>
<td>epoch</td>
<td>完走</td>
<td>return</td>
</tr>
<tr>
<td>5</td>
<td>39.4±14.1%</td>
<td>8.87±2.89</td>
</tr>
<tr>
<td>10</td>
<td>77.5±4.6%</td>
<td>16.38±0.91</td>
</tr>
<tr>
<td>15</td>
<td>**89.5±1.8%**</td>
<td>**19.22±0.39**</td>
</tr>
<tr>
<td>#31 元 5ep</td>
<td>14.2%</td>
<td>4.08</td>
</tr>
<tr>
<td>#18 Go1-only</td>
<td>91.2%</td>
<td>20.5</td>
</tr>
</table>
- action loss は \\~1.6 で平坦。一方、基準体の歩行は epoch 増で #18 に近づく。**loss の頭打ち＝歩行の頭打ちではない。**
- 「5 epoch で基準体が崩れる」は未収束の寄与が大きい。質量格子（OOD）の崖は評価中。
- ディレクトリ: `vintix_go2/go1_multiexpert_loss_diag/`
