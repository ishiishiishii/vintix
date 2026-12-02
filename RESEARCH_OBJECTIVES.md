# 研究の目的と記録先の台帳

研究の大まかな目的ごとに、Notion の記録ページ 1 つと、それに属する実験ディレクトリ・Issue をまとめる。
実験（や自律実行の 1 回）が終わるたびに、該当する目的の Notion ページの「実行ログ」と、
実験ディレクトリの `README.md` の「実行ログ」に追記する（記録の書き方は
`.cursor/skills/research-experiment-workflow/SKILL.md` §4）。
新しい目的が生まれたらここに行を足し、Notion「研究進捗」の M1 配下にページを 1 つ作る。

直近の対外目標: **IROS（3月採択）**。Go2 実機は Issue [#19](https://github.com/ishiishiishii/vintix/issues/19)（**直近外・later**。案の蓄積可。実行は確認後）。詳細は `RESEARCH_GOAL.md`。

| 目的 | Notion ページ | 実験ディレクトリ（ブランチ） | Issue |
|------|---------------|------------------------------|-------|
| 体の違いとゼロショット適応の限界: どれくらい体が違うとアルゴリズム蒸留（Vintix）だけではうまく適応できないかを調べる | **主ページ:** [4台体スケールのゼロショット限界](https://app.notion.com/p/41ad65e6123f816093d0ebc4bb281f25)。**Go1のみ学習の限界:** [Go1のみで学習したモデルの限界](https://app.notion.com/p/421d65e6123f81c2ab9be103f343419e)（`421d65e6-123f-81c2-ab9b-e103f343419e`）。**多様な体で学習した場合との比較:** [多様な体のデータで学習したモデルの限界（Go1評価）](https://app.notion.com/p/41cd65e6123f81d3b85ddb5c838740d0)。**キュー（2026-11-25）:** **#16 closed（5機専門家採用）**。本線は **#11**（DR 履歴 seed2 続き）。A1 / Mini Cheetah / Go2 での同種体スケール評価は**いったん止める** | `vintix_go2/go1_body_scale_zeroshot/`、`robot_body_scale_zeroshot/`、`same_body_scale_zeroshot/`（#18 Go1のみ学習）、`dr_narrow_vintix_bodyscale/`（#21） | [#10](https://github.com/ishiishiishii/vintix/issues/10)（完了）、[#15](https://github.com/ishiishiishii/vintix/issues/15)（完了）、[#18](https://github.com/ishiishiishii/vintix/issues/18)（Go1 完了・他機種保留）、[#21](https://github.com/ishiishiishii/vintix/issues/21)（完了・closed） |
| DR ロボットの学習履歴データセット: Vintix の学習データとして、多様な体（DR）の PPO 学習履歴を学習シードを変えて集める（**narrow 100 体をシードごとに一通り → 次シード**。広い範囲は後） | [DR ロボットの学習履歴データセット](https://app.notion.com/p/416d65e6123f81f3a613f871abd3676c)（page_id `416d65e6-123f-81f3-a613-f871abd3676c`） | `vintix_go2/dr_robots_multiseed_history/`（`exp/robot-body-scale-zeroshot`）、元の DR 実験 `vintix_go2/dr_robots_ppo_history/` | [#11](https://github.com/ishiishiishii/vintix/issues/11) |
| DR narrow 成功履歴で学習した Vintix の体スケール限界: 成功体の履歴だけで新規学習し、Go1 3 軸で崖を測り、学習分布を数直線で対応付ける | [DR narrow履歴Vintixの体スケール限界](https://app.notion.com/p/DR-narrow-Vintix-41cd65e6123f81d3b85ddb5c838740d0)（`41cd65e6-123f-81d3-b85d-db5c838740d0`） | `vintix_go2/dr_narrow_vintix_bodyscale/`（`exp/dr-narrow-vintix-bodyscale`） | [#21](https://github.com/ishiishiishii/vintix/issues/21)（Go1 3軸・数直線 **完了・closed**） |
| 形態情報付き AD: DR 成功履歴＋形態ベクトルで Vintix を学習し、#21 と同条件の Go1 3 軸で形態なしと比較 | [形態情報付きAD（DR履歴→Go1評価）](https://app.notion.com/p/AD-DR-Go1-428d65e6123f816993faec2cc9b65518)（`428d65e6-123f-8169-93fa-ec2cc9b65518`） | `vintix_go2/dr_narrow_morph_conditioned/`（`exp/dr-narrow-morph-conditioned`） | [#29](https://github.com/ishiishiishii/vintix/issues/29)（設計済・#11 シード5完了後に学習） |
| 形態の入れ方比較: 観測へ形態連結（専用エンコーダ＋先頭の #29 と対比） | 同上ページに追記 | `vintix_go2/dr_narrow_morph_obs_concat/`（`exp/dr-narrow-morph-obs-concat`） | [#30](https://github.com/ishiishiishii/vintix/issues/30)（学習中・epoch≈3/5。評価 waiter 予約済） |
| 評価ロボット拡充: 他論文で使われる四足を文献頻度で選定し、URDF 検証付きで導入。専門家は公開設定参照で再学習 | [評価ロボット拡充（選定と導入）](https://app.notion.com/p/41cd65e6123f81d89e38e1d7ea285280)（`41cd65e6-123f-81d8-9e38-e1d7ea285280`） | `vintix_go2/robot_eval_expansion/`（手順: `RETRAIN_ALL_EXPERTS.md`） | [#16](https://github.com/ishiishiishii/vintix/issues/16)（**完了・closed**。5 機採用。#23 は Y-up 調査メモとして later） |
| 汎用歩行ポリシーの代表手法を比較実験用に導入（調査→OSSクローン／無ければ論文から実装） | [汎用歩行ベースライン導入](https://app.notion.com/p/41cd65e6123f81e7b047e70481eb0e6d)（`41cd65e6-123f-81e7-b047-e70481eb0e6d`） | `vintix_go2/general_locomotion_baselines/`（`exp/general-locomotion-baselines`） | [#22](https://github.com/ishiishiishii/vintix/issues/22)（**完了・closed**。GenLoco/URMA/MorFiC 公式 sim で歩行確認） |
| 現状理解解析: ロボット仕様・観測/行動・エキスパート・ADデータ/モデルを数値と図で把握する（学習コード非変更） | [現状理解解析（ロボット・エキスパート・AD）](https://app.notion.com/p/AD-427d65e6123f81fba42fe48264faf374)（page_id `427d65e6-123f-81fb-a42f-e48264faf374`） | `vintix_go2/understanding_analysis/`（`report.md` 済） | [#28](https://github.com/ishiishiishii/vintix/issues/28)（**完了・closed**。A1〜D3。B4 スキップ。Attention は ID≈OOD） |
