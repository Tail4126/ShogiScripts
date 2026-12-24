# ShogiScripts

将棋 AI (やねうら王・BulletOu) の評価関数づくりに使っているスクリプト集です。

| フォルダ | 内容 |
|---|---|
| [PsvTools](PsvTools/) | やねうら王の自己対局で教師データ (PSV) を作り、BulletOu で NNUE 評価関数を学習するためのツール集。生成・検査・加工・対局による強さの確認まで |
| [OrderTools](OrderTools/MOVE_ORDER_README.md) | やねうら王の探索のログから、指し手の並べ替えの式を学習したり、LMR (深さを削る探索) の式を調べたりするツール集。`PsvTools` の部品も使うので、一緒に置いてください |

使い方は各フォルダの README を参照してください。

## ライセンス

[MIT License](LICENSE)
