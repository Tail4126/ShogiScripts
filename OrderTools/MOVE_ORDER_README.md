# OrderTools: 指し手の並べ替えと LMR の解析

やねうら王の探索のログから、**静かな手 (quiet) を試す順番の式**を学習したり、**LMR (深さを削る探索) の式**を調べたりするスクリプト集です。
教師データを作るときの評価値の選び方を比べる `score_select_compare.py` も入っています。

変更の履歴は [MOVE_ORDER_CHANGELOG.md](MOVE_ORDER_CHANGELOG.md) にあります。

## 置き方

[PsvTools](../PsvTools/README.md) の部品 (`psvlib` フォルダと `psv_fit_scale.py`) を使うので、`PsvTools` も必要です。次のどちらの置き方でも動きます。

- **リポジトリと同じ置き方**: `ShogiScripts` の下に `PsvTools` と `OrderTools` を並べて置く。
- **1 つのフォルダにまとめる**: `PsvTools` の中身と `OrderTools` の中身を、同じフォルダ (venv のフォルダなど) に展開する。名前の重なるファイルはありません。

どちらの場合も、`OrderTools` を新しくするときは `PsvTools` も一緒に新しくしてください。

必要なライブラリは `pip install numpy scipy lightgbm` で入ります (`lightgbm` は `analyze_lgbm.py` と `analyze_lmr.py` だけ。
`analyze_lmr.py` の図には matplotlib も)。

## ログ付きのやねうら王

ログを書き出すには、追加パッチ `YaneuraOu-masterX-extra` を当てたやねうら王を、ログ付きでビルドする必要があります。

| 調べるもの | ビルドに付けるもの | ログのファイル |
|---|---|---|
| 指し手の並べ替え | `EXTRA_CPPFLAGS=-DMOVE_ORDER_LOG` | `moveorder_*.bin` |
| LMR | `EXTRA_CPPFLAGS=-DLMR_LOG` | `lmr_*.bin` |

`EXTRA_CPPFLAGS="-DMOVE_ORDER_LOG -DLMR_LOG"` なら、両方のログが一度に取れます。

## スクリプト

| スクリプト | 何をするか |
|---|---|
| `gen_logs.py` | 棋譜や局面を次々と探索させて、ログを貯める |
| `analyze_lgbm.py` | 並べ替えの式に何を足すと良くなりそうかを、LightGBM で調べる |
| `fit_move_order.py` | 並べ替えの式の係数を学習し、貼り付ける C++ コードを出す |
| `train_move_mlp.py` | 深いノードで使う小型のニューラルネット (MLP) を学習し、C++ のヘッダを出す |
| `fit_move_order_hybrid.py` | 浅いノードは式、深いノードは MLP のコードを、まとめて作る |
| `analyze_lmr.py` | LMR の判断のうち、削ってはいけない手を言い当てる特徴を調べる |
| `score_select_compare.py` | `yo_selfplay_psv.py` の棋譜 (JSONL) から、評価値の選び方 (`--score-select`) ごとの「勝敗の当てやすさ」と S を比べる (ログは使わない) |

共通の部品は `orderlib` フォルダにあります。スクリプトを移すときは、一緒に置いてください。

| `orderlib` の中 | 中身 |
|---|---|
| `logs.py` | ログの読み込み、対局ごとの分割、元の式の再現 |
| `model.py` | 学習、評価の指標、対局ごとの誤差 |
| `cpp.py` | 貼り付ける C++ コードの出力 |
| `blas.py` | 行列計算のスレッド数の設定 |

## 指し手の並べ替えの流れ

**1. ログを取る。** `yo_selfplay_psv.py` の棋譜 (`.jsonl`) をそのまま渡せます。

```bat
gen_logs --engine YaneuraOu_log.exe --positions teacher.jsonl --max-lines 200 --start-ply 16 --step 4 ^
  --go "nodes 300000" --option EvalDir=eval --option FV_SCALE=24 --option Threads=1 --option BookFile=no_book ^
  --log-dir order_logs
```

**2. 式に足すとよいものを調べる (省いてもよい)。** テストデータでも良くなったときだけ、次の手順で使うオプションが表示されます。

```bat
analyze_lgbm order_logs
```

**3. 係数を学習する。**

```bat
fit_move_order order_logs --json order.json
```

「学習した式 (整数) - 元の式」の行で、差が `±` の値より大きければ、良くなったと言えます。

**4. 表示されたコードを貼って、ビルドする。** 貼る場所は `movepick_quiets.h` の `score_quiets()` です。
`movepick.cpp` にも本家の式が残っていますが、通常のビルドでは使われないので、そちらを書き換えても何も変わりません。

**5. 正しく貼れたか確かめる。** 貼ったエンジンを `-DMOVE_ORDER_LOG` 付きでもビルドして、少しだけログを取ります。
「完全に一致しています」と出れば大丈夫です。

```bat
fit_move_order order_logs_after --check order.json
```

**6. 強くなったか確かめる。** 並び順が良くなっても、強くなるとは限りません。ログなしのビルドどうしを `selfplay_match.py` で対局させてください。

## LMR の流れ

```bat
gen_logs --engine YaneuraOu_log.exe --positions teacher.jsonl --max-lines 200 --start-ply 16 --step 2 ^
  --go "depth 12" --option EvalDir=eval --option FV_SCALE=24 --option Threads=1 --option BookFile=no_book ^
  --log-dir lmr_logs --lmr-rate 0.02 --lmr-oracle 1
analyze_lmr lmr_logs --out-dir lmr_result
```

2026-12-24 より前の追加パッチのエンジンで `--lmr-oracle 1` で取ったログには、余分な記録が混ざっています。見つけると飛ばすので、
新しい版で取り直してください。`--lmr-oracle 0` のログはそのまま使えます。

## 対局の数と誤差

- **違う対局を 100 局以上使ってください。** 同じ対局の局面はよく似ているので、1 局から何万ノード取っても、確かさはあまり増えません。
  `gen_logs.py` では、入力の 1 行が 1 局です。`--step` を大きくして、行の数を増やすのが効果的です。
- どのスクリプトも、学習用と検証用を対局ごとに分け、`±` の値 (2×標準誤差) も対局ごとに計算します。検証用の対局が少ないときは、`±` を広げます。
- 同じ対局のログかどうかは、ファイルの名前と更新日時で見分けます。**ログのファイルの名前は変えないでください。**
  コピーするときは、更新日時が変わらない方法 (エクスプローラーなど) を使ってください。

## テスト

スクリプトを書き換えたときは、`OrderTools` のフォルダで `python -m unittest discover -s tests` を実行して、最後に `OK` と出れば大丈夫です。
`PsvTools` と 1 つのフォルダにまとめたときは、そのフォルダで実行すると、両方のテストが一緒に動きます。
