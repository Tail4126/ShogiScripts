# Psv Tools

[ShogiScripts](https://github.com/Tail4126/ShogiScripts) の `PsvTools` フォルダにあるツール集です。

**やねうら王の自己対局で教師データ (PSV) を作り、BulletOu で NNUE 評価関数を学習する**ための Python スクリプト集です。

教師データの「生成 → 検査 → 加工 → 学習 → 強さの確認」というサイクルを、
Windows のコマンドプロンプトだけで回せるようにしています。

```
やねうら王で自己対局 ─▶ 教師データ (PSV) ─▶ 検査・加工 ─▶ BulletOu で学習 ─▶ 新しい評価関数 (nn.bin)
       ▲                                                                              │
       └──────────────────── 新旧の評価関数を対局させて強くなったか確かめる ◀───────┘
```

---

## 目次

- [できること](#できること)
- [スクリプト一覧](#スクリプト一覧)
- [用語の説明](#用語の説明)
- [必要なもの](#必要なもの)
- [セットアップ](#セットアップ)
- [使い方 (1 サイクルの流れ)](#使い方-1-サイクルの流れ)
- [よくある質問・困ったとき](#よくある質問困ったとき)
- [PSV の形式](#psv-の形式)
- [関連プロジェクト](#関連プロジェクト)
- [ライセンス](#ライセンス)

---

## できること

- やねうら王どうしを大量に自己対局させ、**評価値と勝敗の付いた局面 (教師データ)** を作る
- 対局が終わったあと、終局側から局面を**解析し直して評価値の質を上げる**
- 教師エンジンの評価値を、別のエンジンの**評価値の尺度に換算**して書き出す
- 玉が珍しい位置にある局面から**枝分かれの局面**を作り、少ない局面を補う
- 作った教師データが**壊れていないか検査**し、壊れた対局を取り除く
- **最大手数で終わった引き分け**の対局を取り除く
- **学習用と検証用に分ける** (同じ対局の局面が両方に入らないように)
- 検証用のデータから、**学習用のデータに出てくる局面を取り除く** (学習で見たことのない局面だけで測るため)
- **シャッフル**・**重複局面のまとめ** (重複の多い局面には実際の勝率を混ぜる。混ぜる割合 K の推定も)
- 評価値を勝率に直すときの**係数 (スケール) を推定**する。FV_SCALE の分からない評価関数の **FV_SCALE を推定**する
- やねうら王の探索木から集めた局面 (`ENABLE_SEARCH_TREE_SAMPLING`) を**探索し直して、評価値と最善手を入れ直す**
- BulletOu の進行度学習で使う**対局単位の棋譜 (.pack)** を作る
- 2 つのエンジンを対局させて**勝率・Elo・SPRT** を出す (新しい評価関数が強くなったかの確認)
- 生成した棋譜を **ShogiGUI で読める KIF** に変換する

---

## スクリプト一覧

| スクリプト | 何をするか | cshogi |
|---|---|---|
| `yo_selfplay_psv.py` | やねうら王の自己対局 + 逆順解析で教師データ (PSV) を作る。棋譜 (JSONL)・.pack も同時に出せる。`--input-psv` で、自己対局の代わりに手持ちの棋譜 (未シャッフルの PSV) を解析する | あると約 50 倍速い (`--input-psv` では必要) |
| `psv_check.py` | PSV (と棋譜 JSONL) が正常か調べ、何局分あるか数える。`--fix` で壊れた対局を取り除いたファイルを作る。`--count` で、王手の局面などを除いた局面数を数える | 局面の検査に必要 |
| `psv_drop_maxmoves.py` | 最大手数で引き分けになった対局を取り除く (千日手は残す) | 不要 |
| `psv_split.py` | 対局の切れ目で学習用と検証用に分ける (または K 個に分ける) | 不要 |
| `psv_exclude.py` | 検証用の PSV から、学習用の PSV に出てくる局面 (盤面・持ち駒・手番が同じ局面) を取り除く。学習用が何 GB あってもメモリはわずか | 不要 |
| `psv_shuffle.py` | PSV を 1 本にまとめてシャッフルする。`--dedup` で同じ局面をまとめる。王手の局面や評価値の大きい局面も除ける。メモリより大きなファイルも扱える | `--skip-in-check` に必要 |
| `psv_fit_scale.py` | 評価値と勝敗から、勝率の係数 S を推定する (BulletOu の `wrm_target_scaling` などに使う)。FV_SCALE の分からない評価関数の FV_SCALE の推定、信頼区間、グラフも | 不要 (グラフは matplotlib) |
| `psv_dup_stats.py` | 同じ局面がいくつあるか数え、多い順の一覧 (TSV) や開始局面ファイルを作る | 必要 |
| `psv_rescore.py` | やねうら王の探索木サンプリング (`ENABLE_SEARCH_TREE_SAMPLING`) の PSV を解析し、重複を除いて探索し直し、評価値と最善手を入れて書き出す。探索し直す探索の木の局面も集められる。止めても続きから再開できる | 必要 |
| `kifu_convert.py` | 棋譜・教師データの形式を相互に変換する (kif / kifu / ki2 / ki2u / csa / sfen / psv / hcpe / hcpe3 / pack / kifujsonl)。手持ちの棋譜を PSV に (評価値はあとで `psv_rescore.py --keep-result` で入れる)、生成時の棋譜 (JSONL) を ShogiGUI で見る KIF に、シャッフル前の PSV を BulletOu の progress-train 用の `.pack` に、など。書けない情報・補った情報を最後に表示する | 必要 |
| `selfplay_match.py` | USI エンジンどうしを対局させ、勝率・Elo・SPRT を出す。棋譜は floodgate と同じ形の CSA で保存 | 必要 |

やねうら王の指し手の並べ替えと LMR を調べるスクリプトや、評価値の選び方 (`--score-select`) を比べる `score_select_compare.py` は、
隣の [OrderTools](../OrderTools/MOVE_ORDER_README.md) フォルダにあります。

スクリプトが共通で使う部品は `psvlib` フォルダにあります (これだけを実行しても何もしません)。
**スクリプトを別の場所に移すときは、`psvlib` フォルダも一緒に、同じ場所に置いてください。**

| `psvlib` の中 | 中身 | 使うスクリプト |
|---|---|---|
| `psv_common.py` | PSV の読み書き、対局の切れ目、重複の確認、進み具合の保存など | ほぼすべてのスクリプト |
| `usi_engine.py` | USI エンジンとのやり取り、評価値の読み取りと換算 | `yo_selfplay_psv.py`・`psv_rescore.py`・`selfplay_match.py`、`OrderTools` のスクリプト |
| `kifu_formats.py` | 棋譜・教師データの形式ごとの読み書き | `kifu_convert.py`・`selfplay_match.py` |
| `shogi_board.py` | 将棋の盤面 (cshogi を使うものと、使わないもの) | `yo_selfplay_psv.py` |

変更の履歴は [CHANGELOG.md](CHANGELOG.md) にあります。

どのスクリプトも `--help` を付けて実行すると、すべてのオプションと説明が表示されます。

```bat
python yo_selfplay_psv.py --help
```

---

## 用語の説明

初めての方向けに、このページで使う言葉をまとめます。

| 用語 | 意味 |
|---|---|
| **評価関数** | 局面がどちらにどれだけ有利かを数値 (評価値) にするもの。やねうら王では `eval` フォルダの `nn.bin` |
| **NNUE** | 将棋・チェスのエンジンで使われる、CPU で速く動くニューラルネットワークの評価関数 |
| **教師データ** | 学習に使う「局面 + その局面の評価値 + 勝敗」の集まり |
| **PSV** | 教師データのファイル形式 (PackedSfenValue)。1 局面 40 バイト。拡張子 `.psv` |
| **JSONL** | 1 行に 1 局ぶんの棋譜を書いたテキスト。`yo_selfplay_psv.py --kifu-out` で出る |
| **.pack** | 対局単位の棋譜ファイル。BulletOu の進行度 (progress) の学習に使う |
| **USI** | 将棋エンジンと GUI がやり取りする決まり (プロトコル) |
| **ノード数 (nodes)** | エンジンが 1 手を考えるときに調べる局面の数。多いほど強いが時間がかかる |
| **S (勝率の係数)** | 評価値を勝率に直す式 `勝率 = 1 / (1 + exp(-評価値 / S))` の S。エンジンごとの「評価値の大きさ」を表す |
| **静止探索 (qsearch)** | 駒の取り合いだけを読む探索。やねうら王の `qsearch_psv` で、局面を取り合いが終わった静かな局面に置き換えられる |
| **SPRT** | 「強くなったか/なっていないか」が統計的にはっきりした時点で対局を打ち切る方法 |
| **venv** | Python の仮想環境。このスクリプト用のライブラリを、PC 全体とは分けて入れておける |

---

## 必要なもの

| もの | 説明 |
|---|---|
| Windows 10 / 11 | 説明はコマンドプロンプト前提です (スクリプト自体は Linux でも動きます) |
| [Python](https://www.python.org/) 3.10 以降 | 作者は 3.15 で使っています |
| [numpy](https://numpy.org/) | ほぼすべてのスクリプトで使います |
| [cshogi](https://github.com/TadaoYamaoka/cshogi) | 将棋の盤面処理ライブラリ。上の表で「必要」のスクリプトで使います |
| [やねうら王](https://github.com/yaneurao/YaneuraOu) | 教師データを作るエンジン (駒得版などでも可)。評価値の尺度を合わせる基準のエンジンや、学習した評価関数を試す NNUE 版も使います。`qsearch_psv` コマンドは新しい版のやねうら王に入っています |
| [BulletOu](https://github.com/yaneurao/BulletOu) | 教師データから評価関数を学習するツール (NVIDIA GPU で動きます) |

> **AVX2 のない古い CPU (Sandy Bridge / Ivy Bridge など) をお使いの方へ**
> PyPI の cshogi (`pip install cshogi` で入るもの) は AVX2 が前提なので、そのままでは動きません。
> [cshogi をソースからビルドする](#4b-cshogi-を自分の-cpu-向けにビルドする-avx2-のない-cpu) 方法で入れてください。

---

## セットアップ

ここでは例として、次のフォルダを使います。自分の環境に合わせて読み替えてください。

| フォルダ | 用途 |
|---|---|
| `C:\ShogiScripts` | リポジトリ ShogiScripts 全体 |
| `C:\ShogiScripts\PsvTools` | Psv Tools のスクリプト (このフォルダ) |
| `C:\venvs\shogi_env` | Python の仮想環境 (venv) |
| `D:\shogi\work` | 作業フォルダ (やねうら王の exe・評価関数・作った PSV やログを置く) |

> PSV はすぐに数 GB〜数十 GB になります。作業フォルダは空きの多いドライブに作ってください。

### 1. Python を入れる

[python.org](https://www.python.org/downloads/windows/) からインストーラーをダウンロードして実行します。
最初の画面で **「Add python.exe to PATH」にチェック**を入れてからインストールしてください。

コマンドプロンプトを開き、次のように表示されれば OK です。

```bat
C:\>python --version
Python 3.15.2
```

### 2. スクリプトをダウンロードする

Git を使う場合:

```bat
git clone https://github.com/Tail4126/ShogiScripts.git C:\ShogiScripts
```

リポジトリ全体が `C:\ShogiScripts` にダウンロードされ、Psv Tools は `C:\ShogiScripts\PsvTools` に入ります。
あとで新しい版に更新するときは、`cd /d C:\ShogiScripts` してから `git pull` です。

Git を使わない場合は、[ShogiScripts のページ](https://github.com/Tail4126/ShogiScripts) の緑色の
**Code → Download ZIP** でダウンロードします。展開してできた `ShogiScripts-main` フォルダの名前を
`ShogiScripts` に変えて `C:\` に置くと、`C:\ShogiScripts\PsvTools` に Psv Tools が入ります。

### 3. 仮想環境 (venv) を作って numpy を入れる

```bat
python -m venv C:\venvs\shogi_env
C:\venvs\shogi_env\Scripts\activate
python -m pip install -U pip setuptools wheel
pip install -r C:\ShogiScripts\PsvTools\requirements.txt
```

`activate` すると、プロンプトの先頭に `(shogi_env)` と表示されます。
**スクリプトを使うときは、毎回まず `activate` してください。** 終わるときは `deactivate` です。

### 4a. cshogi を入れる (AVX2 のある CPU)

Haswell (Core i 第 4 世代) 以降の Intel CPU や、Ryzen なら普通に入れられます。

```bat
pip install cshogi
```

### 4b. cshogi を自分の CPU 向けにビルドする (AVX2 のない CPU)

Sandy Bridge (Core i 第 2 世代) などでは、cshogi をソースからビルドします。
`-march=native` (今使っている CPU に合わせた命令) でビルドされるので、AVX2 のない CPU でも動きます。

1. [MSYS2](https://www.msys2.org/) をインストールします (既定の `C:\msys64` に入れる前提で説明します)。
2. スタートメニューの **MSYS2 MINGW64** を開いてパッケージを更新し、
   次に **MSYS2 UCRT64** を開いて gcc を入れます。

   ```sh
   # MSYS2 MINGW64 で (途中でウィンドウが閉じたら、もう一度開いて同じコマンドを実行)
   pacman --needed --noconfirm -Syuu

   # MSYS2 UCRT64 で
   pacman -S mingw-w64-ucrt-x86_64-gcc
   ```

3. [cshogi のソース](https://github.com/TadaoYamaoka/cshogi) をダウンロードして展開し、
   cshogi パッチ (`cshogi-masterX` フォルダの中身) を上書きします。
   (パッチは、使っている CPU に合わせてビルドし、AVX2 があるときだけ AVX2 を使うようにしたものです。
   詳しくは、パッチの `NATIVE_README.md` にあります)
4. コマンドプロンプトで venv を `activate` してから、展開したフォルダでビルドしてインストールします。

   ```bat
   C:\venvs\shogi_env\Scripts\activate
   cd /d C:\path\to\cshogi-master
   set PATH=C:\msys64\ucrt64\bin;%PATH%
   echo [build_ext]> setup.cfg
   echo compiler=mingw32>> setup.cfg
   pip wheel . -w dist --no-deps
   dir dist
   pip install --force-reinstall --no-deps dist\cshogi-XXXX.whl
   python check_build.py
   ```

   `cshogi-XXXX.whl` は、`dir dist` で表示されたファイル名に置き換えてください
   (例: `cshogi-1.3.7+native-cp315-cp315-win_amd64.whl`)。
   `check_build.py` で「問題ありません」と出れば、正しくビルドできています。

> `pip install -U cshogi` はしないでください。本家の新しい版があると、AVX2 が必要な版に置き換わります。

### 5. 動くか確かめる

```bat
python -c "import numpy, cshogi; print('OK')"
python C:\ShogiScripts\PsvTools\psv_check.py --help
```

`OK` とヘルプが表示されれば準備完了です。

---

## 使い方 (1 サイクルの流れ)

ここでは、作者が実際に回している手順をそのまま紹介します。
局数・探索の深さ・乱数の seed などの数値は例です。自分の PC や目的に合わせて変えてください。

### 準備

コマンドプロンプトで venv を有効にし、作業フォルダに移動してから実行します。

```bat
C:\venvs\shogi_env\Scripts\activate
cd /d D:\shogi\work
```

作業フォルダには、次のものを置いておきます。

| もの | 説明 |
|---|---|
| **教師エンジン** (例: `teacher_engine.exe`) | 自己対局で棋譜を作り、局面に評価値を付けるやねうら王 |
| **基準エンジン** (例: `ref_engine.exe` と評価関数のフォルダ) | 評価値の大きさ (尺度) を合わせる相手のやねうら王。教師データは作りません |

#### 教師エンジンと基準エンジンの違い

この 2 つは役割がまったく違うので、最初に整理しておきます。

**教師エンジン = 棋譜を作るエンジン**

自己対局をして棋譜を作り、各局面に評価値を付ける役です。
できる評価関数の「先生」なので、こう呼んでいます。
1 局をすばやく指せることが大事なので、軽いエンジンでもかまいません。

> 作者の場合: 第 1 弾の教師エンジンには、やねうら王の **駒得版 (Material Lv9)** を使いました。

**基準エンジン = 評価値の「ものさし」になるエンジン**

教師データは作りません。「評価値がいくつなら勝率何 % か」という**ものさし**を決めるためだけに使います。
学習する評価関数の S (勝率の係数) と FV_SCALE を、このエンジンと同じ尺度にそろえます。

なぜそろえるのかというと、エンジンによって評価値の大きさがばらばらだからです。
たとえば駒得版は、同じくらいの形勢でも NNUE のエンジンより何倍も大きな評価値を出します。
駒得版の評価値をそのまま教えると、できた評価関数も評価値が大きすぎるものになってしまいます。
そこで、教師エンジンの評価値を基準エンジンの尺度に換算してから教師データに書き出します (ステップ 0 と 1)。
こうしておくと、できた評価関数の評価値が普段見慣れた大きさになり、
FV_SCALE も基準エンジンと同じ値で使えるので、他の評価関数とも比べやすくなります。

> 作者の場合: 基準エンジンには、やねうら王 (SFNN 版) と評価関数 **TuyouraOu11Plus-20261031** (FV_SCALE=24) を使いました。
> S と FV_SCALE の絶対的な基準を、この評価関数に合わせています。

| | 教師エンジン | 基準エンジン |
|---|---|---|
| 役割 | 棋譜を作り、評価値を付ける | 評価値のものさし (S と FV_SCALE の基準) |
| 使う場面 | ステップ 0 (S の測定) とステップ 1 (本番の生成) | ステップ 0 (S の測定) だけ |
| 向いているもの | 速く指せるエンジン | 評価値の大きさを合わせたい、信頼できる評価関数 |
| 作者の例 | やねうら王 駒得版 (Material Lv9) | やねうら王 + TuyouraOu11Plus-20261031 |

> 以下のコマンドは `python C:\ShogiScripts\PsvTools\スクリプト名.py ...` の形で書いています。
> 長いので、行の終わりの `^` で次の行に続けています (コマンドプロンプトの書き方です)。

### 全体の流れ

```mermaid
flowchart TD
    S["0. S の測定<br>教師エンジンと基準エンジンで少しだけ生成して psv_fit_scale"] --> A
    A["1. 教師データの生成<br>yo_selfplay_psv<br>teacher.psv + branch.psv / test_raw.psv"] --> B["2. 検査<br>psv_check"]
    B --> C["3. S の確認<br>psv_fit_scale"]
    C --> D["4. 最大手数の対局を除く<br>psv_drop_maxmoves"]
    D --> E["5. 重複の統計と K の推定<br>psv_dup_stats --estimate-prior"]
    E --> F["6. 結合・重複のまとめ・シャッフル<br>psv_shuffle --dedup<br>検証用は psv_exclude のあと"]
    F --> G["7. BulletOu で学習<br>nn.bin"]
    G --> Q["8. qsearch_psv で局面を静かな局面に置き換え<br>やねうら王のコマンド"]
    Q --> E2["psv_dup_stats → psv_shuffle"] --> G2["もう一度学習"]
    D --> P["9. 進行度<br>kifu_convert --to pack → progress-train → progress.bin"]
    P --> G2
    G --> M["10. 強さの確認<br>selfplay_match"]
    G2 --> M
    M -->|強くなっていたら次の世代へ| S
```

8 と 9 は必要に応じて行う追加の手順です。まずは 0〜7 と 10 だけでも 1 サイクルになります。

---

### ステップ 0: 評価値の尺度 S を測る

エンジンによって評価値の大きさが違います。たとえば駒得だけのエンジンは、NNUE のエンジンより
同じ形勢でもずっと大きな評価値を出します。このまま学習すると、できた評価関数の評価値も大きくなりすぎます。

そこで最初に、**教師エンジン**と**基準エンジン**でそれぞれ少しだけ (1 万局くらい) 教師データを作り、
`psv_fit_scale.py` で「評価値がいくつなら勝率何 %」という尺度 S を測っておきます。

```bat
rem 教師エンジンで少しだけ作る
python C:\ShogiScripts\PsvTools\yo_selfplay_psv.py --engine teacher_engine.exe ^
  (ステップ 1 と同じオプション) ^
  --output S-target.psv --kifu-out S-target.jsonl --games 10000 --seed 1

rem 基準エンジンで少しだけ作る (評価関数の場所などのオプションを足す)
python C:\ShogiScripts\PsvTools\yo_selfplay_psv.py --engine ref_engine.exe ^
  --option EvalDir=ref_eval --option FV_SCALE=24 ^
  (ステップ 1 と同じオプション) ^
  --output S-ref.psv --kifu-out S-ref.jsonl --games 10000 --seed 2

rem それぞれの S を測る (--sample を大きくすると全局面を使う)
python C:\ShogiScripts\PsvTools\psv_fit_scale.py S-target.psv --sample 1000000000000
python C:\ShogiScripts\PsvTools\psv_fit_scale.py S-ref.psv    --sample 1000000000000
```

`psv_fit_scale.py` の結果の `推定した S = ...` の値をメモします。ここでは仮に、
教師エンジンの S を **S_target**、基準エンジンの S を **S_ref** と呼びます。

結果には評価値の帯ごとに「実際の勝率」と「モデル (推定した S の式)」が並びます。
2 つの列が近ければ、S がうまく推定できています。

> 測定用の PSV でも、`psv_dup_stats.py` で序盤の局面の偏りを見たり、
> `kifu_convert.py` で棋譜を KIF にして ShogiGUI で見たりして、生成の設定がおかしくないか確かめておくと安心です。

### ステップ 1: 教師データを作る (`yo_selfplay_psv.py`)

本番の教師データを作ります。`--score-rescale S_target:S_ref` を付けると、
教師エンジンの評価値を基準エンジンの尺度に換算して書き出します (評価値 × S_ref ÷ S_target。詰みの値はそのまま)。

```bat
python C:\ShogiScripts\PsvTools\yo_selfplay_psv.py ^
  --engine teacher_engine.exe ^
  --option USI_Hash=1024 --option PvInterval=100000000 ^
  --option EnteringKingRule=CSARule27 ^
  --option NetworkDelay=0 --option NetworkDelay2=0 ^
  --option USI_OwnBook=false --option BookFile=no_book ^
  --output teacher.psv --output-branch branch.psv --kifu-out teacher.jsonl ^
  --games 1000000 --workers 8 --threads 1 ^
  --play-depth 5 --analysis-depth 8 ^
  --analysis-passes 1 --analysis-order backward --score-select last ^
  --score-rescale S_target:S_ref ^
  --max-moves 320 ^
  --random-opening-ply 10-16 --random-opening-pieces multipv ^
  --random-multipv 8 --random-multipv-diff 300 --random-multipv-depth 5 --record-random-moves ^
  --mate-conflict last ^
  --branch-buckets 0-7 --branch-max-score 2500 --branch-diff 250 ^
  --branch-per-position 2 --branch-max-per-game 32 --branch-depth 8 ^
  --go-timeout 10 --max-consecutive-timeouts 10 ^
  --no-isready-each-game --priority below-normal ^
  --seed 3
```

`S_target:S_ref` のところは、ステップ 0 で測った 2 つの値に置き換えてください (例: `--score-rescale 1400:520`)。

オプションをグループごとに説明します。

| グループ | オプション | 意味 |
|---|---|---|
| エンジン | `--engine` / `--option 名前=値` | 使うエンジンと、エンジンに渡す USI オプション。定跡は使わない (`USI_OwnBook=false`) |
| 出力 | `--output` | 教師データ (PSV)。**追記**されます |
| | `--output-branch` | 枝分かれの局面を書く別の PSV (下の説明を参照) |
| | `--output-better` | (使うときだけ) 解析の最善手が対局で指した手と違った局面から、最善手を指した局面を書く別の PSV (下の説明を参照) |
| | `--kifu-out` | 棋譜と評価値の JSONL。検査や KIF 変換に使います |
| 量と並列 | `--games` | 今回指す対局数 |
| | `--workers` / `--threads` | 同時に指す対局数 / 1 エンジンのスレッド数。`workers × threads` を CPU のスレッド数くらいにします |
| 思考量 | `--play-depth` / `--analysis-depth` | 対局のときと、終局後に解析し直すときの探索の深さ (`--play-nodes` などでノード数や時間でも指定できます) |
| 解析 | `--analysis-order backward` | 終局側から開始局面へ向かって解析し直します |
| | `--score-select last` | 局面の評価値に、最後の解析の値を使います |
| 序盤の散らし方 | `--random-opening-ply 10-16` ほか | 最初の 10〜16 手 (局ごとに 10, 12, 14, 16 から選ぶ) を、MultiPV の上位 8 手 (最善手から 300 以内) からランダムに選んで、同じ対局ばかりにならないようにします。先手と後手のランダムな手が同じ数になるように、手数は偶数だけ指定できます |
| 枝分かれ | `--branch-*` | 玉が珍しい位置にある局面 (BulletOu の k3k3 のバケット 0〜7) から 1 手だけ別の手を指した局面を作り、少ない局面を補います |
| 安定して回す | `--go-timeout` ほか | エンジンが返事をしないときにやり直します |
| | `--no-isready-each-game` | 対局ごとの `isready` を省いて少し速くします |
| | `--priority below-normal` | 生成中も PC の他の作業が重くなりにくくなります |

**別の最善手の局面 (`--output-better better.psv`、使うときだけ)**

対局は浅く (`--play-depth 5`)、解析は深く (`--analysis-depth 8`) 読むので、解析の最善手が対局で指した手と
違うことがよくあります。`--output-better` を付けると、その局面で解析の最善手を指した局面 (本筋にない局面) を作り、
本筋と同じ思考量で解析して別の PSV に書きます。

- 序盤のランダムな手 (`--random-opening-ply`) を指した局面からは作りません。
- 勝敗欄は、枝分かれの局面と同じく評価値の勝率で引きます (`--better-result-scale`。省略時は `--score-rescale` の右の値など)。
- 食い違った局面の数だけ探索が増えます。1000 局ごとと終了時に、食い違った割合 (手数の帯ごと) と書き出した局面数を表示します。
- 学習に使うときは、`branch.psv` と同じように扱います (ステップ 2 の検査、ステップ 6 の `psv_exclude.py` と `psv_shuffle.py` の `--eval-only`、
  ステップ 8 の `qsearch_psv` に `better.psv` を足します)。検証用のデータには付けません。

- 何日もかかるので、途中で止めてもかまいません。`Ctrl+C` を 1 回押すと、対局中の局が終わってから止まります
  (もう 1 回押すと、対局中の局を捨ててすぐに止まります)。
  出力は追記なので、**同じコマンドをもう一度実行すれば続きから増やせます** (`--games` はその回に指す局数です。
  `--kifu-out` を付けていれば局番号が続きから振られ、ランダムな序盤も前回とは変わります)。
- 1 局ごとに `teacher.psv.selfplay-progress.json` に出力ファイルの大きさを保存します。強制終了や停電で書きかけの 1 局が残っても、
  次に起動したときに、PSV・棋譜・`.pack` などをすべて最後に書き終えた対局までそろえて戻します。生成が終わったら消してかまいません。
- `--output` や `--kifu-out` などに違う形式のファイルを指定したときや、エンジンにない `--option` の名前を指定したときは、始める前に止まります。
- 目標の局数まであと何局かは、ステップ 2 の `psv_check.py --target-games 目標局数` で分かります。

#### 検証用のデータは別に作る

学習の途中で「学習に使っていない局面」でどれだけ当たるかを見るために、検証用のデータを
**別の seed** で少しだけ作ります。枝分かれ (`--output-branch`) と別の最善手の局面 (`--output-better`) は付けません。

```bat
python C:\ShogiScripts\PsvTools\yo_selfplay_psv.py ^
  (ステップ 1 と同じオプション。ただし --output-branch・--branch-*・--output-better は付けない) ^
  --output test_raw.psv --kifu-out test.jsonl --games 10000 --seed 4
```

> 1 本の PSV を後から分けたいときは、`psv_split.py` を使います
> (例: `psv_split.py teacher.psv --tail 1048576 --train train_raw.psv --test test_raw.psv`)。
> 対局の切れ目で分けるので、同じ対局の局面が学習用と検証用の両方に入ることはありません。

### ステップ 2: 壊れていないか調べる (`psv_check.py`)

```bat
python C:\ShogiScripts\PsvTools\psv_check.py teacher.psv --kifu teacher.jsonl --target-games 2000000
python C:\ShogiScripts\PsvTools\psv_check.py test_raw.psv --kifu test.jsonl
python C:\ShogiScripts\PsvTools\psv_check.py branch.psv --positions-only
python C:\ShogiScripts\PsvTools\psv_check.py better.psv --positions-only
```

最後に `結果: 問題は見つかりませんでした` と出れば OK です。
局数・局面数・勝敗の割合・終局理由 (詰み・最大手数・千日手・入玉宣言) なども表示されます。

- **`branch.psv`・`better.psv` には `--positions-only` を付けます。**
  枝分かれの局面などは 1 局の続きではなく、1〜数局面ずつの切れ切れの局面なので、
  対局のつながりを見る検査 (局数・勝敗の向き・次の局面とのつながり) には当てはまりません。
  `--positions-only` を付けると、形式と局面ごとの検査 (局面の読み直し・指し手の合法性) だけをします
  (付けないと「問題があります」と出ますが、壊れているわけではありません。`--fix` もかけないでください)。
- 本当に問題があったときは `--fix` を付けると、問題のある対局を取り除いたファイルを**別名で**作ります
  (例: `teacher.fixed.psv`)。元のファイルは書き換えません。
  `PSV と JSONL が対応しません` と出たときは、`--kifu` に別の生成の JSONL を渡していないか確かめてください (このときは `--fix` でも何も書き出しません)。
- `続けて書かれていて gamePly だけでは 1 局に見える所が…` と出るのは問題ではありません。
  次の対局が大きい手数から始まる (`--startpos-file` を使ったときなど) と、手数だけでは切れ目が分からないので、JSONL を見て分けています。
  **`--startpos-file` を使った PSV は、`--kifu` を付けて調べてください。**
- 既定では 20 万局面を抜き出して cshogi で検査します。全局面を調べるなら `--sample 0` (時間がかかります)。
- `40 バイトすべて 0 のレコード` と出たら、書き出しの途中で止まった (PC が落ちたなど) ファイルの可能性があります。
  BulletOu (5fc250e 以降) は学習のときにこのレコードを無視して `WARN: ignored N all-zero teacher records` と表示しますが、
  教師データとしては `--fix` で取り除いておく方が確実です。

### ステップ 3: S を確かめる (`psv_fit_scale.py`)

できた教師データの S を測ります。`--score-rescale` が効いていれば、ステップ 0 の **S_ref に近い値**になります。

```bat
python C:\ShogiScripts\PsvTools\psv_fit_scale.py teacher.psv --sample 10000000
```

ここで出た S を、この先の **`--scale` / `--dedup-scale` と、BulletOu の `wrm_target_scaling`** に使います。
以下ではこの値を **S** と書きます。

### ステップ 4: 最大手数の引き分けを取り除く (`psv_drop_maxmoves.py`)

決着がつかずに最大手数で終わった対局は、勝敗が形勢と関係ないので取り除きます (千日手の引き分けは残します)。

```bat
python C:\ShogiScripts\PsvTools\psv_drop_maxmoves.py teacher.psv  -o teacher_nomax.psv ^
  --kifu teacher.jsonl --kifu-out teacher_nomax.jsonl
python C:\ShogiScripts\PsvTools\psv_drop_maxmoves.py test_raw.psv -o test_nomax.psv --kifu test.jsonl
```

- `--kifu` を付けると、棋譜の終局理由で正確に判定します。付けなくても PSV だけで判定できます。
- **シャッフルより前**に行います (シャッフルすると対局の切れ目が分からなくなるため)。

### ステップ 5: 重複局面を調べて K を決める (`psv_dup_stats.py`)

平手の初期局面や序盤の局面は、何十万回も出てきます。
こうした**重複局面**は、次のステップで 1 つにまとめます。
そのとき「評価値」と「その局面から実際に何勝何敗だったか」をどのくらいの割合で混ぜるか (K) を、ここで推定します。

```bat
python C:\ShogiScripts\PsvTools\psv_dup_stats.py teacher_nomax.psv --out dup_main.tsv ^
  --min-count 10 --top 0 --scale S --memory-mib 12288 --estimate-prior
```

- `--scale` にはステップ 3 の S を入れます。
- 結果の表の **「最適K」** (交差検証で一番よかった K) を目安に、次のステップの `--dedup-result-prior` の値を決めます。
  重複回数の帯ごと (2〜9 回、10〜99 回、…) と全体の値が出ます。下にはモーメント法で求めた K も参考に出ます。
- 帯によって最適 K がばらつくときや、「全体」が `結果のみ` のように極端な値になるときは、
  帯ごとの値 (10〜99 回の帯など) やモーメント法の K を見比べて、間くらいの値を選びます。
- `dup_main.tsv` は重複の多い順の一覧で、Excel で開けます。
- `--memory-mib` は使ってよいメモリの目安 (MiB) です。PC のメモリに合わせてください。

### ステップ 6: 結合・重複のまとめ・シャッフル (`psv_shuffle.py`)

学習用は本筋 (`teacher_nomax.psv`) と枝分かれ (`branch.psv`) を 1 本にまとめ、
重複局面をまとめてからシャッフルします。検証用も同じ設定で作ります (seed は別にします)。

検証用は、先に**学習用に出てくる局面を取り除いて** (`psv_exclude.py`) からシャッフルします。
検証用と学習用は同じ設定で生成するので、平手の初期局面や序盤の局面など、同じ局面がかなり入っています。
それらを除くと、検証の損失が「学習で見たことのない局面でどれだけ当たるか」だけになり、過学習が見分けやすくなります。

```bat
python C:\ShogiScripts\PsvTools\psv_exclude.py test_nomax.psv --exclude teacher_nomax.psv branch.psv -o test_excl.psv
```

- `--exclude` に、学習に使う PSV を全部並べます (ステップ 8b の `tree_rescored.psv` も混ぜるなら、それも足します)。
- 同じ局面かどうかは、盤面・持ち駒・手番 (PackedSfen の 32 バイト) だけで決めます。手数・評価値・勝敗は見ないので、
  違う手順で同じ局面になったものも取り除きます。学習用に 1 回でも出た局面は、検証用から何回出ていても全部取り除きます。
- 検証用だけをメモリに読み、学習用は順に読み流すだけなので、学習用が何 GB あってもメモリは検証用の大きさ程度で済みます。
- 取り除いた数を、学習用のファイルごとと手数の帯ごとに表示します。`--dry-run` を付けると数えるだけで書き出しません。
- 序盤の局面は検証用からほとんど消えるので、検証の局面の分布が変わります。取り除く前の検証用で測った損失とは比べられません。
- 出力は局の途中の局面が抜けるので、`psv_check.py`・`psv_split.py`・`psv_drop_maxmoves.py`・`kifu_convert.py` (psv の入力) には使いません
  (それらは先にかけます)。

```bat
python C:\ShogiScripts\PsvTools\psv_shuffle.py teacher_nomax.psv --eval-only branch.psv -o train.psv ^
  --seed 5 --memory-mib 16384 ^
  --dedup --dedup-mode trimmed --dedup-trim 10 --dedup-space winrate ^
  --dedup-result-prior K --dedup-mate-conflict last --dedup-scale S --dedup-result sample

python C:\ShogiScripts\PsvTools\psv_shuffle.py test_excl.psv -o test.psv ^
  --seed 6 --memory-mib 16384 ^
  --dedup --dedup-mode trimmed --dedup-trim 10 --dedup-space winrate ^
  --dedup-result-prior K --dedup-mate-conflict last --dedup-scale S --dedup-result sample
```

| オプション | 意味 |
|---|---|
| `--eval-only` | 勝敗が実際の対局の結果でない PSV (`branch.psv` など)。評価値の平均には使い、勝敗には使わない (下の説明を参照) |
| `--dedup` | 同じ局面を 1 つにまとめる |
| `--dedup-mode trimmed --dedup-trim 10` | まとめるときの評価値は、上下 10% ずつを除いた平均にする |
| `--dedup-space winrate` | 平均は評価値のままではなく、勝率に直してから取る |
| `--dedup-result-prior K` | 重複の多い局面ほど、実際の勝率を評価値に混ぜる (K はステップ 5 の値) |
| `--dedup-scale S` | 評価値と勝率の換算に使う S (ステップ 3 の値) |
| `--dedup-result sample` | 勝敗の欄は、重複したレコードから 1 つを無作為に選ぶ |
| `--skip-in-check` | (試すときだけ) 王手がかかっている局面を除く。cshogi が必要 |
| `--max-abs V` | \|score\| が V 以上の局面を除く。BulletOu の `score_drop_abs` と同じ条件 (31753 なら詰みとその上限値だけ) |

- **`--max-abs`** で除いておくと、学習に効く局面だけでバッチが埋まります (ふつうの SFNN では、BulletOu の `score_drop_abs` は、除く局面も重み 0 でバッチに入れます)。
  局面をまとめるときは、詰みでない V 以上のレコードを先に除いて残りで平均し、詰みのレコードがある局面は、まとめた後に局面ごと除きます。
  `--lambda` を使っても、変える前の評価値で判定します。
- ほかの人の PSV には、普通の評価値と違う決まった値 (やねうら王の優等局面の 28000 など) が入っていることがあります。
  `psv_fit_scale.py` で「次の評価値に局面が集中しています」と出たら、その値を `--max-abs` に指定してください。
- **`--skip-in-check`** は、探索でほとんど評価しない局面を学習から除くための指定です。強くなるかは、付けた PSV と付けない PSV で学習して、対局で比べてください。
  全局面を cshogi で調べるので時間がかかります (`--jobs` 個のプロセスで並列に調べます。数十億局面なら数時間)。
  比べる間は、同じ `test.psv` を使ってください。`qsearch_psv` を使うときは、局面を置き換えた後の `psv_shuffle.py` に付けます。
- 除いた局面は出力から戻せないので、元の PSV は残しておいてください。除いた数は最後に表示します。
- 一時ファイルを使うので、メモリより大きな PSV も処理できます。**入力の約 2 倍の空きディスク容量**が必要です。
- `--dedup-result-prior` を使うと「BulletOu では λ=1.0 (勝敗項なし) を勧めます」と表示されます。
  重複局面の評価値に試合の勝率がもう入っているので、勝敗を二重に使わないためです。
  λ を 1 未満で学習するなら、次の `--lambda` を付けます。
- **`--eval-only` には、勝敗欄が評価値の勝率で引いた値の PSV を書きます**
  (`branch.psv`、`better.psv`、`psv_rescore.py` の `tree_rescored.psv` など。`--eval-only` のあとに並べ、ほかの入力には書きません)。
  これらの局面も出力に入り、同じ局面の評価値の平均にも使いますが、本筋の局面と重なったときに
  「試合の勝率」(`--dedup-result-prior`) や勝敗欄に混ざらないようにします。
  混ざると、実際の対局の勝率が評価値の勝率の方へ薄まります。本筋と重ならなかった局面は、今までどおり引いた勝敗のまま出ます。

#### λ を 1 未満で学習するとき (`--lambda`)

BulletOu の学習の目標値は「λ × 評価値の勝率 + (1 − λ) × 勝敗」です。`--lambda` に学習の `lambda` を書くと、
次の局面の評価値と勝敗欄を、学習でこの計算をしたときに**ちょうど狙った勝率になる組**に置き換えます
(`--dedup-scale` は学習の `wrm_target_scaling` と同じ値にします)。

| `--lambda-scope` | 置き換える局面 | 効果 |
|---|---|---|
| `dup` | 試合の勝率を混ぜた重複局面 (`--dedup-result-prior`) | 学習の勝敗項で試合の結果を二重に使わない |
| `eval-only` | 実際の対局のレコードがない `--eval-only` の局面 | 評価値から引いた勝敗の揺らぎがなくなり、勝敗項は本物の対局結果にだけかかる |
| `both` (既定) | 両方 | |

```bat
python C:\ShogiScripts\PsvTools\psv_shuffle.py teacher_nomax.psv --eval-only branch.psv better.psv tree_rescored.psv -o train.psv ^
  --seed 5 --memory-mib 16384 ^
  --dedup --dedup-mode trimmed --dedup-trim 10 --dedup-space winrate ^
  --dedup-result-prior K --dedup-mate-conflict last --dedup-scale S --dedup-result sample ^
  --lambda 0.8875
```

- 勝敗欄は、互角に近い局面 (λ = 0.8875、S = 545 なら評価値でおよそ ±120 以内) は引き分け、それより有利なら勝ち、不利なら負けにし、
  評価値はそれに合わせて計算し直します。評価値の符号 (どちらが有利か) は変わりません。
- それ以外の局面 (重複していない本筋の局面など) は変えないので、学習では今までどおり λ で本物の勝敗が混ざります。
- 学習の `lambda`・`wrm_target_scaling` と違う値で作ると狙いがずれます。**学習の設定と必ずそろえてください**。
  検証用 (`test.psv`) も同じ `--lambda` で作ると、検証の損失が学習と同じ目標値で測れます。
- `--lambda` で作ったデータと作っていないデータで学習した結果は、検証の損失では比べられません (目標値が違うため)。対局で比べてください。

### ステップ 7: BulletOu で学習する

まず、BulletOu で学習用・検証用の局面数を数えます。

```bat
bulletou.exe --teacher train.psv --count-teacher
bulletou.exe --teacher test.psv  --count-teacher
```

数えた局面数から、BulletOu の設定ファイル (JSON) の値を決めます。
たとえば、1 回の学習 (エポック) で全局面をおよそ 1 回ずつ使い、それを N 個のスーパーバッチに分けるなら:

```
positions_per_superbatch = (局面数 ÷ batch_size ÷ N を切り捨てた数) × batch_size
superbatches             = N
```

(例: `batch_size` が 16384 なら、局面数 ÷ 16384 ÷ N を切り捨てて 16384 を掛けます)

ほかに、設定ファイルでは主に次を合わせます。

| 設定 | 値 |
|---|---|
| 学習データ / 検証データ | `train.psv` / `test.psv` |
| `wrm_target_scaling` | ステップ 3 の S |
| λ (勝敗項の割合) | `--dedup-result-prior` を使ったときは 1.0。`--lambda L` で作ったときは L |
| `skip_in_check` | (試すときだけ) `true` にすると、王手がかかっている局面を学習に使わない。ステップ 6 で `--skip-in-check` を付けたなら不要 |
| `score_drop_abs` | 31753 (詰みを除く)。ステップ 6 で `--max-abs V` を付けたなら V と同じ値 |
| `validation_score_drop_abs` | `score_drop_abs` と同じ値。BulletOu dec8732 (2026-12-26) から、検証の局面はこちらで除きます |

**検証の局面にも `validation_score_drop_abs` を指定する**

BulletOu dec8732 より前は、`score_drop_abs` が検証 (`test_value_loss` など) の局面にも効いていました。今は学習の局面だけに効き、
`validation_score_drop_abs` を書かないと、詰みの局面も検証に入ります。学習の結果は変わりませんが、検証の損失を前の学習の記録と比べられなくなります。
前の版の途中から再開するときも、同じ値を足してください (足しても再開できます)。前の版の BulletOu は、この設定を読めずにエラーになります。

**王手の局面を除く (`"skip_in_check": true`)**

BulletOu dbdbb60 (2026-12-26) から、PSV を作り直さずに、王手がかかっている局面を学習のときに飛ばせます。王手の局面は、
次の手が限られていて静的な評価が付けにくいので、除くと評価関数が強くなることがあります (対局で比べて決めてください)。

- `"teacher_shuffle_buffer_sbs": 0` にして、教師のメモリキャッシュ (`teacher_memory_cache_sbs`) は使わないでください (使うとエラーになります)。
- 飛ばした分だけ、同じ学習量でも PSV を多く読みます。`--count-teacher` の局面数は王手の局面も含むので、PSV を 1 回だけ読ませたいときは、
  上の式の局面数に、王手の局面を除いた数を使います。下の「条件を付けて局面数を数える」の方法で数えられます。
- 強さを比べるときは、`skip_in_check` と `tag` 以外の設定を同じにします。PSV の終わりまで読むと先頭に戻るので、学習量を変えなくても動きます。

**条件を付けて局面数を数える (`psv_check.py --count`)**

ステップ 6 で `--skip-in-check`・`--max-abs` を付けて作った PSV なら、`--count-teacher` の局面数をそのまま使えるので、この計算は要りません。

```bat
python C:\ShogiScripts\PsvTools\psv_check.py train.psv --count --skip-in-check --max-abs 31753
```

- `--skip-in-check` は王手がかかっている局面を (`skip_in_check`)、`--max-abs V` は |score| が V 以上の局面を (`score_drop_abs`) 除きます。
  学習の設定に合わせて、片方だけでも、どちらも付けなくても使えます。検査はしません。
- 上の式の局面数には、`残り` ではなく **`BulletOu が PSV を 1 回読むときの局面数`** を使います (`--max-abs` を付けないときは `残り` と同じ)。
  BulletOu は、王手の局面は読み飛ばして次の局面で埋めますが、`score_drop_abs` の局面は、損失の重みを 0 にしてバッチに入れるためです。
  SFNNv20 (`SFNNv20_...`) の学習だけは、BulletOu dec8732 から `score_drop_abs` の局面も読み飛ばすので、`残り` を使います。

設定ファイルができたら学習します。ログはファイルに残しておくと後で比べやすくなります。

```bat
bulletou --settings-file gen1-1.json > gen1-1-log.txt 2>&1
```

設定ファイルの書き方の詳細は、[BulletOu のドキュメント](https://github.com/yaneurao/BulletOu) を参照してください。

### ステップ 8 (追加): 局面を「静かな局面」に置き換える (やねうら王の `qsearch_psv`)

駒の取り合いの途中の局面は、評価関数にとって「その瞬間の駒の損得」と「本当の形勢」がずれていて、学習しにくい局面です。
やねうら王の **`qsearch_psv`** コマンドは、PSV の各局面について静止探索 (駒の取り合いだけを読む探索) を行い、
その読み筋の最後の局面 (取り合いが終わった静かな局面) に置き換えた PSV を書き出します。

- 評価値と勝敗は元の値を使います (置き換えで手番が変わったときは、向きを合わせて符号を反転します)。
- 指し手の欄は空 (0) になります。
- 静止探索には、そのとき読み込んだ評価関数を使います。**ステップ 7 で学習した評価関数**を使うのがおすすめです。

やねうら王を起動し、次のように 1 行ずつ入力します (USI のコマンドです)。

```
YaneuraOu.exe
usi
setoption name EvalDir value ステップ7で作った評価関数のフォルダ
setoption name FV_SCALE value 24
setoption name Threads value 8
setoption name USI_Hash value 64
isready
qsearch_psv teacher_nomax.psv teacher_qs.psv
qsearch_psv test_nomax.psv    test_qs_raw.psv
qsearch_psv branch.psv        branch_qs.psv
quit
```

- `isready` のあとでないと動きません。`Threads` の数だけ並列に処理します。
- 評価関数に合った (同じアーキテクチャでビルドした) やねうら王の実行ファイルを使ってください。
- `FV_SCALE` などは、その評価関数に合わせた値にします。

置き換えると、**別々だった局面が同じ静かな局面に集まるので、重複がぐっと増えます**。
そのため、K を推定し直してからシャッフルします。
検証用は、置き換えたあとのファイルどうしで、学習用に出てくる局面を取り除き直します (置き換えで局面が変わるため)。

```bat
python C:\ShogiScripts\PsvTools\psv_exclude.py test_qs_raw.psv --exclude teacher_qs.psv branch_qs.psv -o test_qs_excl.psv

python C:\ShogiScripts\PsvTools\psv_dup_stats.py teacher_qs.psv --out dup_main_qs.tsv ^
  --min-count 10 --top 0 --scale S --memory-mib 12288 --estimate-prior

python C:\ShogiScripts\PsvTools\psv_shuffle.py teacher_qs.psv --eval-only branch_qs.psv -o train_qs.psv ^
  --seed 7 --memory-mib 16384 ^
  --dedup --dedup-mode trimmed --dedup-trim 10 --dedup-space winrate ^
  --dedup-result-prior K --dedup-mate-conflict last --dedup-scale S --dedup-result sample

python C:\ShogiScripts\PsvTools\psv_shuffle.py test_qs_excl.psv -o test_qs.psv ^
  --seed 8 --memory-mib 16384 ^
  --dedup --dedup-mode trimmed --dedup-trim 10 --dedup-space winrate ^
  --dedup-result-prior K --dedup-mate-conflict last --dedup-scale S --dedup-result sample
```

K は、`teacher_qs.psv` で推定し直した値を使います。置き換え後は 2〜9 回の帯がとても大きくなり、「全体」の最適 K が `結果のみ` になることがあるので、10 回以上の帯の値を目安にします。
そのあと、ステップ 7 と同じように局面数を数えて設定ファイルを直し、`train_qs.psv` / `test_qs.psv` で学習します。

> **注意:** `qsearch_psv` の出力は、局面が置き換わっているので「対局の順に並んだ PSV」ではなくなっています。
> `psv_check.py`・`psv_split.py`・`psv_drop_maxmoves.py`・`kifu_convert.py` (psv の入力) は、
> **置き換える前の PSV** (`teacher_nomax.psv` など) に使ってください。

### ステップ 8b (追加): 探索木の局面を集めて評価値を入れ直す (`ENABLE_SEARCH_TREE_SAMPLING` → `psv_rescore.py`)

自己対局の局面は「実際に指された手順」の局面だけですが、やねうら王が探索の途中で調べた局面 (探索木の局面) には、
対局では現れにくい局面がたくさん含まれます。これを集めて教師データに加える方法です。

**1. 探索木の局面を集める**

やねうら王を `ENABLE_SEARCH_TREE_SAMPLING` 付きでビルドします (NNUE / SFNN の評価関数のビルドで使えます)。
いつものビルドのコマンドに `EXTRA_CPPFLAGS=-DENABLE_SEARCH_TREE_SAMPLING` を足すだけです
(やねうら王の `source` フォルダで、MSYS2 などのシェルから。`TARGET_CPU` や `YANEURAOU_EDITION` はいつもどおり)。

```sh
make -j normal TARGET_CPU=AVX2 YANEURAOU_EDITION=YANEURAOU_ENGINE_SFNN_... COMPILER=clang++ EXTRA_CPPFLAGS=-DENABLE_SEARCH_TREE_SAMPLING
```

このやねうら王は、USI オプションの `SearchTreeSampleFile` (書き出すファイル) と `SearchTreeSampleRate` (0〜1 の確率) を設定すると、
探索中に評価関数を呼んだ局面を、その確率で PSV に追記します。たとえば `yo_selfplay_psv.py` で自己対局させながら集められます。

```bat
python C:\ShogiScripts\PsvTools\yo_selfplay_psv.py --engine sampling\YaneuraOu.exe ^
  --option EvalDir=eval --option SearchTreeSampleFile=D:\work\tree.psv --option SearchTreeSampleRate=0.001 ^
  --output teacher_tree_games.psv --games 1000 --workers 4 --threads 1 --play-nodes 100000
```

- **`yo_selfplay_psv.py` は、エンジンのプロセスごとに別のファイルに書かせます。**
  上の例なら `D:\work\tree.w00.psv`・`tree.w01.psv`・`tree.w02.psv`・`tree.w03.psv` ができます
  (`tree.psv` そのものはできません)。先手用と後手用で別のエンジンや別のオプションにしたときは、
  `tree.w00b.psv` (先手用)・`tree.w00w.psv` (後手用) のように分かれます。
  別々のプロセスが同じファイルに書くとレコードが混ざって壊れることがあるためで、こうしておけば `--workers` をいくつにしてもかまいません。
- `SearchTreeSampleFile` の相対パスは、`yo_selfplay_psv.py` を実行したフォルダから見た位置になります
  (エンジンのフォルダではありません)。フォルダは先に作っておいてください。
- エンジンを起動するたびに、そのファイルの末尾の書きかけのレコード (強制終了したときなどに残る、40 バイトに足りない部分) を
  切り落としてから追記するので、`Ctrl+C` で止めたあと同じコマンドで続けてもかまいません。
  終了時に「探索木の局面: 4 ファイル, 123456 局面」のように、それまでに集まった数を表示します。
- `SearchTreeSampleFile` のない (`ENABLE_SEARCH_TREE_SAMPLING` なしでビルドした) やねうら王を指定すると、エラーで止まります。
  `SearchTreeSampleRate` を指定し忘れると (0 のままだと何も集まらないので) 警告が出ます。
- 集まる局面の数は、だいたい「探索したノード数 × `SearchTreeSampleRate`」より少なめです (評価関数を呼ばないノードもあるため)。
  **評価関数や枝分かれの設定で大きく変わり、ファイルがとても大きくなることがあります。** 対局 depth 5・解析 depth 8 (枝分かれあり) で
  試したところ、Rate 0.001 で本筋の教師 1 局面あたり、ある試験では 50 局面ほど (1 局あたり 7000 局面ほど、約 0.3 MB)、
  Sirius の評価関数 (CYF) で 4 局だけ試したときは 1.8 局面ほど (うち対局の探索の分が 3 割ほど) でした。
  まず `--games 1000` くらいで試し、終了時の「探索木の局面: … 局面」から、本番の局数での量を見積もって Rate を決めてください
  (例: 1 局あたり 7000 局面 @0.001 で、200 万局から 1 億局面ほしいなら 0.001 × 1億 ÷ (7000 × 200万) ≈ 0.000007)。
  `0.000007` のような小さい値や `7e-6` の書き方も使えます。
- やねうら王を手で (将棋所や ShogiGUI などで) 動かすときは、プロセスごとのファイル分けは行われません。
  同じファイルを 2 つ以上のエンジンで同時に使わないでください。
- 書き出されるレコードの評価値は**探索なしの静的評価**で、指し手は空 (0)、勝敗は 0 (不明) です。
  同じ局面がたくさん重複し、駒の取り合いの途中の局面も多いので、そのままでは教師データに向きません。

**局面の選び方 `SearchTreeSampleMode=DepthLeaf` (やねうら王の追加パッチ `YaneuraOu-masterX-SearchTreeSample` が必要)**

既定の `Random` (本家と同じ) は、評価関数を呼んだ局面をそれぞれ確率 Rate で書き出すので、静止探索 (駒の取り合い) の局面が多く、
局面の難しさで量がばらつきます。`DepthLeaf` にすると、`go depth N` の探索の最後の反復で **root から N 手目に来た局面**だけを候補にし、
1 回の探索につき `SearchTreeSamplePerSearch` 局面 (既定 1、`0` なら全部) を無作為に選んで書き出します。
`SearchTreeSampleRate` は「その探索で書き出すかどうか」の確率になります (`1` なら毎回)。

```bat
python C:\ShogiScripts\PsvTools\yo_selfplay_psv.py --engine sampling\YaneuraOu.exe ^
  --option EvalDir=eval --option SearchTreeSampleFile=D:\work\tree.psv ^
  --option SearchTreeSampleMode=DepthLeaf --option SearchTreeSampleRate=1 ^
  --output teacher.psv --games 1000 --workers 8 --threads 1 --play-depth 5 --analysis-depth 8
```

- この例では、**解析の探索 (depth 8) 1 回につき 8 手先の局面を 1 つ**書き出します。対局の探索 (depth 5) からは書き出しません。
- `yo_selfplay_psv.py` の `--tree-sample-searches` で、集める探索を選べます。
  `analysis` は解析の探索 (本筋の解析・枝分かれ局面の解析・`--output-better` の子局面の解析。どれも `--analysis-*` の思考量) だけ、
  `all` は対局と序盤の MultiPV、枝分かれの候補を探す MultiPV も含むすべてです。
  既定の `auto` は、`DepthLeaf` なら `analysis`、`Random` なら `all` です。
  対局の探索の間は、エンジンの `SearchTreeSampleRate` を 0 にして止めます (切り替わるときだけ `setoption` を送ります)。
- 量の目安: 解析の探索 1 回につき 0.9〜1 局面です (置換表が効いて N 手目まで来ない探索もあるため)。
  解析の探索の回数は、ログの「書出N局面」「枝N局面」「別解N局面」の合計です。Sirius で 4 局試したときは、
  解析の探索 673 回から 638 局面 (本筋の教師 1 局面あたり 1.3 局面) で、`Random` の Rate 0.001 の 7 割ほどでした。
  同じ探索の中での重複はなく、本筋・枝分かれ・別解の局面と同じものは 1% ほどでした。
- 王手の局面は書き出しません (`Random` も同じ)。評価値は静的評価値です。N 手目は駒の取り合いの途中のこともあるので、
  静的評価値の絶対値は `Random` より大きめに出ます (上の試験では |評価値| > 2000 が 39%、`Random` は 28%)。探索し直す (下の 2.) ので問題ありません。
- `depth` を指定しない思考量 (`--analysis-nodes` など) の探索からは何も書き出しません (始めに警告が出ます)。
- 追加パッチを当てていないやねうら王に `SearchTreeSampleMode` を指定すると、エラーで止まります。

**`DepthLeaf` の候補の絞り込みと選び方** (12-13 に追加。追加パッチの新しい版が必要)

| USI オプション | 既定 | 内容 |
|---|---|---|
| `SearchTreeSampleMaxStatic` | `0` | 静的評価値の絶対値がこの値を超える局面を選びません (`0` なら制限なし)。下の `psv_rescore.py --max-static` と同じ値にすると、あとで捨てる局面を選ばずに済みます |
| `SearchTreeSampleQuiet` | `false` | 手番側に得をする駒取り (SEE が 0 より大きい駒を取る手) がある局面を選びません。駒の取り合いの途中の局面が減ります |
| `SearchTreeSampleWeight` | `Uniform` | `Uniform`: 一様に選ぶ。`Balanced`: 勝率 p = sigmoid(静的評価値 / S) として p(1 − p) に比例して選ぶ (互角に近い局面ほど選ばれやすい) |
| `SearchTreeSampleBalanceScale` | `600` | `Balanced` の S。静的評価値と同じ単位 (エンジンの FV_SCALE のままの値) なので、`--score-rescale` の前の S (S-target で測った値) を使います |
| `SearchTreeSampleRoot` | `All` | `BestMove` にすると、その探索で bestmove にした手の先の局面だけから選びます (悪い手を指したあとの局面を減らす。12-23 に追加) |
| `SearchTreeSampleSeed` | `0` | 選ぶ乱数の種。`0` なら探索ごとに時刻から作るので、実行するたびに違う局面を選びます。`1` 以上にすると、同じ局面を同じ深さで探索して同じ候補になったときに、同じ局面を選びます (12-24 に追加) |

```bat
  --option SearchTreeSampleMode=DepthLeaf --option SearchTreeSampleRate=1 ^
  --option SearchTreeSampleMaxStatic=3000 --option SearchTreeSampleQuiet=true ^
  --option SearchTreeSampleWeight=Balanced --option SearchTreeSampleBalanceScale=499
```

Sirius の評価関数で自己対局 40 局 (対局 depth 5、解析 depth 8、別解あり。解析の探索 6,589 回)、上限 1 で比べた結果です。

| 設定 | 解析の探索 1 回あたり | \|静的評価値\| の中央値 | ≤ 500 | > 2000 | > 3000 (あとで捨てる) |
|---|---:|---:|---:|---:|---:|
| 一様・絞り込みなし | 0.94 | 1,195 | 30% | 36.9% | 24.7% |
| MaxStatic 3000 | 0.80 | 877 | 35% | 22.8% | 0% |
| MaxStatic 3000 + Quiet | 0.51 | 567 | 46% | 14.7% | 0% |
| MaxStatic 3000 + Quiet + Balanced (S = 499) | 0.51 | 431 | 55% | 8.7% | 0% |
| Balanced (S = 499) だけ | 0.94 | 780 | 39% | 26.6% | 16.8% |

- **`SearchTreeSampleMaxStatic` は入れて損がありません。** 一様のときに捨てずに使える局面は探索 1 回あたり 0.71 局面 (0.94 × 75%) ですが、
  MaxStatic 3000 では 0.80 局面になります (1.13 倍)。
- `SearchTreeSampleQuiet` を付けると、8 手先に落ち着いた局面が 1 つもない探索が多く、局面の数は 3 分の 2 ほどになります。
  落ち着いた局面だけになる代わりに量が減るので、qsearch_psv で落ち着いた局面に直す学習 (tree_qs.psv) をするなら、付けなくてもかまいません。
- `Balanced` は量を変えずに、互角に近い局面を増やします。集まる局面の分布が互角寄りに偏るので、強さへの効果は学習して比べてください。
- `SearchTreeSampleRoot=BestMove` は、root の手ごとに別々に選んでおき、bestmove にした手のものだけを書き出します
  (最善手が最後の反復の途中で変わっても、決まった bestmove の手の先から選びます)。上限 1 なら、ほとんどの探索で 1 局面を書き出せます。
  探索の結果は変わりません。集まる局面が最善の読み筋のまわりに寄るので、`All` と比べるときは学習して比べてください。
  - `All` では、候補の 8〜9 割が「root で bestmove でない手を指した先」の局面でした (6 局面の試験で、depth 3 は 7%、depth 6 は 17% だけが bestmove の手の先)。
    `BestMove` にすると、集まる局面の性質はかなり変わります。
- **探索の種類ごとに切り替える** (`yo_selfplay_psv.py --tree-sample-<名前>-<種類>`): 本筋の局面の解析 (`main`)・
  枝分かれ局面の解析 (`branch`)・`--output-better` の子局面の解析 (`better`) のそれぞれで、探索の前に次の値を送り直します
  (値が変わるときだけ。指定のない種類と、解析以外の探索は `--option` の値)。

  | オプション | USI オプション | 値 |
  |---|---|---|
  | `--tree-sample-rate-main / -branch / -better` | `SearchTreeSampleRate` | 0〜1 (DepthLeaf ではその探索から書き出すかどうかの確率。0 ならその種類からは集めない) |
  | `--tree-sample-per-search-main / -branch / -better` | `SearchTreeSamplePerSearch` | 0 以上の整数 (DepthLeaf で 1 回の探索から書き出す上限。0 なら全部) |
  | `--tree-sample-root-main / -branch / -better` | `SearchTreeSampleRoot` | `All` か `BestMove` (DepthLeaf だけ) |

  たとえば次のようにすると、本筋は半分の探索から 1 局面ずつ、better は 1 回の探索から 3 局面まで、
  「指さなかった良い手の先を、双方が最善で進めた局面」(棋譜には出てこない、実戦で現れやすい質の局面) から選びます。
  枝分かれは `--option` のまま (Rate 1、上限 1、`All`) です。

```bat
  --option SearchTreeSampleMode=DepthLeaf --option SearchTreeSampleRate=1 ^
  --option SearchTreeSampleMaxStatic=3000 ^
  --tree-sample-rate-main 0.5 --tree-sample-per-search-better 3 --tree-sample-root-better BestMove
```
- 種類ごとの値は、開始時のログ (「探索の種類ごと: 本筋 Rate=… PerSearch=… Root=… / …」) で確かめられます。
  tree.psv は種類を区別せずに 1 つのファイルに書くので、種類ごとに分けたいときは別々に実行してください。
- 試験 (3 局、解析 depth 4) では、本筋 162 回・枝分かれ 16 回・better 121 回の探索が、それぞれ指定どおりの値で探索しました。
  別の 2 局の試験で `--tree-sample-rate-main 0` にすると、tree.psv は 182 局面から 82 局面 (枝分かれと better の分だけ) になりました。
- どの設定でも、探索の結果 (指し手・評価値・ノード数) は変わらず、解析にかかる時間もほぼ同じでした。
- 候補は、探索がその局面の静的評価値を求めたところで見ます。置換表で打ち切った局面は候補にならないので、
  12-12 の版より候補が 1 割ほど少なくなりました。また、同じ局面に何度も来たときに選ばれやすくなっていた偏りを直しました。

**2. 調べて、探索し直す** (`psv_rescore.py`)

まず中身を調べます (重複・手数・静的評価の分布・王手の局面の割合などを表示します)。

```bat
python C:\ShogiScripts\PsvTools\psv_rescore.py D:\work\tree.w*.psv --analyze-only
```

- 入力のファイルはいくつでも並べられ、`tree.w*.psv` のようなワイルドカードも使えます (まとめて 1 つの入力として扱い、ファイルをまたいだ重複も除きます)。
- **大きな入力 (数十億レコード) でも動きます。** 重複は、局面のハッシュ (1 レコード 16 バイト) で調べます。
  ハッシュが `--memory-mib` (既定 1024) に収まらないときは、`--tmp-dir` (既定: `--output` のフォルダ。`--analyze-only` なら 1 つ目の入力のフォルダ)
  に一時ファイル 256 個 (合わせて「16 バイト × レコード数」。4 億レコードで約 6 GiB、80 億レコードで約 120 GiB) を作り、1 つずつ調べてから消します。
  空きの多いドライブを `--tmp-dir` に指定してください。結果はメモリの中で調べたときと同じです
  (局面は 64 bit + 32 bit のハッシュで見分けます。別の局面を同じとみなす確率は、4 億局面でも 10 億分の 1 ほどです)。
- 重複をすでに除いたファイル (`psv_shuffle.py --dedup` の出力など) なら、`--no-dedup` で重複の確認をまったくしません (速くなり、一時ファイルも作りません)。

次に、重複を除いた局面を 1 つずつ探索し直し、評価値に探索の値、指し手に最善手を入れて書き出します。

```bat
python C:\ShogiScripts\PsvTools\psv_rescore.py D:\work\tree.w*.psv --output tree_rescored.psv ^
  --engine teacher\YaneuraOu.exe --option EvalDir=eval --option FV_SCALE=24 ^
  --depth 8 --workers 4 --max-static 3000 --score-rescale 499:524 --result-scale 524 --priority below-normal
```

- 探索し直すエンジンは、サンプリング用でなくてかまいません (ふつうは教師エンジン)。エンジンは `--workers` の数だけ、それぞれ `Threads=1` で動きます。
  エンジン 1 つにつき Python の子プロセスを 1 つ使い (タスクマネージャーに python.exe が `--workers` + 1 個見えます)、
  エンジンが探索している間に、前の局面の結果の書き込みと次の局面の準備を済ませます。
- **速さの目安と設定:** 時間のほとんど (9 割以上) はエンジンの探索です。`--no-isready-each-chunk` で探索するときは、
  入力がシャッフル済みなら隣の局面と置換表を共有する利点はほぼないので、`USI_Hash` は 64〜256 で十分です
  (1024 より数 % 速く、`--workers 8` ならメモリも 8 GB → 0.5〜2 GB に減ります。結果は置換表の大きさで少し変わります)。
  逆に、既定の `--isready-each-chunk` (64 局面ごとに置換表を消す) で `USI_Hash` が大きいと、消すのに時間がかかって大きく遅くなります
  (depth 5 で `USI_Hash=1024` だと約 2 倍)。既定のまま使うなら `USI_Hash=16〜64` にしてください。
- **自己対局の教師と尺度・勝敗欄をそろえる:** 自己対局で `--score-rescale 499:524` のように換算しているなら、ここでも同じ
  `--score-rescale 499:524` を付けます。また `--result-scale 524` (学習の `wrm_target_scaling`) を付けると、勝敗欄に
  評価値の勝率で引いた勝ち/負けが入ります (`--branch-result-scale` の枝分かれ局面と同じ考え方)。
  付けないと勝敗欄はすべて 0 (引き分け) になり、学習で勝敗を混ぜると目標が勝率 50% の方に引っぱられます。
- 探索の量は `--nodes` / `--depth` / `--movetime` のどれかで指定します。
- 勝負のついた局面は `--max-static` (静的評価の大きさで、探索する前に除く)、`--skip-mate-scores` (詰みの評価値の局面を除く)、
  `--max-abs-score` (探索の評価値の大きさで除く) で減らせます。探索木の局面は一方的なものが多いので、どれかを使うのがおすすめです。
- 局面が多すぎるときは `--max-positions` / `--sample-rate` でランダムに減らせます。
  **探索し直すのにかかる時間は「局面の数 ÷ 1 秒に探索できる局面の数」です。** 数億局面を depth 8 で探索し直すと何日もかかるので、
  `--analyze-only` で異なる局面の数を見てから、`--max-positions` で使う分だけにするのがおすすめです。
- `--depth` は 1 以上です (やねうら王では `go depth 0` は深さの指定なしになり、`--go-timeout` まで読み続けてしまうため、エラーにします)。
- **途中で止めても (Ctrl+C)、同じコマンドをもう一度実行すれば続きから再開します。** 最初からやり直すときは `--force` を付けます。
  - 最初の起動で入力を 1 回読み、100 万レコードずつのまとまりごとに使える局面の数を数えて `<出力>.progress.json` に保存します。
    再開するときは入力を読み直さずに、すぐ続きを探索します (PC を何度再起動しても、待ち時間はほとんどありません)。
  - 重複を除くとき (既定) は、どのレコードを残すかの表 (1 レコード 1 bit。80 億レコードで 1 GB) を `<出力>.dedup.bits` に保存して、
    再開のときに使います。どちらも最後まで終わったら消えます。
  - 使うメモリはレコード数によらず数百 MB です (重複を除くときは、ほかに表の分)。選んだ局面の一覧はメモリに持たず、まとまりごとに求め直します。
  - エンジン・思考量・`--option`・評価値の換算などが前回と違うと、**違う設定の評価値が 1 つのファイルに混ざらないように止まります。**
    どこが違うかが表示されるので、前回と同じ設定にするか、混ぜてよければ `--allow-changed-settings` を付けてください。
  - 2 回目の `Ctrl+C` は、探索中の局面を捨ててすぐに止まります。その場合も続きから再開できます。
- 64 局面ごとにエンジンの置換表を消してから探索するので、`--workers` の数や途中で止めたかどうかによらず、同じ入力と設定なら同じ結果になります
  (`--no-isready-each-chunk` で消さないようにすると少し速くなりますが、結果が少し揺れます)。

**探索し直す探索の木の局面も集める** (`psv_rescore.py` に `--option SearchTreeSampleFile=...`)

探索し直すエンジンも `ENABLE_SEARCH_TREE_SAMPLING` 付きなら、その探索の木の局面を集めて、次の回の入力にできます
(自己対局 → 探索木 → 探索し直し → その探索木 → …)。指定は `yo_selfplay_psv.py` と同じです。

```bat
python C:\ShogiScripts\PsvTools\psv_rescore.py D:\work\tree.w*.psv --output tree_rescored.psv ^
  --engine sampling\YaneuraOu.exe --option EvalDir=eval --option FV_SCALE=24 ^
  --depth 8 --workers 4 --max-static 3000 --score-rescale 499:524 --result-scale 524 ^
  --option SearchTreeSampleFile=D:\work\tree2.psv --option SearchTreeSampleMode=DepthLeaf ^
  --option SearchTreeSampleRate=1 --option SearchTreeSampleMaxStatic=3000
```

- 書き出すのは `tree2.psv` の **1 つのファイル**です (`yo_selfplay_psv.py` のようなエンジンごとのファイルにはなりません)。
  エンジンはそれぞれ一時ファイル (`tree2.psv.w00.tmp` など) に書き、`psv_rescore.py` が探索結果と同じく 64 局面ずつ順に
  `tree2.psv` へ移します。局面の並びは `--workers` の数によらず同じです。一時ファイルは終わると消えます。
- 止めて再開すると、`tree2.psv` を前回書き終えた位置まで切り詰めてから続けるので、同じ局面の分が二重に入りません。
  `--force` で最初からやり直すと、前回この出力の探索で `tree2.psv` に書いた分を消してからやり直します
  (それより前から `tree2.psv` にあった局面は残ります)。
- 途中で止めたままの探索が使っている `tree2.psv` を、別の探索 (別の `--output`) に指定すると止まります。前の探索を再開したときに、
  別の探索が書いた分が消えないようにするためです。前の探索が終われば、同じ `tree2.psv` の後ろに追記できます。
  使っている探索の記録は `tree2.psv.writer.json` にあり、終わると消えます。
- **追加パッチ `YaneuraOu-masterX-SearchTreeSample` の `tree_leaf_sampler.h` がある版 (2026-12-24 に整理したもの) を当ててビルドしたやねうら王が必要です。** 集めた局面を `bestmove` の前に
  書き出すようになったので、`psv_rescore.py` は書き終わりを待つための探索をしません。古い版を指定すると、取りこぼさないようにエラーで止まります。
  (`yo_selfplay_psv.py` で集めるだけなら、前の版のエンジンも使えます)
- `--option SearchTreeSampleSeed=1` のように種を決めると、`tree2.psv` の中身も `--workers` の数や再開によらず同じになります。
- `SearchTreeSampleMode=DepthLeaf` は `--depth` の探索でしか書き出しません。`tree2.psv` は入力 (`tree.w*.psv`) や `--output` と
  別の名前にしてください。

**3. 学習に混ぜる**

- `--result-scale` を付けなかったときは、出力の**勝敗はすべて 0 (引き分け)** です。学習では勝敗の項を使わない設定にするか、自己対局の教師と混ぜる割合に気をつけてください。
- 出力の局面は対局の順に並んでいないので、`psv_check.py`・`psv_split.py`・`psv_drop_maxmoves.py`・`kifu_convert.py` (psv の入力) には使いません。
  学習用と検証用に分けるときは、集める段階で別々のファイルに書いておくのが簡単です
  (たとえば `tree.w00.psv` だけを検証用にして、学習用は `tree.w0[1-9].psv` で探索し直すなど。
  同じ局面が両方に入ることがあるので、検証用からは `psv_exclude.py` で学習用の局面を取り除きます)。
- 学習に混ぜるときは、ステップ 6 の `psv_exclude.py` の `--exclude` に `tree_rescored.psv` も足します。
- ほかの教師データと一緒に、ステップ 6 の `psv_shuffle.py` でまとめてシャッフルできます。
  勝敗は評価値から引いた値なので、`--eval-only` の方に書きます (`--eval-only branch.psv tree_rescored.psv`)。

### ステップ 9 (追加): 進行度の分類器を作る (`kifu_convert.py --to pack` → BulletOu `progress-train`)

SFNN の LayerStack や入力で「対局の進み具合 (序盤・中盤・終盤)」を使うときは、
進行度の分類器 `progress.bin` を先に学習しておきます。それには対局単位の棋譜 `.pack` が必要です。

```bat
rem シャッフル前・最大手数を除いた PSV から .pack を作る
python C:\ShogiScripts\PsvTools\kifu_convert.py teacher_nomax.psv --to pack -o teacher_nomax.pack --jobs 8

rem BulletOu で進行度を学習する
bulletou progress-train --teacher teacher_nomax.pack --output progress.bin --epochs 5 > progress-train-log.txt 2>&1
```

- 終局していない対局 (最大手数) を「終盤」として教えないように、`teacher_nomax.psv` から作ります。
- 局面の抜け・途中の開始局面・勝敗の食い違い・非合法手のある壊れた対局は書きません (書いた数・除いた数を最後に表示します)。
  つながる所ごとに別の対局として書くなら `--broken split` を付けます。
- できた `progress.bin` は、BulletOu の設定ファイルの `sfnn_progress_bin` に指定します。
  アーキテクチャ名には、進行度を使う接尾辞 (例: `_progress8`。BulletOu パッチを使うなら `_l1progress8` なども) を付けます。

> アーキテクチャや入力を変えて何通りか学習し、ステップ 10 で比べるときは、
> 設定ファイルをコピーして `arch` や `tag` など必要な所だけ変え、ログのファイル名も分けておくと整理しやすくなります。

### ステップ 10: 強くなったか確かめる (`selfplay_match.py`)

新しい評価関数のやねうら王と、前の評価関数のやねうら王を対局させます。
エンジンごとにフォルダを分け、それぞれの `eval\nn.bin` を置いておくのが簡単です。

```bat
python C:\ShogiScripts\PsvTools\selfplay_match.py ^
  --engine1 new\YaneuraOu.exe --engine2 old\YaneuraOu.exe ^
  --option Threads=1 --option USI_Hash=256 ^
  --openings openings.sfen --games 400 --concurrency 4 --nodes 100000 ^
  --sprt 0,10 --kifu-dir match_kifu
```

- 成績は **engine1 から見た値**です (勝率・Elo と 95% 信頼区間・LOS)。
- 開始局面ファイル (`--openings`) の各局面を、先後を入れ替えて 2 局ずつ指します。1 行に 1 局面 (`startpos moves 7g7f …` か `sfen … moves …`) で、
  **`--games` の半分より多い局面を用意してください** (互角局面集など)。`--nodes` で `Threads=1` なら、同じ開始局面からはいつも同じ対局になります。
  同じ棋譜になった対局は 2 局目から集計に入れず、20 局続いたら止めます。
- `--sprt 0,10` を付けると、「強くなった/なっていない」がはっきりした時点で打ち切ります。
- **途中で止めても (Ctrl+C・強制終了・停電)、同じコマンドをもう一度実行すれば続きから指します。** 結果は `match_kifu\match.json` に
  数秒ごとに保存します (`--json` で別の名前にもできます)。`--games` を増やせば、終わった対局の続きも指せます。
  - エンジン・評価関数・思考量・開始局面などが前回と違うと、違う条件の対局が混ざらないように止まり、どこが違うかを表示します。
  - 別の比較をするときは、`--kifu-dir` を別のフォルダにしてください。前の棋譜があるフォルダには上書きしません。
    前の結果と棋譜を消してやり直すなら `--restart` を付けます。
- `--max-plies` (既定 320) は開始局面の手数を含み、エンジンにも `MaxMovesToDraw` で伝えます (`--option` で指定していれば、そちらを使います)。
- `--kifu-dir` の棋譜は floodgate と同じ形の CSA です (指した側の評価値と読み筋は `'** 評価値 読み筋`、評価値は先手から見た値、
  詰みは `%TORYO`)。`kifu_convert.py` で ShogiGUI の KIF にできます。

強くなっていたら、その評価関数を次の世代の教師エンジンにして、ステップ 0 に戻ります。
基準エンジンは「ものさし」なので、ふつうは変えません (変えると、世代ごとに評価値の大きさがずれてしまいます)。

### その他の便利なスクリプト

**棋譜・教師データの形式を変換する** (`kifu_convert.py`)

kif / kifu / ki2 / ki2u / csa / sfen / psv / hcpe / hcpe3 / pack / kifujsonl のどれからどれへも変換します。
**用途ごとのコマンドの例は `kifu_convert.py --help` の最後**にも載っています。

```bat
rem 対局の順の PSV (yo_selfplay_psv.py の出力など) を、1 局 1 ファイルの KIF にする
python C:\ShogiScripts\PsvTools\kifu_convert.py teacher.psv --to kif -o kif

rem floodgate の棋譜を hcpe3 と pack に (out\games.hcpe3 と out\games.pack)
python C:\ShogiScripts\PsvTools\kifu_convert.py D:\kifu\floodgate --to hcpe3 pack -o out --jobs 8

rem 1 ファイルの形式を 1 つだけ書くときは、-o にファイル名を指定できる
python C:\ShogiScripts\PsvTools\kifu_convert.py games.hcpe3 --to psv -o games.psv
```

- 入力の形式は拡張子で決めます (`.kif .kifu .ki2 .ki2u .csa .sfen .usi .txt .psv .bin .hcpe .hcpe3 .pack .jsonl`。`--from` で指定も可)。
  フォルダを指定すると、中の対応するファイルをすべて (サブフォルダも、名前の順に) 読みます。一覧のファイルを `--input-list` で渡すこともできます。
- 壊れた対局やファイルが混ざっていても、そこだけを飛ばして続け、最後に数と例を表示します。
- kif / kifu / ki2 / ki2u / csa は 1 局 1 ファイルで `-o` のフォルダに書きます (入力が棋譜ファイルなら同じ名前、それ以外は `game000001` から)。
  sfen / psv / hcpe / hcpe3 / pack / kifujsonl は全局を 1 ファイルに書きます (`-o` のフォルダの `games.<拡張子>`。`--stem` で名前を変えられます)。
  書き終わるまでは `.tmp` の名前で書くので、途中で止めても中途半端なファイルは残りません。
- **psv / hcpe はシャッフルしていないもの**を前提にします。レコードの局面に指し手を指すと次のレコードの局面になる (psv は gamePly も 1 増える) 所を
  同じ対局とみなして 1 局ずつに分けます。シャッフルしたファイルは始めに調べて止めます。
- `--jobs 8` のように付けると、棋譜はファイルごと、psv は 100 万レコードほどずつ (対局の切れ目で) 分けて並べて変換します。出力は `--jobs 1` と同じです。
- 形式によって持てる情報が違います。消えた情報と補った情報は、最後に「変わった情報」として形式ごとに数を表示します。

| 形式 | 勝敗 | 終局理由 | 評価値 | 開始の手数 | 対局者名・ヘッダ | 消費時間 | コメント |
|---|---|---|---|---|---|---|---|
| kif / kifu | ○ | ○ | ○ (ShogiGUI の「**対局」「**解析」の行。読み筋・深さ・ノード数も) | ○ | ○ | ○ (秒) | ○ |
| ki2 / ki2u | ○ | ○ | ○ (同上) | ○ | ○ | × | ○ |
| csa | ○ | ○ | ○ (floodgate の「'** 値 読み筋」) | × | ○ (CSA にない項目は「'項目：値」) | ○ (秒) | ○ |
| sfen | × | × | × | ○ | × | × | × |
| psv | ○ | 推し量る | ○ | ○ | × | × | × |
| hcpe | ○ | 推し量る | ○ | × | × | × | × |
| hcpe3 | ○ | 千日手・入玉・最大手数の印 | ○ (候補手と訪問回数も) | × | × | × | × |
| pack | ○ | ○ | ○ | ○ | × | × | × |
| kifujsonl | ○ | ○ | ○ (yo_selfplay の解析値も) | ○ | ○ | ○ (ミリ秒) | ○ |

- 評価値のない局面は psv / hcpe / hcpe3 には 0、pack には「評価値なし」(32002) を書きます (`--skip-no-score` なら psv / hcpe には書きません)。
  評価値の数値は換算せずにそのまま運びます (やねうら王・dlshogi・ShogiGUI の解析で尺度が違っても同じ数)。
- 勝敗の分からない対局 (sfen の入力・中断した棋譜) は、psv / hcpe / hcpe3 / pack には既定では書きません (`--unknown-result draw` で引き分けとして書きます)。
- hcpe3 に候補手のない対局 (棋譜からの変換) を書くときは、指した手 1 つ (訪問回数 1) を候補手にします (dlshogi は候補手のない局面を学習に使わないため)。
- KIF / KI2 の変化 (分岐) は本譜だけを読みます。平手・駒落ち・局面図 (BOD、CSA の P1〜P9) から始まる棋譜、KI2 の「右・左・直・上・引・寄・打」、
  CSA の 1 ファイルに複数の対局に対応しています。文字コードは UTF-8 か cp932 かを自動で判定します。
- **ShogiGUI・将棋所・floodgate の棋譜**を読めます。棋譜の評価値と読み筋も読みます。
  - ShogiGUI: 「**対局」(指した手の探索) と「**解析」(局面の解析) の行。評価値は先手から見た値。
  - 将棋所: 指し手の後のコメントの 1 行目の評価値 (「46++」「-11」「+Mate:23」。指した側から見た値) と 2 行目の読み筋。
  - floodgate: `'** 24 -3334FU ...` (指した側の探索の評価値。**先手から見た値**。読み筋は次の手から)。
  - 局面の評価値 (ShogiGUI の解析など) がない局面は、psv などに書くとき、対局時の評価値を指した後の局面の評価値として使います。
- 書き出しは、KIF / KIFU / KI2 / KI2U が **ShogiGUI と同じ形** (ShogiGUI の棋譜を同じ形式に変換すると、元のファイルと
  バイト単位で同じになります)、CSA が **floodgate と同じ形**です。
- 最後の局面が詰んでいれば、終局理由は「詰み」になります (ShogiGUI・将棋所・floodgate は詰まされた側の投了と書くため)。
  書くときは ShogiGUI・floodgate と同じく、詰みも「投了」・`%TORYO` と書きます。sfen の最後の `resign` (ShogiGUI) も読めます。
- 同じ対局は既定ではすべて書きます (`--dedup-games` で 1 つだけ)。

**手持ちの棋譜を教師にする** (`kifu_convert.py` → `psv_rescore.py --keep-result`)

floodgate の棋譜やプロの棋譜など、手持ちの棋譜 (KIF / KIFU / KI2 / KI2U / CSA) を PSV に変換します。
各局面に、その局面で指された手と、対局の勝敗 (手番側から見た値) が入ります。

```bat
rem フォルダの中の棋譜をすべて (サブフォルダも) 変換する
python C:\ShogiScripts\PsvTools\kifu_convert.py D:\kifu\floodgate --to psv kifujsonl -o work ^
  --drop-scores --dedup-games --min-moves 30 --hirate-only --skip-reason time_loss,illegal,perpetual_check --jobs 8
rem → work\games.psv と work\games.jsonl

rem 評価値を入れる (勝敗は棋譜のまま残す。同じ局面も対局ごとに残すので --no-dedup)
python C:\ShogiScripts\PsvTools\psv_rescore.py work\games.psv --output games_scored.psv ^
  --engine teacher\YaneuraOu.exe --option EvalDir=eval --option FV_SCALE=24 ^
  --depth 8 --workers 4 --no-dedup --keep-result --score-rescale 499:524 --priority below-normal
```

- `--drop-scores` で棋譜のコメントの評価値を読まずに、評価値 0 の PSV にします。**そのままでは学習に使えない**ので、
  `psv_rescore.py` で探索し直して評価値を入れます。`--keep-result` で対局の勝敗を残し、`--no-dedup` で同じ局面
  (序盤など) も対局ごとに残します (重複は、あとで `psv_shuffle.py --dedup` が勝敗の数ごとまとめます)。
- 出力は対局の順に並ぶので、`psv_check.py --kifu work\games.jsonl`・`psv_drop_maxmoves.py`・`psv_split.py` もそのまま使えます
  (psv と JSONL を一緒に書くと、JSONL の各局面の `written` が psv に書いた局面と一致します。`psv_rescore.py` の出力も対局の順のままです)。
- 勝敗は「まで77手で先手の勝ち」の行、終局の指し手 (投了・詰みなど)、CSA の `%TORYO` や floodgate の `'summary:` 行から決めます。
  表記と盤面の勝敗が食い違う対局は、最後に数と例を表示します。中断など勝敗の分からない対局は書きません (`--unknown-result draw` で引き分けとして書けます)。
- floodgate なら `--min-rate 3500` で、両者のレーティングが 3500 以上の対局だけにできます。
- `--hirate-only` で、駒落ちの対局と、駒が 40 枚そろっていない局面 (詰将棋など) から始まる対局を書きません。
  駒落ちは手合割の行だけでなく局面からも判断します (平手なら何手目でも盤と持ち駒の駒は 40 枚、駒落ちなら何手目でも 40 枚より少ないため)。
  そのため、psv などの途中の局面から始まる平手の対局は残ります。平手の初期局面から始まる対局だけにするなら `--hirate-start-only`
  (局面指定や途中から始まる対局も書きません)。書かなかった対局は、最後に手合割ごとに数を表示します。
- 圧縮ファイル (`.zip` / `.7z` / `.tar` / `.tar.gz` / `.tgz` / `.tar.bz2` / `.tar.xz`) は、展開せずにそのまま入力にできます
  (中の KIF / KIFU / KI2 / KI2U / CSA を中の順に読みます。7z は `pip install py7zr` が必要)。先頭から一度だけ展開しながら読むので、
  floodgate の年ごとの棋譜のように小さなファイルが大量にあっても、ディスクに書き出しません。棋譜でないファイルは読まずに数だけ表示します。
  フォルダの中の圧縮ファイルは読まないので、圧縮ファイルは入力に直接書くか、`D:\kifu\wdoor*.7z` のようにワイルドカードで指定します。
- floodgate 向けの選び方:
  - `--time-control 600-10F,300-10F` … 持ち時間 (棋戦名 `$EVENT:wdoor+floodgate-600-10F+…` の部分。なければファイル名から) がこれの対局だけ
  - `--since 2025-01-01` / `--until 2025-11-30` … 対局日 (`$START_TIME`。なければ棋戦名やファイル名の日時) がこの範囲の対局だけ (両端を含む)
  - `--players "EngineA*,EngineB"` / `--exclude-players "*_book,MyEngine*"` … 先手か後手の名前で選ぶ・除く (`*` と `?` が使えます。大文字と小文字は区別します)
  - 持ち時間や対局日が分からない対局は、その条件を付けたときは書きません。
  - 期間で学習用とテスト用を分けると、同じ対局が両方に入りません:

```bat
python C:\ShogiScripts\PsvTools\kifu_convert.py D:\kifu\wdoor2025.7z --to psv kifujsonl -o fg_train ^
  --drop-scores --dedup-games --min-moves 30 --hirate-only --skip-reason time_loss,illegal,perpetual_check ^
  --time-control 600-10F,300-10F --min-rate 3500 --exclude-players "*_book" --until 2025-11-30 --jobs 8
python C:\ShogiScripts\PsvTools\kifu_convert.py D:\kifu\wdoor2025.7z --to psv kifujsonl -o fg_test ^
  --drop-scores --dedup-games --min-moves 30 --hirate-only --skip-reason time_loss,illegal,perpetual_check ^
  --time-control 600-10F,300-10F --min-rate 3500 --exclude-players "*_book" --since 2025-12-01 --jobs 8
```

- `--skip-reason time_loss,illegal,perpetual_check` で、時間切れ・反則・連続王手の千日手で終わった対局を書きません。
  盤上の形勢と勝敗が合わない対局を、勝敗を教師に使う前に除くためのものです (`時間切れ,反則` のように日本語の名前でも書けます)。
  終局理由は CSA の `%TIME_UP`・`%ILLEGAL_MOVE`、floodgate の `'summary:` の行、KIF の「切れ負け」「反則負け」などから決めます。
  使える名前は `--help` を見てください。中断など勝敗が分からない対局は、もともと書きません (`--unknown-result`)。
  `--min-ply 16` のように付けると、16 手目より前の局面を psv / hcpe に書きません (pack は評価値なし、hcpe3 は候補手なしにします)。
- 棋譜のコメントの評価値を使うときは `--drop-scores` を付けずに `--skip-no-score` を付けます (評価値のない局面を書きません)。
  ShogiGUI・将棋所・floodgate の評価値は、何も付けなくても読みます (floodgate の `'** 123` は先手から見た値)。
  それ以外のソフトのコメントにある「評価値 123」は、`--comment-score black` (先手から見た値) か `mover` (指した側から見た値) を
  付けたときだけ読みます。
- 定跡の手などに `'** 0` と書くエンジンもあります。この 0 は本物の 0 と区別できないので、`--skip-no-score` だけでは評価値 0 の局面として残ります。
  `--zero-as-no-score` も付けると、先手・後手それぞれで、0 でない評価値が初めて出るまでの 0 を「評価値なし」とみなします
  (1 局を通して 0 しか出さない側は、すべて評価値なしになります)。その後に出る 0 は残します。みなした数は最後に表示します。
  psv などの教師の形式に書くときだけ働き、kifujsonl には 0 のまま書くので、JSONL から PSV にするときに付けてください。
- `--comment-score` は、向きが逆だと、最後に「評価値の符号と勝敗の向きの一致」が 50% を下回るので分かります。
- 評価値の尺度はエンジンごとに違うので、学習には、棋譜の評価値より `psv_rescore.py` で入れ直した値を勧めます。

**手持ちの棋譜を自己対局と同じように解析する** (`kifu_convert.py` → `yo_selfplay_psv.py --input-psv`)

`psv_rescore.py` は局面ごとに 1 回探索するだけですが、`yo_selfplay_psv.py --input-psv` は自己対局の代わりに棋譜の PSV を読み、
自己対局と同じく「同じ置換表のまま終局側から逆順に解析」して評価値を入れます。枝分かれ局面 (`--output-branch`)・
別の最善手の局面 (`--output-better`)・探索木の局面 (tree.psv)・`.pack`・棋譜 (JSONL) も、自己対局と同じように出せます。

```bat
rem 棋譜を対局の順のまま PSV にする (評価値は 0)
python C:\ShogiScripts\PsvTools\kifu_convert.py D:\kifu\floodgate --to psv -o games.psv --drop-scores --jobs 8

rem 棋譜の対局を解析する (--play-* は付けず、思考量は --analysis-* で指定する)
python C:\ShogiScripts\PsvTools\yo_selfplay_psv.py --input-psv games.psv --output games_ana.psv ^
  --engine teacher\YaneuraOu.exe --option EvalDir=eval --option FV_SCALE=24 --option USI_Hash=64 ^
  --threads 1 --workers 8 --analysis-depth 8 --analysis-passes 2 --score-select mean-analysis ^
  --score-rescale 499:524 --output-branch games_branch.psv --branch-result-scale 524 ^
  --kifu-out games_ana.jsonl --priority below-normal
```

- 入力は**未シャッフル**の PSV (`kifu_convert.py` の出力や `yo_selfplay_psv.py` の `--output`) にします。
  局面のつながり (レコードの局面にその指し手を指すと次のレコードの局面になるか) で 1 局ずつに分けるので、
  シャッフルした PSV は使えません (始める前に調べて止めます)。複数のファイルやワイルドカード (`games*.psv`) も指定できます。
- 書き出す局面は入力と同じで (局面・指し手・手数・勝敗は入力のまま)、評価値だけが解析の値になります。
  勝敗は棋譜の本当の勝敗です。
- 入力の評価値は既定では使いません。`kifu_convert.py` で棋譜のコメントから入れた評価値や、`psv_rescore.py` で入れた評価値も候補にするなら
  `--input-score play` (「対局時の評価値」として `--score-select` の候補に入ります。値はそのまま使い、`--score-rescale` の
  倍率は掛けません)。`--output-branch` の `--branch-max-score` は、本筋の 1 回目の解析の評価値で判定します。
- **途中で止めても続きから再開できます。** 1 局ごとに `games_ana.psv.input-progress.json` に進み具合と出力ファイルの大きさを
  保存し、同じコマンドでもう一度実行すると、途中まで書いた対局を消してから続きを解析します。`--games 10000` のように
  付けると、1 回の実行で解析する対局数を区切れます。進み具合のファイルがないのに出力ファイルに中身があると、
  同じ入力を 2 度解析しないよう止めます (追記してよければ `--input-append`)。
- workers の対局は終わった順に書くので、出力の対局の順は入力と同じとは限りません。`--kifu-out` の `game` は入力の中の対局番号です。
- 終局理由は PSV にないので推し量ります (詰み・千日手・負けた側の手番で終わった = 投了・勝った側の手番で終わった = 宣言勝ち、
  それ以外は unknown)。`.pack` の終局理由と JSONL の `reason` に使われます。

**棋譜を ShogiGUI で見る** (`kifu_convert.py --to kif`)

```bat
python C:\ShogiScripts\PsvTools\kifu_convert.py teacher.jsonl --to kif -o kif
rem → kif\game000000.kif, game000001.kif, ... ができる

rem KI2 と CSA も一緒に書く。対局者名も付ける
python C:\ShogiScripts\PsvTools\kifu_convert.py teacher.jsonl --to kif ki2 csa -o kif --black-name YaneuraOu --white-name YaneuraOu
```

- `--game 12` のように局番号を指定すると、その局だけを変換します (何回でも)。
- この JSONL (とそれを変換した棋譜) を `--to psv` で PSV に戻すと、`yo_selfplay_psv.py` が PSV に書いた局面だけになります
  (ランダムな序盤や `--skip-in-check` などで除いた局面は書きません。すべて書くなら `--all-positions`)。
- 各手に、対局時の評価値・解析値・PSV に採用した値がコメント (「**対局」「**解析 k」「*採用 … PSV値」) として入ります。
  CSA では対局時の評価値を floodgate と同じ `'** 評価値` (先手から見た値) にします。どれも読み直すと元の値に戻ります。
- KIF / KI2 / CSA は既定で cp932 (Shift_JIS) です (UTF-8 にするなら `--encoding utf-8` か `--to kifu` / `ki2u`)。
  cp932 にない文字 (絵文字など) は `?` になり、その対局の数を最後に表示します。
- 同じ局番号の対局が 2 つある JSONL (古い版で生成を再開した分) は、`game000012.kif` と `game000012_2.kif` に書き分けます。
- `.pack` や hcpe3 の中身も、同じように `--to kif` で棋譜にして確かめられます。

**評価関数の FV_SCALE を推定する** (`psv_fit_scale.py --current-fv-scale --target-scale`)

FV_SCALE が分からない (合っていない) 評価関数で少し自己対局して PSV を作り、評価値の尺度 S を測って、
S をそろえたい値 C にするための FV_SCALE を `今の FV_SCALE × S / C` で求めます。

```bat
rem FV_SCALE=16 で 1 万局ほど自己対局した unknown.psv から、S を 600 にそろえる FV_SCALE を求める
python C:\ShogiScripts\PsvTools\psv_fit_scale.py unknown.psv --sample 1000000000000 ^
  --current-fv-scale 16 --target-scale 600 --report-dir report_unknown
```

- やねうら王の評価値は FV_SCALE に反比例するので、FV_SCALE を変えると S も同じ倍率で変わります。
  ただし探索の結果も変わるので近似です。求めた FV_SCALE (近い整数) でもう一度生成して S を測り、C に近いか確かめてください。
- S の信頼区間 (既定 200 回の選び直し)、offset も当てはめた S、手数の帯ごとの S も表示します。
  信頼区間は、対局の順に並んだ (シャッフル前の) PSV で測ると正確です。
- `--report-dir` を付けると、評価値の区間ごとの表 (calibration.csv)、手数の帯ごとの表 (phase.csv)、まとめ (summary.json)、
  グラフ (calibration.png。`pip install matplotlib` が必要) を書き出します。

**開始局面ファイルを作る** (`psv_dup_stats.py --startpos-out`)

`--startpos-out` で出したファイルは、`yo_selfplay_psv.py --startpos-file` の開始局面としてそのまま使えます。

---

## よくある質問・困ったとき

**Q. `cshogi がありません` と表示される**
venv を `activate` し忘れていないか確認してください。入れていなければ [セットアップの 4](#4a-cshogi-を入れる-avx2-のある-cpu) を行ってください。

**Q. `No module named 'psvlib'` と表示される**
スクリプトと同じフォルダに `psvlib` フォルダがありません。スクリプトだけを別の場所に移したときは、`psvlib` も一緒に置いてください。

**Q. cshogi を import すると Python が何も言わずに終了する / `Illegal instruction` になる**
CPU が AVX2 に対応していない可能性があります。[4b](#4b-cshogi-を自分の-cpu-向けにビルドする-avx2-のない-cpu) の方法でビルドし直してください。
自分でビルドした cshogi なら、ビルドに使ったフォルダで `python check_build.py` を実行すると原因を調べられます。

**Q. `psv_check.py branch.psv` で「問題があります」と出る**
正常です。枝分かれの PSV は対局のつながりがないので、対局の検査には当てはまりません。`--positions-only` を付けて調べてください。
`better.psv` と `psv_rescore.py` の出力も同じです。どれも `--fix` は使わないでください。

**Q. `psv_dup_stats.py` や `psv_shuffle.py` で「ハッシュの衝突があったので…」と出る**
結果は変わりません。同じ局面をまとめるときに、念のため確実な方法でやり直しているだけです。
(2026-12-24 より前の版ではよく出て、そのたびに遅くなっていました。今の版ではまず出ません)

**Q. `*.psv` のようなワイルドカードは使える?**
コマンドプロンプトは `*` を展開しませんが、`psv_shuffle.py`・`psv_dup_stats.py`・`psv_fit_scale.py`・`psv_exclude.py` (`--exclude`) はスクリプト側で展開します。
ファイルが多いときは `dir /b /s *.psv > list.txt` で一覧を作り、`--input-list list.txt` (`psv_exclude.py` では `--exclude-list list.txt`) で渡すこともできます。

**Q. 生成中のファイルに検査やスケール推定をかけても大丈夫?**
大丈夫です。末尾の書きかけのレコードは無視されます (警告が出ますが正常です)。

**Q. スクリプトを書き換えたので、壊していないか確かめたい**
自動テストがあります。`PsvTools` のフォルダで `python -m unittest discover -s tests` を実行して、最後に `OK` と出れば大丈夫です (1〜3 分かかります)。
途中で「エンジンが異常終了しました」などと表示されるのは、わざと異常を起こしているテストです。

**Q. 「USI オプション … がありません」と出て始まらない**
`--option` の名前が間違っているか、そのエンジンにないオプションです (大文字と小文字の違いは問題ありません)。やねうら王は知らない名前を
無視して動き続けるので、`EvalDir` などの間違いに気づかないまま何日も生成しないように、始める前に止めています。

**Q. `selfplay_match.py` が「前の版の結果」「別の対局の棋譜があります」と出て止まる**
前の比較の結果や棋譜に上書きしないためです。`--kifu-dir` (と `--json`) を新しい名前にしてください。

**Q. 出力ファイルがすでにあると止まる**
上書きを防ぐためです。上書きしてよいときは `--force` を付けてください (`yo_selfplay_psv.py` の `--output` は常に追記です)。

**Q. 「ディスクの空きが足りません」と出る**
`psv_shuffle.py`・`psv_dup_stats.py`・`psv_rescore.py` は、途中で止まらないように、始める前に一時ファイル (と出力) の分の空きを確かめます。
`--tmpdir` (`psv_rescore.py` は `--tmp-dir`) や `-o` で、空きの多いドライブを指定してください。圧縮したドライブなど、足りると分かっているときは `--no-disk-check` を付けます。

**Q. どの順番でスクリプトを使えばいい?**
「対局の順に並んでいる」ことが必要なスクリプト (`psv_check.py`・`psv_split.py`・`psv_drop_maxmoves.py`・`kifu_convert.py` (psv の入力)) は、
シャッフルや `qsearch_psv` の**前**に使います。
順番は **生成 → 検査 → 最大手数の除去 (→ 分割) → (qsearch_psv) → 重複の統計 → (検証用は学習用の局面の除去) → シャッフル** です。

**Q. 生成中に PC が重い**
`yo_selfplay_psv.py` (や `psv_rescore.py`) に `--priority below-normal` を付けるか、`--workers` を減らしてください。

**Q. とても大きな PSV (数十億局面) を扱える?**
扱えます。どのスクリプトも、入力を少しずつ読むか、局面のハッシュで一時ファイルに分けてから処理するので、
メモリは入力の大きさに比例しません (80 億局面 = 320 GB で確かめた設計です。実際に試したのは数千万局面です)。

| スクリプト | メモリ | 一時ファイル・注意 |
|---|---|---|
| `psv_check.py` | 数百 MB。`--kifu` / `--fix` のときは 1 局 40 バイトほど増える | `--sample 0` (全局面の検査) はとても時間がかかる |
| `psv_drop_maxmoves.py` | 1 局 40 バイトほど (6,500 万局で約 2.6 GB) | シャッフル後のファイルには使えない (止まる) |
| `psv_dup_stats.py` | `--memory-mib` の目安まで | 入力と同じくらい。`--top 0` の一覧は `--max-rows` (既定 1,000 万) まで |
| `psv_exclude.py` | テストが `--memory-mib` に収まらなければ、組に分けて比べる | 学習用の PSV を組の数だけ読み直す |
| `psv_fit_scale.py` | `--memory-mib` まで (約 2,800 万局面を抜き出す) | `--sample` が多すぎれば、収まる数に減らす |
| `kifu_convert.py` | 入力の大きさによらず数十 MB (`--jobs N` では、その N 倍の数倍) | なし。大きな hcpe / hcpe3 / pack は `--jobs` でも並べて読めない |
| `psv_rescore.py` | 数百 MB (重複を除くときは 1 レコード 1 bit を足す) | 重複の確認で 1 レコード 16 バイト (`--no-dedup` なら なし) |
| `psv_shuffle.py` | `--memory-mib` の目安まで | 入力と同じくらい + 出力 (一時ファイルは使い終わったものから消すので、出力と同じドライブなら合わせて入力より少し多いくらい) |

- 同じ局面がとても多いとき (序盤の局面が対局の数だけ出るなど)、`psv_shuffle.py --dedup` と `psv_dup_stats.py` は
  その局面を 1 度にメモリで処理します (1 回の出現あたり約 80 バイト。6,500 万回出る局面で約 5 GB)。
- 一時ファイルは同時に 900 個までです。足りないときは、あとで一時ファイルをさらに小分けにするので、`--memory-mib` を小さくしても止まりません。
- 一時ファイルの置き場所は `--tmpdir` (`psv_rescore.py` は `--tmp-dir`) で、空きの多いドライブを指定してください。

**Q. ディスクがすぐいっぱいになる**
本番の教師データは数 GB〜十数 GB になり、シャッフルの一時ファイルや `qsearch_psv` の出力でさらに増えます。
使い終わった中間ファイル (`train_raw.psv` など) は、学習が済んだら消してかまいません。

---

## PSV の形式

1 局面 = 40 バイトの固定長レコードです (やねうら王の `PackedSfenValue` と同じ並び)。

| バイト | 内容 |
|---|---|
| 0–31 | 局面 (PackedSfen) |
| 32–33 | 評価値 (int16、手番側から見た値) |
| 34–35 | その局面で指された手 (やねうら王の Move16) |
| 36–37 | 手数 gamePly (平手の初期局面 = 1) |
| 38 | 勝敗 (手番側から見て 1 = 勝ち / 0 = 引き分け / -1 = 負け) |
| 39 | 0 (未使用) |

ファイルの大きさを 40 で割ると局面数になります。

---

## 関連プロジェクト

- [YaneuraOu](https://github.com/yaneurao/YaneuraOu) — 教師データの生成と対局に使う将棋エンジン
- [BulletOu](https://github.com/yaneurao/BulletOu) — やねうら王向けの評価関数学習ツール
- [cshogi](https://github.com/TadaoYamaoka/cshogi) — Python の将棋ライブラリ

作者の環境では、やねうら王・BulletOu・cshogi それぞれに独自のパッチを当てて使っています
(やねうら王と BulletOu の SFNN に入力を追加するパッチ、AVX2 のない CPU で cshogi を動かすパッチ)。
パッチは Psv Tools には含まれていません。

---

## ライセンス

MIT License です。リポジトリのトップにある [LICENSE](../LICENSE) を参照してください。

このスクリプト集は、Anthropic の AI アシスタント Claude と対話しながら作成しました。
