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
- 作った教師データが**壊れていないか検査**し、壊れた対局を取り除く
- **最大手数で終わった引き分け**の対局を取り除く
- **学習用と検証用に分ける** (同じ対局の局面が両方に入らないように)
- **シャッフル**・**重複局面のまとめ**
- 評価値を勝率に直すときの**係数 (スケール) を推定**する
- BulletOu の進行度学習で使う**対局単位の棋譜 (.pack)** を作る
- 2 つのエンジンを対局させて**勝率・Elo・SPRT** を出す (新しい評価関数が強くなったかの確認)
- 生成した棋譜を **ShogiGUI で読める KIF** に変換する

---

## スクリプト一覧

| スクリプト | 何をするか | cshogi |
|---|---|---|
| `yo_selfplay_psv.py` | やねうら王の自己対局 + 逆順解析で教師データ (PSV) を作る。棋譜 (JSONL)・.pack も同時に出せる | あると約 50 倍速い |
| `psv_check.py` | PSV (と棋譜 JSONL) が正常か調べ、何局分あるか数える。`--fix` で壊れた対局を取り除いたファイルを作る | 局面の検査に必要 |
| `psv_drop_maxmoves.py` | 最大手数で引き分けになった対局を取り除く (千日手は残す) | 不要 |
| `psv_split.py` | 対局の切れ目で学習用と検証用に分ける (または K 個に分ける) | 不要 |
| `psv_shuffle.py` | PSV を 1 本にまとめてシャッフルする。`--dedup` で同じ局面をまとめる。メモリより大きなファイルも扱える | 不要 |
| `psv_fit_scale.py` | 評価値と勝敗から、勝率の係数 S を推定する (BulletOu の `wrm_target_scaling` などに使う) | 不要 |
| `psv_dup_stats.py` | 同じ局面がいくつあるか数え、多い順の一覧 (TSV) や開始局面ファイルを作る | 必要 |
| `psv_to_pack.py` | シャッフル前の PSV から、対局単位の棋譜 `.pack` を作る (BulletOu の progress-train 用) | 必要 |
| `kifujsonl_to_kif.py` | 生成時の棋譜 (JSONL) を ShogiGUI 形式の KIF に変換する | 不要 |
| `selfplay_match.py` | USI エンジンどうしを対局させ、勝率・Elo・SPRT を出す。棋譜は CSA で保存 | 必要 |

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
| [やねうら王](https://github.com/yaneurao/YaneuraOu) | 教師データを作るエンジン。NNUE 版の実行ファイルと評価関数 (`eval\nn.bin`) |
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
   cshogi パッチ (`setup.py` と `src\common.hpp`) を上書きします。
   (パッチは、`setup.py` で `-march=native` を既定にして AVX2 を使わないようにし
   (AVX2 は環境変数 `CSHOGI_AVX2=1` のときだけ)、`common.hpp` を AVX2 なしでもビルドできるように直したものです)
4. コマンドプロンプトで venv を `activate` してから、展開したフォルダでビルドしてインストールします。

   ```bat
   C:\venvs\shogi_env\Scripts\activate
   cd /d C:\path\to\cshogi-master
   set PATH=C:\msys64\ucrt64\bin;%PATH%
   echo [build_ext]> setup.cfg
   echo compiler=mingw32>> setup.cfg
   pip wheel . -w dist --no-deps
   dir dist
   pip install dist\cshogi-XXXX.whl
   ```

   最後の行の `cshogi-XXXX.whl` は、`dir dist` で表示されたファイル名に置き換えてください
   (例: `cshogi-1.3.3+native-cp315-cp315-win_amd64.whl`)。

### 5. 動くか確かめる

```bat
python -c "import numpy, cshogi; print('OK')"
python C:\ShogiScripts\PsvTools\psv_check.py --help
```

`OK` とヘルプが表示されれば準備完了です。

---

## 使い方 (1 サイクルの流れ)

作業フォルダに移動してから実行します。以下のコマンドは例なので、局数やノード数は自分の PC に合わせて変えてください。

```bat
C:\venvs\shogi_env\Scripts\activate
cd /d D:\shogi\work
```

作業フォルダには、やねうら王の実行ファイル (例: `YaneuraOu.exe`) と評価関数 (`eval\nn.bin`) を置いておきます。

### 全体の流れ

```mermaid
flowchart TD
    A[yo_selfplay_psv.py<br>自己対局で教師データを作る] --> B[psv_check.py<br>壊れていないか検査]
    B --> C[psv_drop_maxmoves.py<br>最大手数の引き分けを除く]
    C --> D[psv_split.py<br>学習用と検証用に分ける]
    D --> E[psv_shuffle.py<br>学習用をシャッフル]
    D --> F[psv_fit_scale.py<br>勝率の係数 S を推定]
    C --> G[psv_to_pack.py<br>進行度学習用の .pack]
    E --> H[BulletOu で学習]
    F --> H
    G --> H
    H --> I[selfplay_match.py<br>新旧の評価関数を対局させる]
    I -->|強くなっていたら新しい評価関数で| A
```

### ステップ 1: 教師データを作る (`yo_selfplay_psv.py`)

やねうら王どうしで対局させ、終局後に局面を解析し直して PSV に書き出します。

```bat
python C:\ShogiScripts\PsvTools\yo_selfplay_psv.py ^
  --engine YaneuraOu.exe ^
  --option USI_Hash=256 ^
  --output teacher.psv ^
  --kifu-out teacher.jsonl ^
  --games 1000 ^
  --workers 2 --threads 4 ^
  --play-nodes 10000 ^
  --priority below-normal
```

| オプション | 意味 |
|---|---|
| `--engine` | やねうら王の実行ファイル |
| `--option 名前=値` | やねうら王に渡す USI オプション (何個でも指定可) |
| `--output` | 出力する PSV (**追記**されます) |
| `--kifu-out` | 棋譜と評価値を JSONL で保存 (検査や KIF 変換に使うので付けておくのがおすすめ) |
| `--games` | 今回指す対局数 |
| `--workers` / `--threads` | 同時に指す対局数 / 1 エンジンあたりのスレッド数。`workers × threads` を CPU のスレッド数くらいにする |
| `--play-nodes` | 1 手あたりのノード数 (`--play-time` で時間、`--play-depth` で深さも指定できる) |
| `--priority below-normal` | 生成中も PC の他の作業が重くなりにくい |

- **止めたいとき**は `Ctrl+C` を 1 回押すと、対局中の局が終わってから止まります (もう一度押すとすぐ止まります)。
- 出力は追記なので、**同じコマンドをもう一度実行すれば続きから増やせます**。
- 他にも、開始局面ファイル (`--startpos-file`)、序盤のランダム手 (`--random-opening-ply`)、
  解析の回数 (`--analysis-passes`)、評価値の選び方 (`--score-select`)、.pack の同時出力 (`--pack-out`) などがあります。
  `--help` で確認してください。

### ステップ 2: 壊れていないか調べる (`psv_check.py`)

```bat
python C:\ShogiScripts\PsvTools\psv_check.py teacher.psv --kifu teacher.jsonl
```

局数・局面数と、見つかった問題が表示されます。問題がなければ終了コード 0 です。
問題があったときは `--fix` を付けると、問題のある対局を取り除いたファイルを**別名で**作ります
(元のファイルは書き換えません)。

```bat
python C:\ShogiScripts\PsvTools\psv_check.py teacher.psv --kifu teacher.jsonl --fix
rem → teacher.fixed.psv と teacher.fixed.jsonl ができる
```

> 既定では 20 万局面を抜き出して検査します。全局面を調べるなら `--sample 0` (時間がかかります)。

### ステップ 3: 最大手数の引き分けを取り除く (`psv_drop_maxmoves.py`)

決着がつかず最大手数 (既定 320 手) で終わった対局は、勝敗の情報が役に立たないので取り除きます。
**シャッフルや分割より前に**行います。

```bat
python C:\ShogiScripts\PsvTools\psv_drop_maxmoves.py teacher.psv -o teacher_nomax.psv ^
  --kifu teacher.jsonl --kifu-out teacher_nomax.jsonl
```

### ステップ 4: 学習用と検証用に分ける (`psv_split.py`)

対局の切れ目で分けるので、同じ対局の局面が学習用と検証用の両方に入ることはありません。
**シャッフルする前に**分けてください。

```bat
python C:\ShogiScripts\PsvTools\psv_split.py teacher_nomax.psv --tail 1048576 --train train_raw.psv --test test.psv
```

`--tail 1048576` は「末尾の約 100 万局面を検証用にする」という意味です。

### ステップ 5: シャッフルする (`psv_shuffle.py`)

```bat
python C:\ShogiScripts\PsvTools\psv_shuffle.py train_raw.psv -o train.psv --seed 1
```

- 複数のファイルをまとめることもできます (`a.psv b.psv` や `*.psv`)。
- `--dedup` を付けると、同じ局面を 1 つにまとめます (まとめ方は `--dedup-mode` で選べます)。
- ファイルがメモリより大きくても、一時ファイルを使って処理します。
  **入力の約 2 倍の空きディスク容量**が必要です。

> BulletOu は学習時にもシャッフルしますが、重複をまとめたいときや、全体をしっかり混ぜたいときに使います。

### ステップ 6: 勝率の係数 S を推定する (`psv_fit_scale.py`)

評価値を勝率に直す式 `勝率 = 1 / (1 + exp(-評価値 / S))` の S を、データから推定します。

```bat
python C:\ShogiScripts\PsvTools\psv_fit_scale.py teacher_nomax.psv
```

表示された S は、BulletOu の `wrm_target_scaling` (教師側) などに使います。
どのオプションに使うかは、スクリプト冒頭の説明 (`--help`) にまとめてあります。

### ステップ 7 (必要なら): 進行度学習用の .pack を作る (`psv_to_pack.py`)

BulletOu の progress-train (進行度 `progress.bin` の学習) には、対局単位の棋譜が必要です。
**シャッフル前の** PSV から作ります。

```bat
python C:\ShogiScripts\PsvTools\psv_to_pack.py teacher_nomax.psv -o teacher_nomax.pack
```

(`yo_selfplay_psv.py` に `--pack-out` を付けて、生成と同時に作ることもできます)

### ステップ 8: BulletOu で学習する

作った `train.psv` (学習用) と `test.psv` (検証用) を使って、BulletOu で評価関数を学習します。
学習の方法は [BulletOu の README](https://github.com/yaneurao/BulletOu) を参照してください。

### ステップ 9: 強くなったか確かめる (`selfplay_match.py`)

新しい評価関数のやねうら王と、前の評価関数のやねうら王を対局させます。
エンジンごとにフォルダを分け、それぞれの `eval\nn.bin` を置いておくのが簡単です。

```bat
python C:\ShogiScripts\PsvTools\selfplay_match.py ^
  --engine1 new\YaneuraOu.exe --engine2 old\YaneuraOu.exe ^
  --option Threads=1 --option USI_Hash=256 ^
  --games 400 --concurrency 4 --nodes 100000 ^
  --sprt 0,10 --kifu-dir match_kifu --json match.json
```

- 成績は **engine1 から見た値**です (勝率・Elo と 95% 信頼区間・LOS)。
- 開始局面ファイル (`--openings`) の各局面を、先後を入れ替えて 2 局ずつ指します。
- `--sprt 0,10` を付けると、「強くなった/なっていない」がはっきりした時点で打ち切ります。

強くなっていたら、新しい評価関数でステップ 1 に戻ります。これで 1 サイクルです。

### その他の便利なスクリプト

**棋譜を ShogiGUI で見る** (`kifujsonl_to_kif.py`)

```bat
python C:\ShogiScripts\PsvTools\kifujsonl_to_kif.py teacher.jsonl -o kif
rem → kif\game000000.kif, game000001.kif, ... ができる
```

`--game 12` のように局番号を指定すると、その局だけを変換します。
各手の対局時の評価値・解析値がコメントとして入ります。

**重複局面を調べる** (`psv_dup_stats.py`)

```bat
python C:\ShogiScripts\PsvTools\psv_dup_stats.py teacher.psv --out dup.tsv --top 100
```

同じ局面が多い順に一覧 (Excel で開ける TSV) を出します。
`--startpos-out` で出したファイルは、`yo_selfplay_psv.py --startpos-file` の開始局面としてそのまま使えます。

---

## よくある質問・困ったとき

**Q. `cshogi がありません` と表示される**
venv を `activate` し忘れていないか確認してください。入れていなければ [セットアップの 4](#4a-cshogi-を入れる-avx2-のある-cpu) を行ってください。

**Q. cshogi を import すると Python が何も言わずに終了する / `Illegal instruction` になる**
CPU が AVX2 に対応していない可能性があります。[4b](#4b-cshogi-を自分の-cpu-向けにビルドする-avx2-のない-cpu) の方法でビルドし直してください。

**Q. `*.psv` のようなワイルドカードは使える?**
コマンドプロンプトは `*` を展開しませんが、`psv_shuffle.py`・`psv_dup_stats.py`・`psv_fit_scale.py` はスクリプト側で展開します。
ファイルが多いときは `dir /b /s *.psv > list.txt` で一覧を作り、`--input-list list.txt` で渡すこともできます。

**Q. 生成中のファイルに検査やスケール推定をかけても大丈夫?**
大丈夫です。末尾の書きかけのレコードは無視されます (警告が出ますが正常です)。

**Q. 出力ファイルがすでにあると止まる**
上書きを防ぐためです。上書きしてよいときは `--force` を付けてください (`yo_selfplay_psv.py` の `--output` は常に追記です)。

**Q. シャッフル済みの PSV に `psv_split.py` や `psv_drop_maxmoves.py` を使ってもいい?**
使えません。これらは「同じ対局の局面が並んでいる」ことを前提にしています。
順番は **生成 → 検査 → 最大手数の除去 → 分割 → シャッフル** です。

**Q. 生成中に PC が重い**
`yo_selfplay_psv.py` に `--priority below-normal` を付けるか、`--workers` を減らしてください。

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
