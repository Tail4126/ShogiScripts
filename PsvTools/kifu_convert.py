#!/usr/bin/env python3
"""棋譜・教師データの形式を相互に変換する。

読める形式 / 書ける形式 (どれからどれへも変換できる)
  kif   KIF (cp932。ShogiGUI・将棋所・Kifu for Windows などの形式)   拡張子 .kif
  kifu  KIF の UTF-8 版                                                 拡張子 .kifu
  ki2   KI2 (移動元を書かず、必要なときだけ右・左・直・上・引・寄・打で区別する形式。cp932)  .ki2
  ki2u  KI2 の UTF-8 版                                                 拡張子 .ki2u
  csa   CSA (V2 / V2.1 / V2.2 / V3.0 を読み、V2.2 で書く)                 拡張子 .csa
  sfen  1 行に 1 局の「position startpos moves 7g7f 3c3d ...」          拡張子 .sfen / .usi / .txt
        (読むときは「position」を省いた行・「sfen <局面> moves ...」・局面だけの行も読む)
  psv   やねうら王の PackedSfenValue (40 バイト/局面)                    拡張子 .psv / .bin
  hcpe  Apery / dlshogi の HuffmanCodedPosAndEval (38 バイト/局面)       拡張子 .hcpe
  hcpe3 dlshogi の対局単位の形式 (開始局面 + 指し手ごとの評価値と候補手)  拡張子 .hcpe3
  pack  対局単位の .pack (yo_selfplay_psv.py の --pack-out、BulletOu の progress-train が読む形式)  .pack
  kifujsonl  yo_selfplay_psv.py の --kifu-out・本スクリプトの JSONL (1 行に 1 局。旧 kifu_to_psv.py の JSONL も読む)  .jsonl

旧 kifu_to_psv.py・kifujsonl_to_kif.py・psv_to_pack.py の役目もすべてこのスクリプトが受け持つ
(用途ごとのコマンドの例は --help の最後)。

使い方
  kifu_convert.py games.psv --to kif -o kif_dir            (1 局 1 ファイルで kif_dir に書く)
  kifu_convert.py D:\\kifu\\floodgate --to psv hcpe3 -o out  (out\\games.psv と out\\games.hcpe3)
  kifu_convert.py a.hcpe3 --to pack -o a.pack              (1 ファイルの形式を 1 つだけなら -o はそのファイル)
  kifu_convert.py teacher.jsonl --to kif csa -o kif_dir --game 12 --game 15
  - 入力の一覧をファイルで渡すこともできる (--input-list。1 行に 1 つ、# から後ろは無視)。
  - 入力はファイル・フォルダ (中の対応する拡張子のファイルをすべて。サブフォルダも)・ワイルドカード。
    形式は拡張子で決める (--from で指定もできる)。ファイルの順は名前の順。
  - 圧縮ファイル (.zip / .7z / .tar / .tar.gz / .tgz / .tar.bz2 / .tar.xz) は展開せずに、中の KIF / KIFU / KI2 / KI2U / CSA を
    中の順に読む (floodgate の年ごとの棋譜など。7z は pip install py7zr が必要)。圧縮ファイルは先頭から一度だけ展開しながら
    読むので、ファイルが大量でもディスクに書き出さない。表示や JSONL の source は「圧縮ファイル::中のファイル」。
    フォルダの中の圧縮ファイルは読まない (圧縮ファイルは入力に直接書くか、ワイルドカードで)。
  - kif / kifu / ki2 / ki2u / csa は 1 局 1 ファイル。入力が 1 局だけの棋譜ファイルなら同じ名前
    (game.csa → game.kif)、1 ファイルに何局もあるなら「名前_2」「名前_3」…、それ以外の入力は game000001 から
    (kifujsonl の入力は JSONL の局番号)。同じ名前のファイルがあれば書かない (--force で上書き)。
  - sfen / psv / hcpe / hcpe3 / pack / kifujsonl は、すべての対局を 1 ファイルに書く
    (-o がフォルダなら その中の games.<拡張子>。名前は --stem で変えられる)。
    書き終わるまでは「.tmp」の名前で書き、うまく終わったときだけ本来の名前にする。
  - psv と kifujsonl を一緒に書くと、JSONL の各局面の "written" が psv に書いた局面と一致する
    (psv_check.py --kifu で照らし合わせられる)。psv に書かない対局は JSONL にも書かない。

選ぶ・削る (--help の「選び方」)
  --dedup-games       同じ指し手の対局を 1 局だけにする (既定はすべて書く)
  --min-moves N       N 手未満の対局を書かない
  --hirate-only       平手の対局だけ書く (駒落ちと、駒が 40 枚そろっていない局面から始まる対局を書かない。
                      駒の数で決めるので、psv などの途中の局面から始まる平手の対局は残る)
  --hirate-start-only 平手の初期局面から始まる対局だけ書く (局面指定・途中から始まる対局も書かない)
  --time-control T,.. floodgate の持ち時間 (棋戦名の「floodgate-600-10F」の「600-10F」) がこれの対局だけ書く
  --since / --until   対局日 (開始日時。なければ棋戦名やファイル名の日時) がこの範囲の対局だけ書く (両端を含む)
  --players P,...     先手か後手の名前がこれに合う対局だけ書く (* と ? が使える)
  --exclude-players P,...  先手か後手の名前がこれに合う対局は書かない
  --skip-reason R,... この終局理由の対局を書かない (例: time_loss,illegal,perpetual_check = 時間切れ・反則・
                      連続王手の千日手。盤上の形勢と勝敗が合わない対局を除く)
  --min-rate R        CSA の black_rate / white_rate (floodgate) が両方 R 以上の対局だけ書く
  --min-ply N         教師の形式に書く局面を N 手目から (既定 1 = 開始局面から。hcpe3 は候補手なし、pack は評価値なしにする)
  --skip-no-score     評価値のない局面を psv / hcpe に書かない
  --drop-scores       評価値を読まない (旧 kifu_to_psv.py の既定と同じく、評価値 0 の教師になる)
  --broken drop|split 局面のつながらない psv / hcpe の対局 (局面の抜け・途中の開始局面・勝敗の食い違い・
                      非合法手) を書かない (drop。既定。旧 psv_to_pack.py と同じ) か、つながる所で分けて書く (split)

速さ
  --jobs N            N 個のプロセスで読み書きする (棋譜はファイルごと、psv は --chunk レコードごとに対局の切れ目で分ける)。
                      出力は --jobs 1 と同じになる。

psv / hcpe の対局の区切り
  シャッフルしていない (対局の順に局面が並んだ) ファイルを前提にする。レコードの局面にそのレコードの指し手を指した
  局面が次のレコードの局面と同じ (psv はさらに gamePly が 1 増える) なら同じ対局、そうでなければ次の対局とみなす。
  シャッフルしたファイルは 1 局 1 局面ばかりになるので、始めに調べて止める。

形式ごとに持てる情報 (書けない情報は消え、足りない情報は下のように補う。変換の最後に「変わった情報」として数を表示する)
                    区切り 開始局面 勝敗 終局理由 評価値 手数 対局者名 ヘッダ 消費時間 コメント
  kif / kifu          ○      ○      ○     ○       ○*1   ○     ○       ○      ○        ○
  ki2 / ki2u          ○      ○      ○     ○       ○*1   ○     ○       ○      ×        ○
  csa                 ○      ○      ○     ○       ○*2   ×*3   ○       ○*4    ○(秒)    ○
  sfen                ○      ○      ×     ×       ×     ○     ×       ×      ×        ×
  psv                 推定*5 ○      ○     推定*6  ○     ○     ×       ×      ×        ×
  hcpe                推定*5 ○      ○     推定*6  ○     ×     ×       ×      ×        ×
  hcpe3               ○      ○      ○     一部*7  ○     ×     ×       ×      ×        ×  (候補手と訪問回数 ○)
  pack                ○      ○      ○     ○       ○     ○     ×       ×      ×        ×
  kifujsonl           ○      ○      ○     ○       ○     ○     ○       ○      ○(ミリ秒) ○  (yo_selfplay の解析値 ○)
  *1 ShogiGUI と同じ「**対局 候補1 時間 00:01.0 深さ 17/33 ノード数 … 評価値 2↓ 読み筋 ▲２六歩(27) …」(指した手の
     探索) と「**解析 0 ○ 候補1 … 評価値 14 読み筋 △８四歩(83) …」(指した後の局面の解析) の行。評価値は先手から見た値。
     ShogiGUI の棋譜は深さ・ノード数・時間・読み筋・一致の印 (○)・「**Engines」の行まで読んで書き戻すので、
     ShogiGUI の KIF / KIFU / KI2 を同じ形式に変換すると元のファイルとバイト単位で同じになる。
     局面の評価値しかない対局 (psv などから) は「**解析 0  候補1 時間 00:00.0 深さ 0 ノード数 0 評価値 123 読み筋 」の行。
     yo_selfplay_psv.py の JSONL の解析値 (対局時・解析ごと・採用) があれば、「**対局」「**解析 k」「*採用 … PSV値」の行に
     し、読み直すと元の値に戻る (旧 kifujsonl_to_kif.py と同じ書き方)。
  *2 floodgate と同じ「'** 123 -3334FU +2625FU …」(指した側の探索の評価値 (先手から見た値) と、次の手からの読み筋)。
     ShogiGUI の解析は「'*解析 0 ○ 候補1 … 評価値 14 読み筋 -8384FU …」(読み筋は CSA の表記) の行にする。
     対局時の評価値も解析もない対局 (psv などから) は、局面の評価値を「'**」で書く。
  *3 CSA には手数の欄がない (局面図から始まる対局は 1 手目から数える)。
  *4 開始日時・終了日時・棋戦・場所・持ち時間・戦型は $START_TIME・$END_TIME・$EVENT・$SITE・$TIME_LIMIT・$OPENING に、
     それ以外 (表題など) はコメント行「'表題：…」にして、読むときに戻す。
  *5 上の「対局の区切り」。*6 PSV / hcpe には終局理由がないので、最後の局面から推し量る
     (詰み / 千日手 / 負けた側の手番で終わった = 投了 / 勝った側の手番で終わった = 宣言勝ち / それ以外は不明)。
  *7 hcpe3 は千日手・入玉宣言・最大手数の印だけを持つ (それ以外は *6 と同じく推し量る)。
  - 評価値のない局面は、psv / hcpe / hcpe3 には 0、pack には「評価値なし」(32002。BulletOu の score_drop_abs で除かれる値)
    を書く (--skip-no-score なら psv / hcpe には書かない)。評価値は数値をそのまま運ぶ
    (やねうら王・dlshogi・ShogiGUI の解析などで尺度が違っても換算しない)。
  - 勝敗の分からない対局 (sfen の入力、中断した棋譜) は、勝敗の欄がある教師の形式 (psv / hcpe / hcpe3 / pack) には
    既定では書かない (--unknown-result draw で引き分けとして書く)。棋譜の形式には「中断」として書く。
  - psv / hcpe の最後の局面 (指し手のない局面。yo_selfplay_psv.py の投了の局面など) は、psv と kifujsonl にだけ書く。
  - hcpe3 に候補手のない対局 (棋譜からの変換) を書くときは、指した手 1 つ (訪問回数 1) を候補手にする
    (dlshogi は候補手のない局面を学習に使わないため)。
  - 読める棋譜の評価値と読み筋 (--drop-scores で読まない):
      ShogiGUI   「**対局」(指した手の探索の値)・「**解析」(局面の解析の値)。評価値は先手から見た値
      将棋所     指し手の後のコメントの 1 行目「46++」「-11」「+Mate:23」(指した側から見た値。++ は下限値、-- は上限値
                 として読む) と 2 行目の読み筋「▲２六歩(27)△３四歩(33)…」(KIF・KI2・CSA のどれでも)
      floodgate  「'** 24 -3334FU …」(指した側の探索の値。先手から見た値。読み筋は次の手から)
    指した手の探索の値は「対局時の評価値」として持ち、psv / hcpe / hcpe3 / pack に書くときは、局面の評価値 (ShogiGUI の
    解析など) がない局面に限り、指した後の局面の評価値として使う。
  - 他のソフトの KIF / KI2 のコメントにある「評価値 123」は、--comment-score black|mover を付けたときだけ評価値として読む
    (コメントとしてはいつも残す)。
  - 読んだ対局の終局の表記 (「まで…先手の勝ち」・%TORYO など) と、最後の局面から分かる勝敗が食い違う対局は、
    最後に「勝敗の食い違い」として数と例を表示する。
  - 最後の局面が詰んでいれば、終局理由を「詰み」とする (ShogiGUI・将棋所・floodgate は詰まされた側の「投了」・%TORYO と
    書くので、どの形式から読んでも同じになるように)。勝敗の書いていない棋譜 (sfen など) でも、詰んでいれば詰まされた側の
    負けとする。書くときは ShogiGUI・floodgate と同じく、詰みも「投了」・%TORYO (summary は toryo) と書く。
  - sfen の最後の「resign」「win」「draw」(ShogiGUI の sfen) は終局として読む。
  - 書く形: KIF / KI2 は ShogiGUI と同じ (CRLF。KIFU / KI2U は BOM と「#KIF version=2.0 encoding=UTF-8」の行から始める。
    KI2 の平手は手合割の行を書かない。KI2 の「同」は「同　歩」「同銀引」「同成桂」のように書く。「不成」は書かない)。
    CSA は floodgate と同じ (V2、LF、平手でも P1〜P9、指し手ごとに T の行、終局の局面のコメント、
    「'summary:…」、終了日時は最後に「'$END_TIME:」)。%ILLEGAL_MOVE は CSA の規格どおり手番側の負けとして読み書きする。
  - KIF / KI2 の変化 (分岐) は本譜だけを読む。
  - 「( 0:00/00:00:00)」だけの KIF の消費時間は、消費時間なしとして読む (消費時間のない対局を KIF に書くとこうなるため)。
  - psv / hcpe / hcpe3 の評価値がすべて 0 の対局 (旧 kifu_to_psv.py・--drop-scores で作ったもの) は、評価値なしとして読む
    (psv の評価値を付けるには psv_rescore.py)。
  - 対局者名がなければ空にする (--black-name / --white-name で補える)。

必要なもの: Python 3.15 (3.10 以降なら動く), ``pip install numpy cshogi`` (AVX2 のない CPU では cshogi パッチ版)
"""

from __future__ import annotations

import argparse
import collections
import fnmatch
import glob
import hashlib
import io
import itertools
import json
import logging
import queue
import re
import struct
import sys
import tarfile
import threading
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Iterator

import numpy as np

try:
    import cshogi
except ImportError:  # main で知らせる
    cshogi = None

log = logging.getLogger("kifu_convert")

# ---------------------------------------------------------------------------
# 定数
# ---------------------------------------------------------------------------

BLACK, WHITE = 0, 1
STARTPOS = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1"
VALUE_MATE = 32000
VALUE_MATE_IN_MAX_PLY = VALUE_MATE - 246  # やねうら王の MAX_PLY = 246
PACK_NO_SCORE = 32002  # やねうら王の VALUE_NONE (.pack の「評価値なし」)

PSV_STRUCT = struct.Struct("<32shHHbB")  # sfen score move gamePly game_result padding
HCPE_STRUCT = struct.Struct("<32shHbB")  # hcp eval bestMove16 gameResult dummy
HCPE3_HEAD = struct.Struct("<32sHBB")  # hcp moveNum result opponent
HCPE3_MOVE = struct.Struct("<HhH")  # selectedMove16 eval candidateNum
HCPE3_CAND = struct.Struct("<HH")  # move16 visitNum
HCPE3_SENNICHITE, HCPE3_NYUGYOKU, HCPE3_MAXMOVE = 4, 8, 16

PACK_REASON = {"mate": 1, "resign": 2, "declaration": 3, "repetition": 4, "perpetual_check": 5,
               "max_moves": 6, "time_loss": 7}
PACK_REASON_NAME = {v: k for k, v in PACK_REASON.items()}

# 形式 → (拡張子, 文字コード (None なら --encoding), 1 局 1 ファイルか)
FORMATS = {
    "kif": (".kif", None, True), "kifu": (".kifu", "utf-8-sig", True), "ki2": (".ki2", None, True),
    "ki2u": (".ki2u", "utf-8-sig", True), "csa": (".csa", None, True), "sfen": (".sfen", "utf-8", False),
    "psv": (".psv", None, False), "hcpe": (".hcpe", None, False), "hcpe3": (".hcpe3", None, False),
    "pack": (".pack", None, False), "kifujsonl": (".jsonl", "utf-8", False),
}
EXT_FORMAT = {".kif": "kif", ".kifu": "kifu", ".ki2": "ki2", ".ki2u": "ki2u", ".csa": "csa", ".sfen": "sfen",
              ".usi": "sfen", ".txt": "sfen", ".psv": "psv", ".bin": "psv", ".hcpe": "hcpe", ".hcpe3": "hcpe3",
              ".pack": "pack", ".jsonl": "kifujsonl"}
KIFU_TEXT = ("kif", "kifu", "ki2", "ki2u", "csa")
TEACHER = ("psv", "hcpe", "hcpe3", "pack")  # 勝敗の欄がある教師の形式

# 終局理由 (yo_selfplay_psv.py / kifu_to_psv.py と同じ名前)
REASON_JA = {"resign": "投了", "mate": "詰み", "time_loss": "時間切れ", "illegal": "反則", "declaration": "入玉宣言",
             "repetition": "千日手", "perpetual_check": "連続王手の千日手", "jishogi": "持将棋", "max_moves": "最大手数",
             "draw": "引き分け", "abort": "中断", "unknown": "不明"}

REASON_OF_NAME = {**{k: k for k in REASON_JA}, **{v: k for k, v in REASON_JA.items()}}  # --skip-reason の名前 → 終局理由


def parse_reasons(text: str) -> set[str]:
    """--skip-reason の「time_loss,illegal」「時間切れ,反則」などを終局理由の集合にする。"""
    out = set()
    for w in re.split(r"[,、\s]+", text.strip()):
        if not w:
            continue
        if w not in REASON_OF_NAME:
            raise SystemExit(f"--skip-reason の {w} が分かりません。使えるもの: "
                             + ", ".join(f"{k} ({v})" for k, v in REASON_JA.items()))
        out.add(REASON_OF_NAME[w])
    return out


HANDICAP_SFENS = {
    "平手": STARTPOS,
    "香落ち": "lnsgkgsn1/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",
    "右香落ち": "1nsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",
    "角落ち": "lnsgkgsnl/1r7/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",
    "飛車落ち": "lnsgkgsnl/7b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",
    "飛香落ち": "lnsgkgsn1/7b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",
    "二枚落ち": "lnsgkgsnl/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",
    "三枚落ち": "lnsgkgsn1/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",
    "四枚落ち": "1nsgkgsn1/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",
    "五枚落ち": "2sgkgsn1/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",
    "左五枚落ち": "1nsgkgs2/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",
    "六枚落ち": "2sgkgs2/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",
    "左七枚落ち": "2sgkg3/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",
    "右七枚落ち": "3gkgs2/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",
    "八枚落ち": "3gkg3/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",
    "十枚落ち": "4k4/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1",
}
HANDICAP_OF = {v.rsplit(" ", 1)[0]: k for k, v in HANDICAP_SFENS.items()}  # 手数を除いた SFEN → 手合割


RE_FG_TIME = re.compile(r"floodgate-(\d+-\d+F?)(?:\+|$)")
RE_DATE = re.compile(r"(\d{4})[/-](\d{1,2})[/-](\d{1,2})")
RE_STAMP = re.compile(r"(?<!\d)(20\d{2})(\d{2})(\d{2})\d{6}(?!\d)")


def game_time_control(g: KGame) -> str | None:
    """floodgate の持ち時間 (「300-10F」など)。棋戦名 ($EVENT:wdoor+floodgate-300-10F+…) か、なければファイル名から。"""
    for k, v in g.headers:
        if k == "棋戦" and (m := RE_FG_TIME.search(v)):
            return m.group(1)
    m = RE_FG_TIME.search(Path(g.source.split("::")[-1]).stem.replace("_", "+"))
    return m.group(1) if m else None


def game_date(g: KGame) -> str | None:
    """対局日 (「2026-12-17」)。開始日時 ($START_TIME)・対局日、なければ棋戦名やファイル名の 14 けたの日時から。"""
    for k, v in g.headers:
        if k in ("開始日時", "対局日") and (m := RE_DATE.search(v)):
            return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    for text in [v for k, v in g.headers if k == "棋戦"] + [g.source]:
        if (m := RE_STAMP.search(text)):
            return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return None


def parse_day(text: str | None, opt: str) -> str | None:
    """--since / --until の「2025-01-01」「2025/1/1」「20250101」を「2025-01-01」にする。"""
    if not text:
        return None
    m = RE_DATE.fullmatch(text.strip()) or re.fullmatch(r"(\d{4})(\d{2})(\d{2})", text.strip())
    if not m:
        raise SystemExit(f"{opt} の日付 {text} が読めません (2025-01-01 のように書いてください)")
    return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"


def split_list(text: str | None) -> list[str]:
    return [w for w in re.split(r"[,、\s]+", text.strip()) if w] if text else []


def start_kind(sfen: str) -> str:
    """開始局面の種類 (--hirate-only / --hirate-start-only)。
    "hirate" (平手の初期局面)、"handicap:<手合割>" (駒落ちの初期局面)、"pieces" (盤と持ち駒の駒が 40 枚でない局面:
    駒落ちの途中の局面・詰将棋など)、"start" (駒は 40 枚あるが平手の初期局面でない局面: 局面指定・途中から始まる対局)。
    ふつうの対局では取った駒は持ち駒になるので、平手なら何手目でも駒は 40 枚、駒落ちなら何手目でも 40 枚より少ない。"""
    base = sfen.rsplit(" ", 1)[0]
    name = HANDICAP_OF.get(base)
    if name == "平手":
        return "hirate"
    if name is not None:
        return "handicap:" + name
    board, _, hand = (sfen.split() + ["", "", ""])[:3]
    n = sum(1 for c in board if c.isalpha())
    num = ""
    for c in "" if hand == "-" else hand:
        if c.isdigit():
            num += c
        else:
            n += int(num or 1)
            num = ""
    return "start" if n == 40 else "pieces"

# KIF のヘッダ ↔ CSA の $ の項目
KIF_TO_CSA = {"開始日時": "$START_TIME", "終了日時": "$END_TIME", "棋戦": "$EVENT", "場所": "$SITE",
              "持ち時間": "$TIME_LIMIT", "戦型": "$OPENING"}
CSA_TO_KIF = {v[1:]: k for k, v in KIF_TO_CSA.items()}
CSA_TO_KIF["TIME"] = "持ち時間"  # CSA V3.0
KIF_HEADER_KEYS = ("開始日時", "終了日時", "対局日", "棋戦", "手合割", "先手", "後手", "下手", "上手", "場所",
                   "持ち時間", "消費時間", "戦型", "表題", "作者", "発表誌", "備考", "先手省略名", "後手省略名",
                   "先手の持駒", "後手の持駒", "下手の持駒", "上手の持駒", "棋譜作成者", "掲載", "記録係", "観戦記",
                   "解説", "秒読み", "仕掛け", "図", "手数")

# ---------------------------------------------------------------------------
# 1 局 (共通の形)
# ---------------------------------------------------------------------------


class KifuError(Exception):
    pass


@dataclass
class KGame:
    """1 局。局面の番号 k は「開始局面から k 手指した局面」(0 が開始局面、len(moves) が最後の局面)。"""

    source: str  # どこから読んだか (表示用。ファイル名#何局目)
    sfen: str = STARTPOS  # 開始局面 (最後の欄が開始局面の手数)
    moves: list[str] = field(default_factory=list)  # USI の指し手
    result: str = "unknown"  # "black" / "white" / "draw" / "unknown"
    reason: str = "unknown"
    reason_guessed: bool = False  # 終局理由を推し量った (psv / hcpe / hcpe3)
    scores: dict[int, int] = field(default_factory=dict)  # 局面 k の評価値 (局面 k の手番側から見た値)
    times: dict[int, int] = field(default_factory=dict)  # k 手目 (局面 k で指した手。k = len(moves) は終局の行) の消費時間 ms
    comments: dict[int, list[str]] = field(default_factory=dict)  # 局面 k のコメント (k 手目の後。0 は最初の手の前)
    end_comments: list[str] = field(default_factory=list)  # 終局の行の後のコメント
    names: list[str] = field(default_factory=lambda: ["", ""])  # 先手・後手の名前
    headers: list[tuple[str, str]] = field(default_factory=list)  # 対局の情報 (先手・後手・手合割を除く)
    extra: dict[int, dict] = field(default_factory=dict)  # 局面 k の yo_selfplay の解析値 (play / analyses / from / written)
    candidates: dict[int, list[tuple[str, int]]] = field(default_factory=dict)  # 局面 k の hcpe3 の候補手と訪問回数
    final_record: bool = False  # 最後の局面の PSV レコード (指し手 0) があった (psv の入力)
    opponent: int = 0  # hcpe3 の opponent
    game_no: int | None = None  # JSONL の局番号
    error: str | None = None  # 途中で読めなくなった指し手 (その手の前までを使う)
    rates: list[float | None] = field(default_factory=lambda: [None, None])  # floodgate のレーティング (CSA)
    conflict: bool = False  # 結果の行 (まで…) と終局の指し手の勝敗が食い違った (終局の指し手を使った)
    broken: str | None = None  # psv / hcpe で、壊れた対局の一部 (局面の抜け・非合法手・勝敗の食い違い)
    engines: list[tuple[int, str]] = field(default_factory=list)  # ShogiGUI の「**Engines 0 名前」(解析のエンジン)
    pre_comments: list[str] = field(default_factory=list)  # CSA の局面より前のコメント (floodgate の 'Max_Moves など)

    @property
    def start_ply(self) -> int:
        return int(self.sfen.split()[3])

    @property
    def winner(self) -> int | None:
        return {"black": BLACK, "white": WHITE}.get(self.result)

    def position_cmd(self, explicit_sfen: bool = False) -> str:
        base = "startpos" if (self.sfen == STARTPOS and not explicit_sfen) else f"sfen {self.sfen}"
        return f"position {base}" + (" moves " + " ".join(self.moves) if self.moves else "")

    def result_for(self, turn: int) -> int:
        """手番 turn から見た勝敗 (1 / 0 / -1)。"""
        w = self.winner
        return 0 if w is None else (1 if w == turn else -1)


def set_result(g: KGame, winner: int | None, reason: str, draw: bool = False) -> None:
    g.reason = reason
    if winner is not None:
        g.result = "black" if winner == BLACK else "white"
    else:
        g.result = "draw" if draw else "unknown"


def guess_reason(g: KGame, board, moved: bool) -> None:
    """PSV などの終局理由を推し量る。board は、moved なら最後の手を指した後の局面、そうでなければ最後の記録の局面。"""
    g.reason_guessed = True
    w = g.winner
    if moved and board.is_game_over():
        g.reason = "mate"
    elif w is None:
        g.reason = "repetition" if moved and board.is_draw() == cshogi.REPETITION_DRAW else "unknown"
    elif w != board.turn:
        g.reason = "resign"
    else:
        g.reason = "declaration"


# ---------------------------------------------------------------------------
# 変わった情報の集計 (変換の最後に表示する)
# ---------------------------------------------------------------------------

NOTE_TEXT = {
    # 読むとき
    "in_archive_other": "圧縮ファイルの中の、棋譜 (KIF / KIFU / KI2 / KI2U / CSA) でないファイル (読まなかった)",
    "in_split": "局面がつながらないので別の対局に分けた (psv / hcpe)",
    "in_reason_guessed": "終局理由がないので最後の局面から推し量った",
    "in_ply_assumed": "手数がないので開始局面を 1 手目とした",
    "in_illegal": "非合法手・読めない指し手があったので、その手の前までにした",
    "in_result_mismatch": "勝敗の欄が同じ対局の前の局面と食い違った局面",
    "in_variation": "変化 (分岐) を読まなかった",
    "in_no_result": "勝敗の書いていない対局",
    "in_comment_score": "コメントの評価値を評価値として読んだ局面 (--comment-score)",
    "in_mate_set": "勝敗の書いていない対局で、最後の局面が詰んでいるので詰まされた側の負け (詰み) とした",
    "in_zero_scores": "評価値がすべて 0 なので、評価値のない対局とみなした (kifu_to_psv.py --score zero など)",
    # 書くとき
    "unknown_skip": "勝敗が分からないので書かなかった対局 (--unknown-result draw で引き分けとして書く)",
    "unknown_draw": "勝敗が分からないので引き分けとして書いた対局",
    "unknown_abort": "勝敗が分からないので「中断」として書いた対局",
    "score_zero": "評価値のない局面に 0 を書いた",
    "minply_skip": "--min-ply より前なので書かなかった局面",
    "minply_none": "--min-ply より前なので評価値を「評価値なし」(32002) にした局面",
    "minply_nocand": "--min-ply より前なので候補手 0 (dlshogi が学習に使わない) にした局面",
    "unknown_skip_paired": "勝敗が分からないので psv に書かなかったため、組になる JSONL にも書かなかった対局",
    "score_skip": "評価値のない局面を書かなかった (--skip-no-score)",
    "score_none": "評価値のない局面に「評価値なし」(32002) を書いた",
    "score_lost": "評価値を書けないので消えた局面",
    "score_clamped": "評価値が 16 bit に収まらないので ±32000 にした局面",
    "result_lost": "勝敗を書けないので消えた対局",
    "reason_lost": "終局理由を書けないので消えた対局",
    "reason_set": "推し量った終局理由を、本当の終局理由として書いた対局",
    "reason_partial": "終局理由のうち千日手・入玉宣言・最大手数の印だけを書いた (それ以外は消えた) 対局",
    "empty_lost": "指し手が 1 つもないので書けなかった対局",
    "ply_lost": "開始局面の手数を書けない (読み直すと 1 手目になる) 対局",
    "names_lost": "対局者名が消えた対局",
    "names_empty": "対局者名がないので空にした対局",
    "headers_lost": "対局の情報 (棋戦・開始日時など) が消えた対局",
    "headers_comment": "CSA にない対局の情報をコメント行「'項目：値」にした対局",
    "times_lost": "消費時間が消えた対局",
    "times_rounded": "消費時間の秒未満を切り捨てた対局 (KIF・CSA は秒単位)",
    "times_empty": "消費時間がないので 0 にした対局",
    "comments_lost": "コメントが消えた対局",
    "extra_lost": "yo_selfplay の解析値 (対局時・解析ごとの評価値など) が消えた対局",
    "engine_lost": "読み筋・対局時の評価値などのエンジンの情報が消えた対局",
    "engine_info_lost": "対局時の探索の深さ・ノード数・時間が消えた対局 (CSA の「'**」は評価値と読み筋だけ)",
    "play_as_score": "局面の評価値がないので、対局時の評価値 (floodgate の「'**」・将棋所の評価値など) を指した後の"
                     "局面の評価値にした局面",
    "cand_lost": "hcpe3 の候補手と訪問回数が消えた対局",
    "cand_set": "候補手がないので、指した手 1 つ (訪問回数 1) を候補手にした対局",
    "final_lost": "指し手のない最後の局面 (投了の局面など) の評価値が消えた対局",
    "opponent_lost": "hcpe3 の opponent が消えた対局",
}


class Report:
    def __init__(self) -> None:
        self.counts: collections.Counter[tuple[str, str]] = collections.Counter()

    def add(self, where: str, key: str, n: int = 1) -> None:
        if n:
            self.counts[(where, key)] += n

    def lines(self) -> list[str]:
        out = []
        for where in dict.fromkeys(w for w, _ in self.counts):
            items = [(k, n) for (w, k), n in self.counts.items() if w == where]
            unit = lambda k: "局面" if k.startswith(("score", "minply")) or k in ("in_result_mismatch", "in_comment_score",
                                                                            "play_as_score") \
                else "ファイル" if k == "in_archive_other" else "局"
            head = "入力" if where == "in" else f"→ {where}"
            out.append(f"  {head}:")
            out += [f"    {NOTE_TEXT.get(k, k)}: {n:,} {unit(k)}" for k, n in items]
        return out


# ---------------------------------------------------------------------------
# 評価値の表記
# ---------------------------------------------------------------------------


def clamp16(v: int) -> int:
    return max(-VALUE_MATE, min(VALUE_MATE, v))


def usi_score_value(s: str | None) -> int | None:
    """USI の評価値 ("cp 12" / "mate -5" / "mate +" など。手番側視点) を PSV の尺度の値にする。"""
    if not s:
        return None
    toks = s.split()
    if len(toks) < 2:
        return None
    if toks[0] == "cp":
        return int(toks[1])
    neg = toks[1].startswith("-")
    digits = toks[1].lstrip("+-")
    v = VALUE_MATE - int(digits) if digits else VALUE_MATE_IN_MAX_PLY
    return -v if neg else v


def value_usi(v: int) -> str:
    """PSV の尺度の値を USI の評価値にする (手番側視点)。"""
    if abs(v) >= VALUE_MATE_IN_MAX_PLY:
        return f"mate {'-' if v < 0 else ''}{VALUE_MATE - abs(v)}"  # USI と同じく、正の手数に + は付けない
    return f"cp {v}"


def kif_score_text(usi: str, turn: int) -> str:
    """USI の評価値 (手番側視点) を先手から見た KIF の表記 (123 / -詰 5 / 123↑ など) にする。"""
    toks = usi.split()
    kind, raw = toks[0], toks[1]
    bound = toks[2] if len(toks) > 2 else None
    flip = turn == WHITE
    if kind == "cp":
        text = str(-int(raw) if flip else int(raw))
    else:
        negative = raw.startswith("-") != flip
        digits = raw.lstrip("+-")
        text = ("-詰" if negative else "詰") + (f" {digits}" if digits else "")
    if bound:
        text += "↑" if (bound == "lowerbound") != flip else "↓"
    return text


RE_KIF_SCORE = re.compile(r"評価値\s*([+\-−－]?)\s*(詰)?\s*([0-9]*)\s*([↑↓]?)")


def kif_text_usi(m: re.Match, turn: int) -> str | None:
    """「評価値 123」「評価値 -詰 5」(先手視点) を、手番 turn から見た USI の評価値にする。"""
    sign, mate, digits, arrow = m.group(1), m.group(2), m.group(3), m.group(4)
    neg = sign in ("-", "−", "－")
    flip = turn == WHITE
    if mate:
        s = f"mate {'-' if neg != flip else ('' if digits else '+')}{digits}"  # USI と同じく、正の手数に + は付けない
    elif digits:
        v = -int(digits) if neg else int(digits)
        s = f"cp {-v if flip else v}"
    else:
        return None
    if arrow:
        lower = (arrow == "↑") != flip
        s += " lowerbound" if lower else " upperbound"
    return s


# ---------------------------------------------------------------------------
# エンジンの情報 (ShogiGUI の「**対局」「**解析」、将棋所の評価値と読み筋、floodgate の「'** 値 読み筋」)
#   extra[k]["play"]       局面 k で k + 1 手目を選んだ探索の評価値 (局面 k の手番側から見た USI の評価値)
#   extra[k]["play_info"]  その探索の読み筋 (k + 1 手目から)・深さ・ノード数・時間
#   extra[k]["ana"]        局面 k の解析 (ShogiGUI の「**解析」) の一覧。候補1 の評価値は scores[k] にも入れる
#   読み筋は、読んだときは表記のまま ("pv_raw": [表記, 文字列]) 持ち、KIF・CSA・JSONL に書くときに USI の指し手の
#   一覧 ("pv") にする (resolve_pvs。psv などに書くだけなら読み筋を読み解かないので速い)
# ---------------------------------------------------------------------------

RE_ENGINE = re.compile(r"^\*(解析|対局)(?:[ \t]+(\d+))?[ \t]*(○)?[ \t]*(?:候補(\d+))?")
RE_INFO_TIME = re.compile(r"時間\s+(\d+):(\d+)(?:\.(\d+))?")
RE_INFO_DEPTH = re.compile(r"深さ\s+(\S+)")
RE_INFO_NODES = re.compile(r"ノード数\s+(\d+)")
RE_INFO_PV = re.compile(r"読み筋\s?(.*)$")
# 将棋所のコメント: 1 行目が評価値 (指した側から見た値。「++」は下限値、「--」は上限値)、2 行目が読み筋 (その手から)
RE_DOKORO_VALUE = re.compile(r"^([+-]?\d+)(\+\+|--)?$")
RE_DOKORO_MATE = re.compile(r"^([+-])Mate:(\d*)$")
PV_MARKS = ("▲", "☗", "△", "☖", "▽")


def parse_engine_line(text: str, turn: int) -> dict | None:
    """「*解析 0 ○ 候補1 時間 00:01.0 深さ 22/43 ノード数 1012738 評価値 42 読み筋 ▲２六歩(27) ...」(KIF の「**」の行の
    * を 1 つ除いたもの) を辞書にする。評価値 (先手から見た値) は、手番 turn から見た USI の評価値にする。"""
    m = RE_ENGINE.match(text)
    sm = RE_KIF_SCORE.search(text.split("読み筋", 1)[0])
    if not m or not sm or (score := kif_text_usi(sm, turn)) is None:
        return None
    info: dict = {"kind": m.group(1), "engine": int(m.group(2)) if m.group(2) else 0, "match": bool(m.group(3)),
                  "multipv": int(m.group(4)) if m.group(4) else 1, "score": score}
    if (t := RE_INFO_TIME.search(text)) is not None:
        info["time_ms"] = (int(t.group(1)) * 60 + int(t.group(2))) * 1000 + int((t.group(3) or "").ljust(3, "0")[:3])
    if (d := RE_INFO_DEPTH.search(text)) is not None:
        info["depth"] = d.group(1)
    if (n := RE_INFO_NODES.search(text)) is not None:
        info["nodes"] = int(n.group(1))
    if (pv := RE_INFO_PV.search(text)) is not None and pv.group(1).strip():
        pvt = pv.group(1).strip()
        info["pv_raw"] = ["csa" if pvt[0] in "+-" else "kif", pvt]
    return info


def info_meaningful(info: dict) -> bool:
    """対局の行に、作り直せない情報 (深さ・ノード数・時間・その手より先の読み筋) があるか。"""
    pv = (info.get("pv_raw") or ["", ""])[1]
    return bool(info.get("time_ms") or info.get("nodes") or info.get("depth") not in (None, "0")
                or sum(pv.count(c) for c in PV_MARKS) > 1 or info.get("pv") and len(info["pv"]) > 1)


def dokoro_usi(text: str) -> tuple[str, bool] | None:
    """将棋所の評価値の行を (指した側から見た USI の評価値, 評価値の行に違いないか) にする。"""
    if (m := RE_DOKORO_MATE.match(text)) is not None:
        return f"mate {'-' if m.group(1) == '-' else ''}{m.group(2) or ('' if m.group(1) == '-' else '+')}", True
    if (m := RE_DOKORO_VALUE.match(text)) is not None:
        bound = {"++": " lowerbound", "--": " upperbound"}.get(m.group(2) or "", "")
        return f"cp {int(m.group(1))}{bound}", bool(bound)
    return None


RE_PV_KIF = re.compile(r"([▲△▽☗☖])(?:(?:" + r"([1-9１-９])([1-9１-９一二三四五六七八九])" + r"|同[\s　]*)"
                       + r"(成香|成桂|成銀|[歩香桂銀金角飛玉王と杏圭全馬竜龍])(不成|生|成|打)?(?:\((\d)(\d)\))?"
                       + r"|(投了|詰み|入玉勝ち|宣言勝ち|切れ負け|反則負け|千日手|持将棋|中断))")
RE_PV_END = re.compile(r"^[▲△▽☗☖](投了|詰み|入玉勝ち|宣言勝ち|切れ負け|反則負け|千日手|持将棋|中断)")
PV_TERMINAL = {"投了": "resign", "詰み": "resign", "切れ負け": "resign", "反則負け": "resign", "入玉勝ち": "win",
               "宣言勝ち": "win", "%TORYO": "resign", "%KACHI": "win"}


def parse_pv(board, kind: str, text: str, last_to) -> list[str]:
    """読み筋 (KIF の「▲２六歩(27) △同　歩(23)」・将棋所の「▲２六歩(27)△同歩(23)」・CSA の「+2726FU -2324FU」) を
    board (書き換えてよい盤面) から USI の指し手の一覧にする。読めない手があればその手の前まで。"""
    out: list[str] = []
    try:
        if kind == "csa":
            for tok in text.split():
                if tok in PV_TERMINAL:
                    out.append(PV_TERMINAL[tok])
                    break
                mv = csa_move_parse(board, tok)
                out.append(cshogi.move_to_usi(mv))
                board.push(mv)
            return out
        for t in RE_PV_KIF.finditer(text):
            if t.group(8):
                if t.group(8) in PV_TERMINAL:
                    out.append(PV_TERMINAL[t.group(8)])
                break
            if (t.group(1) in ("▲", "☗")) != (board.turn == BLACK):
                break
            to = (ZEN_DIGIT[t.group(2)], KAN_DIGIT[t.group(3)]) if t.group(2) else None
            if t.group(6):
                mv = kif_move(board, to, last_to, t.group(4), t.group(5), (int(t.group(6)), int(t.group(7))))
            else:
                mv = ki2_move_parse(board, to, last_to, t.group(4), "", t.group(5))
            out.append(cshogi.move_to_usi(mv))
            board.push(mv)
            last_to = (cshogi.move_to(mv) // 9 + 1, cshogi.move_to(mv) % 9 + 1)
    except KifuError:
        pass
    return out


def engine_infos(ex: dict | None) -> list[dict]:
    if not ex:
        return []
    return ([ex["play_info"]] if ex.get("play_info") else []) + list(ex.get("ana") or [])


def resolve_pvs(g: KGame) -> None:
    """表記のままの読み筋 (pv_raw) を USI の指し手の一覧 (pv) にする。"""
    if not any("pv_raw" in i for ex in g.extra.values() for i in engine_infos(ex)):
        return
    board = cshogi.Board(g.sfen)
    last_to = None
    n = len(g.moves)
    for k in range(n + 1):
        for info in engine_infos(g.extra.get(k)):
            if "pv_raw" not in info:
                continue
            kind, text = info.pop("pv_raw")
            orig = kind
            b = board.copy()
            lt = last_to
            pv: list[str] = []
            if kind == "csa_next":  # floodgate の読み筋は指した手の次の手から
                kind = "csa"
                if k < n:
                    m = b.move_from_usi(g.moves[k])
                    b.push(m)
                    pv.append(g.moves[k])
            parsed = parse_pv(b, kind, text, lt)
            info["pv"] = pv + parsed
            n_tok = len(text.split()) if kind == "csa" else len(RE_PV_KIF.findall(text))
            if len(parsed) < n_tok:  # 読めない手 (エンジンの読み筋の誤りなど) がある: 同じ表記に書くときは元のまま書く
                info["pv_text"] = [orig, text]
        if k < n:
            m = board.move_from_usi(g.moves[k])
            last_to = (cshogi.move_to(m) // 9 + 1, cshogi.move_to(m) % 9 + 1)
            board.push(m)


# ---------------------------------------------------------------------------
# KIF / KI2 / CSA を読む (kifu_to_psv.py と同じ読み方に、ヘッダ・コメント・消費時間を足したもの)
# ---------------------------------------------------------------------------

KIF_PIECES = {
    "歩": (1, False), "香": (2, False), "桂": (3, False), "銀": (4, False), "角": (5, False), "飛": (6, False),
    "金": (7, False), "玉": (8, False), "王": (8, False),
    "と": (1, True), "成香": (2, True), "杏": (2, True), "成桂": (3, True), "圭": (3, True),
    "成銀": (4, True), "全": (4, True), "馬": (5, True), "竜": (6, True), "龍": (6, True),
}
SFEN_LETTER = {1: "p", 2: "l", 3: "n", 4: "s", 5: "b", 6: "r", 7: "g", 8: "k"}
CSA_PIECES = {"FU": (1, False), "KY": (2, False), "KE": (3, False), "GI": (4, False), "KA": (5, False),
              "HI": (6, False), "KI": (7, False), "OU": (8, False), "TO": (1, True), "NY": (2, True),
              "NK": (3, True), "NG": (4, True), "UM": (5, True), "RY": (6, True)}
PROMOTED_TYPE = {1: 9, 2: 10, 3: 11, 4: 12, 5: 13, 6: 14}  # cshogi の成り駒の種類
SFEN_HAND_ORDER = (6, 5, 7, 4, 3, 2, 1)  # SFEN の持ち駒の順 (飛 角 金 銀 桂 香 歩)
CS_HAND_TYPE = (1, 2, 3, 4, 7, 5, 6)  # cshogi の持ち駒の番号 (歩 香 桂 銀 金 角 飛) → 駒の種類
INITIAL_COUNT = {1: 18, 2: 4, 3: 4, 4: 4, 5: 2, 6: 2, 7: 4, 8: 2}

ZEN_DIGIT = {c: i + 1 for i, c in enumerate("１２３４５６７８９")}
ZEN_DIGIT.update({str(i): i for i in range(1, 10)})
KAN_DIGIT = {c: i + 1 for i, c in enumerate("一二三四五六七八九")}
KAN_DIGIT.update(ZEN_DIGIT)

_SQ = r"([1-9１-９])([1-9１-９一二三四五六七八九])"
_PIECE = r"(成香|成桂|成銀|[歩香桂銀金角飛玉王と杏圭全馬竜龍])"
RE_KIF_MOVE = re.compile(r"^\s*([0-9]+)\s+(.*?)\s*(?:\(\s*([0-9]+):([0-9]+)(?:\.([0-9]+))?\s*/\s*[0-9:]*\s*\))?\s*\+?\s*$")
RE_KIF_MOVE_BODY = re.compile(r"^(?:" + _SQ + r"|同[\s　]*)" + _PIECE + r"(不成|生|成|打)?(?:\((\d)(\d)\))?")
RE_KI2_MOVE = re.compile(r"([▲△▽☗☖])(?:" + _SQ + r"|同[\s　]*)" + _PIECE + r"([右左直上引寄行入]*)(不成|生|成|打)?")
RE_RESULT = re.compile(r"まで、?\s*(\d+)\s*手(?:目)?で(.*)")
RE_EVAL = re.compile(r"評価値[\s　=:：]*([+\-−－]?\d+)(?!\d)")
RE_CSA_EVAL = re.compile(r"^'\*\*\s*([+\-]?\d+)(?:\s+(.*))?$")
RE_CSA_MOVE = re.compile(r"^([+-])(\d\d)(\d\d)([A-Z]{2})$")
RE_HEADER = re.compile(r"^([^：:\s|][^：]*?)[：:](.*)$")
# kifujsonl_to_kif.py / 本スクリプトが書く行
RE_GEN_GAME = re.compile(r"^\*?game (\d+)\s+終局理由")
# (先頭の * / ' を 1 つ除いた行に当てる。解析・対局は KIF の「**」・CSA の「'*」なので * が 1 つ残る)
RE_ADOPT = re.compile(r"^\*?採用 .*PSV値 (-?\d+) \(先手視点\)(?: (書出なし|書出))?")
RE_ADOPT_NONE = re.compile(r"^\*?採用 なし")
RE_ANALYSIS = re.compile(r"^\*解析 (\d+) ")
RE_PLAY = re.compile(r"^\*対局 ")

KIF_SPECIAL = {
    "投了": ("other", "resign"), "詰み": ("other", "mate"), "切れ負け": ("other", "time_loss"),
    "時間切れ": ("other", "time_loss"), "反則勝ち": ("stm", "illegal"), "反則負け": ("other", "illegal"),
    "入玉勝ち": ("stm", "declaration"), "宣言勝ち": ("stm", "declaration"), "入玉宣言": ("stm", "declaration"),
    "千日手": ("draw", "repetition"), "持将棋": ("draw", "jishogi"), "中断": (None, "abort"), "不詰": (None, "abort"),
    "封じ手": (None, "abort"), "エラー": (None, "abort"),
}
CSA_SPECIAL = {
    "%TORYO": ("other", "resign"), "%TSUMI": ("other", "mate"), "%TIME_UP": ("other", "time_loss"),
    # %ILLEGAL_MOVE は CSA の規格で「手番側の指し手が反則で、手番側の負け」
    "%ILLEGAL_MOVE": ("other", "illegal"), "%KACHI": ("stm", "declaration"), "%SENNICHITE": ("draw", "repetition"),
    "%JISHOGI": ("draw", "jishogi"), "%HIKIWAKE": ("draw", "draw"), "%MAX_MOVES": ("draw", "max_moves"),
    "%CHUDAN": (None, "abort"), "%MATTA": (None, "abort"), "%FUZUMI": (None, "abort"), "%ERROR": (None, "abort"),
}


def kanji_number(s: str) -> int:
    s = s.strip()
    if not s:
        return 1
    if s.isdigit():
        return int(s)
    n = 0
    if "十" in s:
        a, b = s.split("十", 1)
        n = (KAN_DIGIT.get(a, 1) if a else 1) * 10
        s = b
    for ch in s:
        if ch in KAN_DIGIT:
            n += KAN_DIGIT[ch]
    return n


def board_to_sfen(cells, hands: list[dict[int, int]], turn: int, ply: int) -> str:
    rows = []
    for r in range(9):
        out, empty = "", 0
        for c in range(9):
            x = cells[r][c]
            if x is None:
                empty += 1
                continue
            if empty:
                out += str(empty)
                empty = 0
            color, pt, promoted = x
            ch = SFEN_LETTER[pt]
            out += ("+" if promoted else "") + (ch.upper() if color == 0 else ch)
        if empty:
            out += str(empty)
        rows.append(out)
    hand = ""
    for color in (0, 1):
        for pt in SFEN_HAND_ORDER:
            n = hands[color].get(pt, 0)
            if n:
                ch = SFEN_LETTER[pt]
                hand += (str(n) if n > 1 else "") + (ch.upper() if color == 0 else ch)
    return f"{'/'.join(rows)} {'b' if turn == 0 else 'w'} {hand or '-'} {max(1, ply)}"


def parse_hand_kif(text: str) -> dict[int, int]:
    out: dict[int, int] = {}
    text = text.strip()
    if not text or text.startswith("なし"):
        return out
    for tok in re.split(r"[\s　、,]+", text):
        if not tok:
            continue
        name = tok[0]
        if name not in KIF_PIECES or KIF_PIECES[name][1]:
            raise KifuError(f"持ち駒が読めません: {text}")
        pt = KIF_PIECES[name][0]
        out[pt] = out.get(pt, 0) + kanji_number(tok[1:])
    return out


def parse_bod(lines: list[str]) -> tuple[str, int] | None:
    """KIF / KI2 の局面図 (BOD) から (SFEN, 最初の指し手の手数) を作る。局面図がなければ None。"""
    rows: list[list] = []
    hands: list[dict[int, int]] = [{}, {}]
    turn = None
    start_no = None
    for ln in lines:
        s = ln.rstrip()
        m = re.match(r"^(先手|下手|後手|上手)の持駒[：:](.*)$", s)
        if m:
            hands[0 if m.group(1) in ("先手", "下手") else 1] = parse_hand_kif(m.group(2))
            continue
        if s.startswith("|") and len(s) >= 19:
            body = s[1:19]
            row = []
            for c in range(9):
                mark, ch = body[2 * c], body[2 * c + 1]
                if ch in ("・", " ", "　"):
                    row.append(None)
                    continue
                if ch not in KIF_PIECES:
                    raise KifuError(f"局面図の駒が読めません: {s}")
                pt, promoted = KIF_PIECES[ch]
                row.append((1 if mark == "v" else 0, pt, promoted))
            rows.append(row)
            continue
        if re.match(r"^(先手|下手)番", s):
            turn = 0
        elif re.match(r"^(後手|上手)番", s):
            turn = 1
        m = re.match(r"^手数[＝=]\s*(\d+)", s)
        if m:
            start_no = int(m.group(1)) + 1
    if not rows:
        return None
    if len(rows) != 9:
        raise KifuError(f"局面図の段の数が 9 ではありません ({len(rows)})")
    return board_to_sfen(rows, hands, turn or 0, start_no or 1), start_no or 1


def parse_csa_position(lines: list[str]) -> str:
    cells: list[list] = [[None] * 9 for _ in range(9)]
    hands: list[dict[int, int]] = [{}, {}]
    turn = 0
    have_board = False
    al: list[int] = []
    letter_type = {v: k for k, v in SFEN_LETTER.items()}
    for ln in lines:
        if ln.startswith("PI"):
            for r, row in enumerate(STARTPOS.split()[0].split("/")):
                c = 0
                for ch in row:
                    if ch.isdigit():
                        c += int(ch)
                        continue
                    cells[r][c] = (0 if ch.isupper() else 1, letter_type[ch.lower()], False)
                    c += 1
            for i in range(2, len(ln) - 3, 4):
                f, r = int(ln[i]), int(ln[i + 1])
                cells[r - 1][9 - f] = None
            have_board = True
        elif len(ln) >= 2 and ln[0] == "P" and ln[1] in "123456789":
            r = int(ln[1]) - 1
            body = ln[2:].ljust(27)
            for c in range(9):
                cell = body[3 * c:3 * c + 3]
                if cell.strip() in ("*", ""):
                    cells[r][c] = None
                    continue
                if cell[0] not in "+-" or cell[1:] not in CSA_PIECES:
                    raise KifuError(f"CSA の局面が読めません: {ln}")
                pt, promoted = CSA_PIECES[cell[1:]]
                cells[r][c] = (0 if cell[0] == "+" else 1, pt, promoted)
            have_board = True
        elif ln.startswith("P+") or ln.startswith("P-"):
            color = 0 if ln[1] == "+" else 1
            for i in range(2, len(ln) - 3, 4):
                sq, name = ln[i:i + 2], ln[i + 2:i + 4]
                if name == "AL":
                    al.append(color)
                    continue
                if name not in CSA_PIECES:
                    raise KifuError(f"CSA の局面が読めません: {ln}")
                pt, promoted = CSA_PIECES[name]
                if sq == "00":
                    hands[color][pt] = hands[color].get(pt, 0) + 1
                else:
                    cells[int(sq[1]) - 1][9 - int(sq[0])] = (color, pt, promoted)
            have_board = True
        elif ln in ("+", "-"):
            turn = 0 if ln == "+" else 1
    if not have_board:
        return STARTPOS
    if al:
        used = {pt: 0 for pt in INITIAL_COUNT}
        for row in cells:
            for x in row:
                if x is not None:
                    used[x[1]] += 1
        for color in (0, 1):
            for pt, n in hands[color].items():
                used[pt] += n
        for pt in SFEN_HAND_ORDER:
            rest = INITIAL_COUNT[pt] - used[pt]
            if rest > 0:
                hands[al[-1]][pt] = hands[al[-1]].get(pt, 0) + rest
    return board_to_sfen(cells, hands, turn, 1)


def sq_index(file: int, rank: int) -> int:
    return (file - 1) * 9 + (rank - 1)


def usi_square(file: int, rank: int) -> str:
    return f"{file}{chr(ord('a') + rank - 1)}"


def kif_move(board, to, last_to, piece: str, suffix: str | None, frm) -> int:
    if to is None:
        if last_to is None:
            raise KifuError("「同」の前に指し手がありません")
        to = last_to
    pt, promoted = KIF_PIECES[piece]
    if suffix == "打" or frm is None:
        if promoted or pt == 8:
            raise KifuError("成り駒や玉は打てません")
        usi = f"{SFEN_LETTER[pt].upper()}*{usi_square(*to)}"
    else:
        usi = usi_square(*frm) + usi_square(*to) + ("+" if suffix == "成" else "")
        want = pt if not promoted else PROMOTED_TYPE[pt]
        if board.piece(sq_index(*frm)) & 15 != want:
            raise KifuError(f"移動元の駒が違います ({usi})")
    m = board.move_from_usi(usi)
    if not m or not board.is_legal(m):
        raise KifuError(f"非合法手です ({usi})")
    return m


def ki2_move_parse(board, to, last_to, piece: str, mods: str, suffix: str | None) -> int:
    if to is None:
        if last_to is None:
            raise KifuError("「同」の前に指し手がありません")
        to = last_to
    to_sq = sq_index(*to)
    pt, promoted = KIF_PIECES[piece]
    want = pt if not promoted else PROMOTED_TYPE[pt]
    turn = board.turn
    drops, moves = [], []
    for m in board.legal_moves:
        if cshogi.move_to(m) != to_sq:
            continue
        if cshogi.move_is_drop(m):
            if not promoted and CS_HAND_TYPE[cshogi.move_drop_hand_piece(m)] == pt:
                drops.append(m)
            continue
        if board.piece(cshogi.move_from(m)) & 15 != want:
            continue
        is_promo = cshogi.move_is_promotion(m)
        if (suffix == "成") != is_promo:
            continue
        moves.append(m)
    cand = drops if suffix == "打" else (moves or drops)
    if len(cand) > 1 and cand is moves:
        fwd = -1 if turn == 0 else 1
        dy = {m: (to_sq % 9 - cshogi.move_from(m) % 9) * fwd for m in cand}

        def file_of(m: int) -> int:
            return cshogi.move_from(m) // 9

        if "直" in mods:
            cand = [m for m in cand if file_of(m) == to_sq // 9 and dy[m] > 0]
        if "上" in mods or "行" in mods or "入" in mods:
            cand = [m for m in cand if dy[m] > 0]
        if "引" in mods:
            cand = [m for m in cand if dy[m] < 0]
        if "寄" in mods:
            cand = [m for m in cand if dy[m] == 0]
        if ("右" in mods or "左" in mods) and len(cand) > 1:
            files = [file_of(m) for m in cand]
            right = min(files) if turn == 0 else max(files)
            left = max(files) if turn == 0 else min(files)
            cand = [m for m in cand if file_of(m) == (right if "右" in mods else left)]
    if len(cand) != 1:
        raise KifuError(f"指し手を 1 つに決められません ({len(cand)} 通り)")
    return cand[0]


def csa_move_parse(board, tok: str) -> int:
    m = RE_CSA_MOVE.match(tok)
    if not m:
        raise KifuError(f"CSA の指し手が読めません: {tok}")
    if (m.group(1) == "+") != (board.turn == 0):
        raise KifuError(f"手番が違います: {tok}")
    mv = board.move_from_csa(tok[1:])
    if not mv or not board.is_legal(mv):
        raise KifuError(f"非合法手です: {tok}")
    return mv


def set_winner_rel(g: KGame, who: str | None, reason: str, stm: int) -> None:
    """who: "stm" 手番側の勝ち / "other" 手番でない側の勝ち / "draw" / None (不明)。"""
    if who == "draw":
        set_result(g, None, reason, draw=True)
    elif who in ("stm", "other"):
        set_result(g, stm if who == "stm" else 1 - stm, reason)
    else:
        set_result(g, None, reason)


def apply_summary(g: KGame, text: str) -> None:
    """「まで77手で先手の勝ち」の「で」の後ろ。終局の指し手で勝敗が決まっていればそちらを使う (kifu_to_psv.py と同じ)。"""
    if g.result in ("black", "white"):
        probe = KGame(source=g.source)
        apply_summary(probe, text)
        if probe.result in ("black", "white", "draw") and probe.result != g.result:
            g.conflict = True
        return
    t = text.strip()
    side = None
    m = re.search(r"(先手|下手|後手|上手)", t)
    if m:
        side = 0 if m.group(1) in ("先手", "下手") else 1
    win = side if side is not None and "勝" in t and "負" not in t else (
        1 - side if side is not None and "負" in t else None)
    if win is not None:
        if "連続王手" in t:
            reason = "perpetual_check"
        elif "反則" in t:
            reason = "illegal"
        elif "入玉" in t or "宣言" in t:
            reason = "declaration"
        elif "時間" in t or "切れ" in t:
            reason = "time_loss"
        elif "詰" in t:
            reason = "mate"
        elif g.reason in ("unknown", "abort"):
            reason = "resign"
        else:
            reason = g.reason
        set_result(g, win, reason)
    elif "千日手" in t:
        set_result(g, None, "repetition", draw=True)
    elif "最大手数" in t:
        set_result(g, None, "max_moves", draw=True)
    elif "持将棋" in t:
        set_result(g, None, "jishogi", draw=True)
    elif "引き分け" in t or "引分" in t:
        set_result(g, None, "draw", draw=True)
    elif "中断" in t:
        set_result(g, None, "abort")


def apply_csa_summary(g: KGame, line: str) -> None:
    """floodgate の「'summary:toryo:名前A win:名前B lose」(終局の指し手より優先する)。"""
    parts = line[len("'summary:"):].split(":")
    if len(parts) < 3:
        return
    reason = parts[0].strip().lower()
    pairs = []
    for p in parts[1:]:
        toks = p.strip().rsplit(" ", 1)
        if len(toks) == 2:
            pairs.append((toks[0].strip(), toks[1].strip().lower()))
    if len(pairs) != 2:
        return
    by_name = {name: res for name, res in pairs} if g.names[0] and g.names[1] and g.names[0] != g.names[1] else {}
    res_of = [by_name.get(g.names[c]) if by_name else pairs[c][1] for c in (0, 1)]
    if res_of[0] is None or res_of[1] is None:
        res_of = [pairs[0][1], pairs[1][1]]
    if res_of == ["draw", "draw"]:
        set_result(g, None, {"sennichite": "repetition", "max_moves": "max_moves"}.get(
            reason, "jishogi" if "jishogi" in reason else "draw"), draw=True)
    elif "win" in res_of and "lose" in res_of:
        color = res_of.index("win")
        set_result(g, color, {"toryo": "resign", "time up": "time_loss", "time_up": "time_loss",
                              "kachi": "declaration", "illegal move": "illegal", "tsumi": "mate",
                              "oute_sennichite": "perpetual_check", "outesennichite": "perpetual_check",
                              "max_moves": "max_moves"}.get(reason, g.reason if g.reason != "unknown" else reason))
    elif "abnormal" in reason or "chudan" in reason:
        set_result(g, None, "abort")


def decode_text(data: bytes, encoding: str) -> str:
    if encoding != "auto":
        return data.decode(encoding, errors="replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp932", errors="replace")


def split_kif_games(lines: list[str]) -> list[list[str]]:
    games: list[list[str]] = [[]]
    seen_move = False
    for ln in lines:
        s = ln.strip()
        head = s.split("：", 1)[0] if "：" in s else None
        if seen_move and head in KIF_HEADER_KEYS:
            games.append([])
            seen_move = False
        games[-1].append(ln)
        if (RE_KIF_MOVE.match(ln) and not s.startswith("手数")) or s.startswith(("▲", "△", "☗", "☖")):
            seen_move = True
    return [g for g in games if any(x.strip() for x in g)]


class CommentReader:
    """KIF / KI2 / CSA のコメント行を、評価値・エンジンの情報 (本スクリプト・kifujsonl_to_kif.py・ShogiGUI の
    「**対局」「**解析」・将棋所の評価値と読み筋・floodgate の「'**」) とふつうのコメントに分ける。"""

    def __init__(self, g: KGame, comment_score: str | None, rep: Report) -> None:
        self.g = g
        self.comment_score = comment_score
        self.rep = rep
        self.ana: dict[int, list[dict]] = collections.defaultdict(list)  # 局面 → 解析の行の情報
        self.adopted: set[int] = set()
        self.csa_star: dict[int, tuple[int, str | None, int]] = {}  # 局面 k → (「'** 値」, 読み筋, 指した側)
        self.n_after: collections.Counter = collections.Counter()  # (局面, 終局の後か) → それまでのコメントの行数
        self.pending: tuple | None = None  # 将棋所の評価値かもしれない行 (次の行が読み筋なら評価値)
        self.star_black = False  # 「'*対局の評価値は先手視点」の行があった (本スクリプトが書いた yo_selfplay の CSA)

    def add(self, k: int, text: str, turn: int, end: bool = False) -> None:
        """局面 k (手番 turn) の後に書かれたコメント 1 行 (先頭の * や ' は除いたもの)。"""
        if self.pending is not None:
            pk, ptext, pusi, strong, pend = self.pending
            self.pending = None
            if pk == k and not end and text.startswith(PV_MARKS[2:] if turn == BLACK else PV_MARKS[:2]):
                self._dokoro(pk, pusi, text)  # 読み筋は指した側 (局面 k の手番でない側) の印から始まる
                return
            if strong:
                self._dokoro(pk, pusi, None)
            else:
                self.g.comments.setdefault(pk, []).append(ptext)
        self.n_after[(k, end)] += 1
        if k > 0 and not end and self.n_after[(k, end)] == 1 and (d := dokoro_usi(text)) is not None:
            self.pending = (k, text, d[0], d[1], end)
            return
        self._add(k, text, turn, end)

    def _dokoro(self, k: int, usi: str, pv: str | None) -> None:
        """将棋所の評価値 (k 手目を指した側から見た値) と読み筋 (k 手目から) を、局面 k - 1 の対局時の値にする。"""
        ex = self.g.extra.setdefault(k - 1, {})
        ex["play"] = usi
        if pv:
            ex["play_info"] = {"pv_raw": ["kif", pv]}

    def _add(self, k: int, text: str, turn: int, end: bool) -> None:
        g = self.g
        if text == STAR_BLACK_MARK[1:]:
            self.star_black = True
            return
        if text.lstrip("*").startswith("Engines ") or RE_GEN_GAME.match(text):
            m = RE_GEN_GAME.match(text)
            if m and g.game_no is None:
                g.game_no = int(m.group(1))
            elif text.lstrip("*").startswith("Engines "):
                idx, _, name = text.lstrip("*")[len("Engines "):].partition(" ")
                if idx.isdigit():
                    g.engines.append((int(idx), name))
            return
        if (m := RE_ADOPT.match(text)) is not None:
            v = int(m.group(1))
            g.scores[k] = -v if turn == WHITE else v
            ex = g.extra.setdefault(k, {})
            label = text.lstrip("*")[len("採用 "):].split(" PSV値")[0]
            ex["from"] = _ADOPT_FROM.get(label.split(" (")[0], ex.get("from"))
            if "詰みの食い違い" in label:
                ex["from"] = "conflict:" + (ex["from"] or "")
            ex["written"] = m.group(2) != "書出なし"
            self.adopted.add(k)
            return
        if RE_ADOPT_NONE.match(text):
            ex = g.extra.setdefault(k, {})
            ex["written"] = False
            if "食い違" in text:
                ex["from"] = "mate_conflict"
            self.adopted.add(k)
            return
        if RE_ANALYSIS.match(text) and (info := parse_engine_line(text, turn)) is not None:
            info.pop("kind")
            self.ana[k].append(info)
            return
        if RE_PLAY.match(text):
            # 対局時の評価値は指した側 (1 手前の局面の手番) の値。終局の行の後 (KI2 では読み筋が「▲投了」の行) なら、
            # 最後の局面の手番の値
            pvm = RE_INFO_PV.search(text)
            last = end or bool(pvm and RE_PV_END.match(pvm.group(1).strip()))
            kk = k if last else k - 1
            pturn = turn if last else 1 - turn
            info = parse_engine_line(text, pturn)
            if info is not None and kk >= 0 and info["multipv"] == 1:
                ex = g.extra.setdefault(kk, {})
                ex["play"] = info.pop("score")
                if info_meaningful(info):
                    ex["play_info"] = {key: v for key, v in info.items()
                                       if key in ("time_ms", "depth", "nodes", "pv_raw")}
                return
        if self.comment_score and k > 0 and k not in g.scores and (m := RE_EVAL.search(text)):
            c = int(m.group(1).replace("−", "-").replace("－", "-"))
            # black: 先手から見た値 / mover: その手を指した側 (局面 k の手番でない側) から見た値
            v = c if self.comment_score == "black" else -c
            if self.comment_score == "black" and turn == WHITE:
                v = -v
            g.scores[k] = clamp16(v)
            self.rep.add("in", "in_comment_score")
        (g.end_comments if end else g.comments.setdefault(k, [])).append(text)

    def flush(self) -> None:
        if self.pending is not None:
            pk, ptext, pusi, strong, _ = self.pending
            self.pending = None
            if strong:
                self._dokoro(pk, pusi, None)
            else:
                self.g.comments.setdefault(pk, []).append(ptext)

    def finish(self) -> None:
        """解析の行を評価値と解析値にする: 採用の行があれば解析値、なければ候補1 の解析を評価値にする。
        CSA の「'** 値 読み筋」は floodgate と同じく、指した側の探索の評価値 (先手から見た値) と読み筋 (次の手から) とし、
        対局時の評価値 (1 手前の局面の値) にする。"""
        self.flush()
        g = self.g
        # 採用の行がある (yo_selfplay の解析値を書いた) CSA で、先手視点の印がないもの (以前の kifujsonl_to_kif.py・
        # 本スクリプトが書いたもの) の「'**」は、指した側から見た値
        mover_view = bool(self.adopted) and not self.star_black
        for k, (v, pv, mover) in self.csa_star.items():
            if not mover_view and mover == WHITE:
                v = -v
            ex = g.extra.setdefault(k - 1, {})
            ex["play"] = value_usi(v) if VALUE_MATE_IN_MAX_PLY <= abs(v) <= VALUE_MATE else f"cp {v}"
            if pv:
                ex["play_info"] = {"pv_raw": ["csa_next", pv]}
        for k, infos in self.ana.items():
            ex = g.extra.setdefault(k, {})
            if k in self.adopted:
                by_pass = {i["engine"]: i["score"] for i in infos}
                ex["analyses"] = [by_pass.get(i) for i in range(max(by_pass) + 1)]
                continue
            ex["ana"] = infos
            best = min((i for i in infos if i["multipv"] == 1), key=lambda i: i["engine"], default=None)
            if k not in g.scores and best is not None and (v := usi_score_value(best["score"])) is not None:
                g.scores[k] = clamp16(v)


_ADOPT_FROM = {"対局時": "play", "勝率平均": "mean", "詰み優先": "mate"}
_ADOPT_FROM.update({f"解析{i}回目": f"analysis{i}" for i in range(1, 20)})


def read_kif_header(g: KGame, lines: list[str]) -> None:
    """KIF / KI2 の対局の情報と開始局面。"""
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith("#") or s.startswith("|") or s.startswith("+") or re.match(r"^[ 　]*９ ８", ln):
            continue
        if s.startswith("*"):
            continue  # ヘッダのコメントは呼ぶ側で
        if re.match(r"^(先手|下手|後手|上手)番", s) or re.match(r"^手数[＝=]", s):
            continue
        m = RE_HEADER.match(s)
        if not m:
            continue
        key, val = m.group(1).strip(), m.group(2).strip()
        if key in ("先手", "下手"):
            g.names[0] = val
        elif key in ("後手", "上手"):
            g.names[1] = val
        elif key == "手合割":
            if val in HANDICAP_SFENS:
                g.sfen = HANDICAP_SFENS[val]
            elif val not in ("", "その他"):
                raise KifuError(f"手合割が分かりません: {val}")
        elif key.endswith("の持駒") or key.startswith("変化"):
            continue
        else:
            g.headers.append((key, val))
    bod = parse_bod(lines)
    if bod is not None:
        g.sfen = bod[0]


def kif_time_ms(mm: re.Match) -> int | None:
    if mm.group(3) is None:
        return None
    ms = (int(mm.group(3)) * 60 + int(mm.group(4))) * 1000
    if mm.group(5):
        ms += int((mm.group(5) + "00")[:3])
    return ms


def parse_kif(text: str, source: str, cfg: argparse.Namespace, rep: Report) -> list[KGame]:
    out = []
    for gi, glines in enumerate(split_kif_games(text.splitlines())):
        g = KGame(source=f"{source}#{gi + 1}" if gi else source)
        try:
            head_end = next((i for i, ln in enumerate(glines) if re.match(r"^\s*手数-", ln)), None)
            if head_end is None:
                head_end = next((i for i, ln in enumerate(glines) if RE_KIF_MOVE.match(ln)), len(glines))
            read_kif_header(g, glines[:head_end])
            board = cshogi.Board(g.sfen)
            cr = CommentReader(g, cfg.comment_score, rep)
            for ln in glines[:head_end]:  # ヘッダの中のコメント (最初の手の前のコメントにする)
                if ln.strip().startswith("*"):
                    cr.add(0, ln.strip()[1:], board.turn)
            last_to = None
            ended = False
            for ln in glines[head_end:]:
                s = ln.strip()
                if s.startswith("変化"):
                    rep.add("in", "in_variation")
                    break
                if s.startswith("*"):
                    cr.add(len(g.moves), s[1:], board.turn, end=ended)
                    continue
                if s.startswith("#") or s.startswith("&") or not s:
                    continue
                m = RE_RESULT.search(s)
                if m and s.startswith("まで"):
                    apply_summary(g, m.group(2))
                    continue
                mm = RE_KIF_MOVE.match(ln)
                if not mm:
                    continue
                body = mm.group(2).strip()
                if ended:
                    continue
                special = next((x for x in KIF_SPECIAL if body.startswith(x)), None)
                if special is not None:
                    who, reason = KIF_SPECIAL[special]
                    set_winner_rel(g, who, reason, board.turn)
                    if t := kif_time_ms(mm):  # 終局の行の 0 秒は「時間なし」として書いたもの
                        g.times[len(g.moves)] = t
                    ended = True
                    continue
                if g.error is not None:
                    continue
                b = RE_KIF_MOVE_BODY.match(body)
                if not b:
                    g.error = f"指し手が読めません: {body}"
                    continue
                to = (ZEN_DIGIT[b.group(1)], KAN_DIGIT[b.group(2)]) if b.group(1) else None
                frm = (int(b.group(5)), int(b.group(6))) if b.group(5) else None
                try:
                    mv = kif_move(board, to, last_to, b.group(3), b.group(4), frm)
                except KifuError as e:
                    g.error = f"{len(g.moves) + 1} 手目: {e}"
                    continue
                if (t := kif_time_ms(mm)) is not None:
                    g.times[len(g.moves)] = t
                g.moves.append(cshogi.move_to_usi(mv))
                board.push(mv)
                last_to = (cshogi.move_to(mv) // 9 + 1, cshogi.move_to(mv) % 9 + 1)
            cr.finish()
            if g.times and not any(g.times.values()):  # 「( 0:00/00:00:00)」だけなら消費時間はないものとする
                g.times.clear()
            settle_mate(g, rep, board)
        except KifuError as e:
            g.error, g.moves = str(e), []
        out.append(g)
    return out


def parse_ki2(text: str, source: str, cfg: argparse.Namespace, rep: Report) -> list[KGame]:
    out = []
    for gi, glines in enumerate(split_kif_games(text.splitlines())):
        g = KGame(source=f"{source}#{gi + 1}" if gi else source)
        try:
            head_end = next((i for i, ln in enumerate(glines) if ln.lstrip().startswith(("▲", "△", "▽", "☗", "☖"))),
                            len(glines))
            read_kif_header(g, glines[:head_end])
            board = cshogi.Board(g.sfen)
            cr = CommentReader(g, cfg.comment_score, rep)
            for ln in glines[:head_end]:
                if ln.strip().startswith("*"):
                    cr.add(0, ln.strip()[1:], board.turn)
            last_to = None
            ended = False
            for ln in glines[head_end:]:
                s = ln.strip()
                if s.startswith("変化"):
                    rep.add("in", "in_variation")
                    break
                if s.startswith("*"):
                    cr.add(len(g.moves), s[1:], board.turn, end=ended)
                    continue
                m = RE_RESULT.search(s)
                if m and s.startswith("まで"):
                    apply_summary(g, m.group(2))
                    ended = True
                    continue
                for tok in RE_KI2_MOVE.finditer(s):
                    if g.error is not None:
                        break
                    color = 0 if tok.group(1) in ("▲", "☗") else 1
                    if color != board.turn:
                        g.error = f"{len(g.moves) + 1} 手目: 手番が違います ({tok.group(0)})"
                        break
                    to = (ZEN_DIGIT[tok.group(2)], KAN_DIGIT[tok.group(3)]) if tok.group(2) else None
                    try:
                        mv = ki2_move_parse(board, to, last_to, tok.group(4), tok.group(5), tok.group(6))
                    except KifuError as e:
                        g.error = f"{len(g.moves) + 1} 手目: {e} ({tok.group(0)})"
                        break
                    g.moves.append(cshogi.move_to_usi(mv))
                    board.push(mv)
                    last_to = (cshogi.move_to(mv) // 9 + 1, cshogi.move_to(mv) % 9 + 1)
                if g.error is None:
                    special = next((x for x in KIF_SPECIAL if re.search(r"[▲△▽☗☖]" + x, s)), None)
                    if special is not None:
                        set_winner_rel(g, *KIF_SPECIAL[special], board.turn)
                        ended = True
            settle_mate(g, rep, board)  # KI2 の「まで…」の行では詰みと投了を区別しないので、最後の局面で決める
            cr.finish()
        except KifuError as e:
            g.error, g.moves = str(e), []
        out.append(g)
    return out


RE_RATE = re.compile(r"^(black|white)_rate:(?:.*):([\d.]+)\s*$")
RE_CSA_FINAL_POS = re.compile(r"^'(P[1-9+\-].*|[+-])$")


def read_rate(g: KGame, comment: str) -> None:
    """floodgate の「'black_rate:名前:3500.0」(コメントとしても残す)。"""
    if (m := RE_RATE.match(comment)) is not None:
        g.rates[0 if m.group(1) == "black" else 1] = float(m.group(2))


def parse_csa(text: str, source: str, cfg: argparse.Namespace, rep: Report) -> list[KGame]:
    out = []
    blocks: list[list[str]] = [[]]
    for raw in text.splitlines():
        ln = raw.strip()
        if ln == "/":
            blocks.append([])
            continue
        if ln.startswith("'"):
            blocks[-1].append(ln)
            continue
        for part in ln.split(","):
            if part.strip():
                blocks[-1].append(part.strip())
    for gi, lines in enumerate(b for b in blocks if b):
        g = KGame(source=f"{source}#{gi + 1}" if gi else source)
        try:
            pos_lines: list[str] = []
            head_comments: list[str] = []
            pre_comments: list[str] = []
            i = 0
            while i < len(lines):
                ln = lines[i]
                if ln.startswith("N+"):
                    g.names[0] = ln[2:]
                elif ln.startswith("N-"):
                    g.names[1] = ln[2:]
                elif ln.startswith("$"):
                    key, _, val = ln[1:].partition(":")
                    if not (key == "EVENT" and re.match(r"^yo_selfplay_psv game \d+$", val)):  # 書くときに作り直す行
                        g.headers.append((CSA_TO_KIF.get(key, "$" + key), val))
                elif ln.startswith("P") or ln in ("+", "-"):
                    pos_lines.append(ln)
                    if ln in ("+", "-"):
                        i += 1
                        break
                elif ln[0] in "+-%" and len(ln) > 1:
                    break
                elif ln.startswith("'"):
                    (head_comments if pos_lines else pre_comments).append(ln[1:])
                    read_rate(g, ln[1:])
                i += 1
            g.sfen = parse_csa_position(pos_lines)
            board = cshogi.Board(g.sfen)
            cr = CommentReader(g, cfg.comment_score, rep)
            for c in pre_comments + head_comments:
                m = RE_HEADER.match(c)
                if m and m.group(1).strip() in KIF_HEADER_KEYS and "：" in c:
                    g.headers.append((m.group(1).strip(), m.group(2).strip()))
                elif c in pre_comments:
                    g.pre_comments.append(c)
                else:
                    cr.add(0, c, board.turn)
            ended = False
            for ln in lines[i:]:
                k = len(g.moves)
                if ln.startswith("'"):
                    c = ln[1:]
                    read_rate(g, c)
                    if ln.startswith("'summary:"):
                        apply_csa_summary(g, ln)
                        continue
                    if ended and RE_CSA_FINAL_POS.match(ln):
                        continue  # floodgate の終局の局面 (書くときに作り直す)
                    if ended and c.startswith("$END_TIME:"):
                        if not any(key == "終了日時" for key, _ in g.headers):
                            g.headers.append(("終了日時", c[len("$END_TIME:"):]))
                        continue
                    m = RE_CSA_EVAL.match(ln)
                    if m and k > 0 and not ended and k not in cr.csa_star:
                        cr.csa_star[k] = (int(m.group(1)), (m.group(2) or "").strip() or None, 1 - board.turn)
                        continue
                    if k == 0 and not ended and (mh := RE_HEADER.match(c)) and "：" in c \
                            and mh.group(1).strip() in KIF_HEADER_KEYS:
                        g.headers.append((mh.group(1).strip(), mh.group(2).strip()))
                        continue
                    cr.add(k, c, board.turn, end=ended)
                    continue
                if ln.startswith("T"):
                    try:
                        t = round(float(ln[1:]) * 1000)
                    except ValueError:
                        continue
                    if ended:
                        g.times[k] = t
                    elif k > 0:
                        g.times[k - 1] = t
                    continue
                if ln.startswith("$"):
                    key, _, val = ln[1:].partition(":")
                    g.headers.append((CSA_TO_KIF.get(key, "$" + key), val))
                    continue
                if ln.startswith("V") or ln.startswith("N"):
                    continue
                if ended:
                    continue
                if ln.startswith("%"):
                    key = ln.split()[0]
                    if key in ("%+ILLEGAL_ACTION", "%-ILLEGAL_ACTION"):
                        set_winner_rel(g, "other" if (key[1] == "+") == (board.turn == 0) else "stm", "illegal",
                                       board.turn)
                    elif key in CSA_SPECIAL:
                        set_winner_rel(g, *CSA_SPECIAL[key], board.turn)
                    ended = True
                    continue
                if ln[0] in "+-":
                    if g.error is not None:
                        continue
                    try:
                        mv = csa_move_parse(board, ln)
                    except KifuError as e:
                        g.error = f"{len(g.moves) + 1} 手目: {e}"
                        continue
                    g.moves.append(cshogi.move_to_usi(mv))
                    board.push(mv)
            cr.finish()
            settle_mate(g, rep, board)
        except KifuError as e:
            g.error, g.moves = str(e), []
        out.append(g)
    return out


# ---------------------------------------------------------------------------
# sfen / kifujsonl を読む
# ---------------------------------------------------------------------------


def parse_position_line(line: str) -> tuple[str, list[str]] | None:
    """「position startpos moves ...」「startpos moves ...」「sfen <局面> moves ...」「<局面> moves ...」を
    (開始局面の SFEN, 指し手) にする。"""
    toks = line.split()
    if toks and toks[0] == "position":
        toks = toks[1:]
    if not toks:
        return None
    if toks[0] == "startpos":
        sfen, rest = STARTPOS, toks[1:]
    else:
        if toks[0] == "sfen":
            toks = toks[1:]
        if len(toks) < 3:
            raise KifuError(f"局面が読めません: {line[:80]}")
        n = 4 if len(toks) >= 4 and toks[3].isdigit() else 3
        sfen = " ".join(toks[:3] + ([toks[3]] if n == 4 else ["1"]))
        rest = toks[n:]
    if rest and rest[0] == "moves":
        rest = rest[1:]
    return sfen, rest


def check_moves(g: KGame, rep: Report) -> None:
    """指し手が合法か確かめ、非合法手からあとを捨てる。"""
    board = cshogi.Board(g.sfen)
    for i, usi in enumerate(g.moves):
        m = board.move_from_usi(usi)
        if not m or not board.is_legal(m):
            g.error = f"{i + 1} 手目: 非合法手です ({usi})"
            g.moves = g.moves[:i]
            rep.add("in", "in_illegal")
            return
        board.push(m)


# sfen の最後の終局の語 (ShogiGUI は「... resign」のように書く) → (勝つ側 (stm: 手番側 / other: 手番でない側), 終局理由)
SFEN_TERMINAL = {"resign": ("other", "resign"), "win": ("stm", "declaration"), "draw": ("draw", "draw"),
                 "rep_draw": ("draw", "repetition"), "timeout": ("other", "time_loss")}


def settle_mate(g: KGame, rep: Report, board=None) -> None:
    """最後の局面が詰んでいれば、終局理由を「詰み」にする。ShogiGUI・将棋所・floodgate は、詰まされた側の
    投了 (「投了」「%TORYO」) と書くことが多いので、どの形式から読んでも同じ終局理由になるようにする。
    勝敗が書いていなくても (sfen・中断した棋譜)、詰んでいれば詰まされた側の負けとする。"""
    if g.error is not None or g.result == "draw" or not g.moves:
        return
    if g.result != "unknown" and g.reason not in ("resign", "unknown", "mate"):
        return
    if board is None:  # 最後の局面 (読んだときの盤面がなければ作り直す)
        board = cshogi.Board(g.sfen)
        for u in g.moves:
            board.push_usi(u)
    if not board.is_game_over():
        return
    winner = 1 - board.turn
    if g.result == "unknown":
        set_result(g, winner, "mate")
        rep.add("in", "in_mate_set")
    elif g.winner == winner:
        g.reason = "mate"


def read_sfen(path: Path, cfg: argparse.Namespace, rep: Report) -> Iterator[KGame]:
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        n = 0
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            n += 1
            g = KGame(source=f"{path}#{n}")
            try:
                parsed = parse_position_line(s)
                if parsed is None:
                    continue
                g.sfen, g.moves = parsed
                cshogi.Board(g.sfen)  # 局面が読めるか
            except (KifuError, ValueError) as e:
                g.error = str(e)
                g.moves = []
                yield g
                continue
            term = g.moves.pop() if g.moves and g.moves[-1] in SFEN_TERMINAL else None
            check_moves(g, rep)
            if term is not None and g.error is None:
                board = cshogi.Board(g.sfen)
                for u in g.moves:
                    board.push_usi(u)
                set_winner_rel(g, *SFEN_TERMINAL[term], board.turn)
            settle_mate(g, rep)
            if g.result == "unknown":
                rep.add("in", "in_no_result")
            yield g


JSONL_PLY_KEYS = ("ply", "move", "score", "time_ms", "comments", "candidates")


def read_kifujsonl(path: Path, cfg: argparse.Namespace, rep: Report) -> Iterator[KGame]:
    wanted = set(cfg.game) if cfg.game else None
    bad = 0
    with open(path, "rb", buffering=1 << 20) as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            if wanted is not None and (mg := re.match(rb'^\{"game": (-?\d+), ', line)) and int(mg.group(1)) not in wanted:
                continue
            try:
                d = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                log.warning("%s の %d 行目を読めないので飛ばします: %s", path, lineno, e)
                continue
            if not isinstance(d, dict) or "position" not in d:
                bad += 1
                if bad <= 3:
                    log.warning("%s の %d 行目は棋譜の形 (\"position\" の欄) ではないので飛ばします", path, lineno)
                continue
            if wanted is not None and d.get("game") not in wanted:
                continue
            g = KGame(source=f"{path}#{lineno}", game_no=d.get("game"))
            try:
                g.sfen, g.moves = parse_position_line(d["position"]) or (STARTPOS, [])
            except KifuError as e:
                g.error = str(e)
                yield g
                continue
            plies = d.get("plies") or []
            if not g.moves:  # kifu_to_psv.py の JSONL は "position" に指し手がなく、plies に並ぶ
                g.moves = [p["move"] for p in plies if p.get("move") and p["move"] not in ("resign", "win", "")]
            check_moves(g, rep)
            win = d.get("winner")
            set_result(g, {"black": BLACK, "white": WHITE}.get(win), d.get("reason", "unknown"), draw=win == "draw")
            g.reason_guessed = bool(d.get("reason_guessed"))
            if isinstance(d.get("rates"), list) and len(d["rates"]) == 2:
                g.rates = [None if r is None else float(r) for r in d["rates"]]
            g.names = [d.get("black") or d.get("black_engine") or "", d.get("white") or d.get("white_engine") or ""]
            g.headers = [(k, v) for k, v in d.get("headers", [])]
            if d.get("time_control") and not any(k == "持ち時間" for k, _ in g.headers):
                g.headers.append(("持ち時間", d["time_control"]))
            g.end_comments = list(d.get("end_comments", []))
            g.engines = [(int(i), str(name)) for i, name in d.get("engines", [])]
            g.pre_comments = list(d.get("pre_comments", []))
            g.opponent = int(d.get("opponent", 0))
            if d.get("comments0"):
                g.comments[0] = list(d["comments0"])
            start = g.start_ply
            for p in plies:
                k = p.get("ply", start) - start
                if k < 0 or k > len(g.moves):
                    continue
                if p.get("score") is not None:
                    g.scores[k] = int(p["score"])
                if p.get("time_ms") is not None:
                    g.times[k] = int(p["time_ms"])
                if p.get("comments"):
                    g.comments.setdefault(k, []).extend(p["comments"])
                if p.get("candidates") is not None:
                    g.candidates[k] = [(u, int(v)) for u, v in p["candidates"]]
                ex = {key: v for key, v in p.items() if key not in JSONL_PLY_KEYS
                      and not (key in ("play", "analyses") and not v)}
                if k == len(g.moves) and p.get("move") in ("resign", "win") or (k == len(g.moves) and p.get("written")):
                    g.final_record = True
                if any(v is not None for key, v in ex.items() if key != "written") or ex.get("written") is False:
                    g.extra[k] = ex
            yield g
    if bad > 3:
        log.warning("%s の、棋譜の形ではない行は全部で %d 行ありました", path, bad)


# ---------------------------------------------------------------------------
# psv / hcpe / hcpe3 / pack を読む
# ---------------------------------------------------------------------------


def iter_records(path: Path, st: struct.Struct, start: int = 0, stop: int | None = None,
                 chunk: int = 1 << 16) -> Iterator[tuple]:
    """レコードを start 番目から stop 番目の手前まで返す。"""
    with open(path, "rb") as f:
        f.seek(start * st.size)
        left = None if stop is None else stop - start
        while left is None or left > 0:
            want = chunk if left is None else min(chunk, left)
            buf = f.read(want * st.size)
            n = len(buf) // st.size
            if n == 0:
                return
            yield from st.iter_unpack(buf[:n * st.size])
            if left is not None:
                left -= n


def finish_chain(g: KGame, board, moved: bool, illegal: bool, rep: Report) -> KGame:
    if g.scores and not any(g.scores.values()):  # kifu_to_psv.py --score zero などの評価値なし
        g.scores.clear()
        rep.add("in", "in_zero_scores")
    if illegal:
        g.reason = "unknown"
        rep.add("in", "in_illegal")
    else:
        guess_reason(g, board, moved)
    rep.add("in", "in_reason_guessed")
    return g


def read_chain(path: Path, kind: str, cfg: argparse.Namespace, rep: Report,
               start: int = 0, stop: int | None = None) -> Iterator[KGame]:
    """psv / hcpe を、局面のつながりで 1 局ずつに分けて読む (start / stop はレコードの範囲。--jobs で分けて読むとき)。"""
    board = cshogi.Board()
    buf = np.zeros(32, dtype=np.uint8)
    cur: KGame | None = None
    moved = False
    last_ply = 0
    rec_ply: int | None = None  # 前のレコードの gamePly
    run_broken: str | None = None  # gamePly が増え続けている間 (psv_to_pack.py の 1 局) に壊れた所があったか
    pending: KGame | None = None
    n = 0
    st = PSV_STRUCT if kind == "psv" else HCPE_STRUCT
    for idx, rec in enumerate(iter_records(path, st, start, stop), start):
        if kind == "psv":
            pos, score, mv, ply, res, _ = rec
        else:
            pos, score, mv, res, _ = rec
            ply = None
        if pending is not None:  # 指し手のない局面・非合法手で終わった対局 (次のレコードを見てから返す)
            if ply is not None and ply > rec_ply and pending.final_record:
                pending.broken = pending.broken or "move0"  # 指し手 0 の局面の後にも gamePly が続いている
                run_broken = run_broken or "move0"
            yield pending
            pending = None
        if cur is not None:
            cont = False
            if moved and (ply is None or ply == last_ply + 1):
                (board.to_psfen if kind == "psv" else board.to_hcp)(buf)
                cont = buf.tobytes() == pos
                if not cont and ply is not None:
                    rep.add("in", "in_split")
            if not cont:
                if ply is not None and ply > rec_ply:
                    # gamePly が続いているのに局面がつながらない (局面の抜けなど): psv_to_pack.py と同じく、
                    # gamePly が増え続けている間を 1 局とみなし、その全体を壊れた対局とする
                    cur.broken = cur.broken or "chain"
                    run_broken = "chain"
                yield finish_chain(cur, board, moved, False, rep)
                cur = None
        arr = np.frombuffer(pos, dtype=np.uint8)
        if cur is None:
            if kind == "psv":
                board.set_psfen(arr)
            else:
                board.set_hcp(arr)
            parts = board.sfen().split()
            parts[3] = str(max(1, ply)) if ply is not None else "1"
            sfen = " ".join(parts)
            board.set_sfen(sfen)
            n += 1
            cur = KGame(source=f"{path}@{idx}", sfen=sfen)  # 対局の最初のレコードの番号 (0 から)
            if ply is not None and rec_ply is not None and ply <= rec_ply:
                run_broken = None  # gamePly が減った: 新しい対局
            cur.broken = run_broken
            if ply is None:
                rep.add("in", "in_ply_assumed")
            if kind == "psv":
                winner = None if res == 0 else (board.turn if res > 0 else 1 - board.turn)
            else:
                winner = {1: BLACK, 2: WHITE}.get(res)
            set_result(cur, winner, "unknown", draw=winner is None)
        elif kind == "psv" and cur.result_for(board.turn) != res:
            rep.add("in", "in_result_mismatch")
            cur.broken = run_broken = "result"
        rec_ply = ply
        k = len(cur.moves)
        cur.scores[k] = score
        moved = illegal = False
        if mv:
            m = board.move_from_psv(mv) if kind == "psv" else board.move_from_move16(mv)
            if m and board.is_legal(m):
                cur.moves.append(cshogi.move_to_usi(m))
                board.push(m)
                moved = True
                last_ply = ply or 0
            else:
                illegal = True
                cur.error = f"{k + 1} 手目: 非合法手です"
                cur.broken = run_broken = "illegal"
        if not moved:
            if not illegal:
                cur.final_record = True  # 指し手のない最後の局面 (投了の局面など)
            pending = finish_chain(cur, board, False, illegal, rep)
            cur = None
    if pending is not None:
        yield pending
    if cur is not None:
        yield finish_chain(cur, board, moved, False, rep)


def read_hcpe3(path: Path, cfg: argparse.Namespace, rep: Report) -> Iterator[KGame]:
    board = cshogi.Board()
    n = 0
    with open(path, "rb", buffering=1 << 20) as f:
        while True:
            head = f.read(HCPE3_HEAD.size)
            if len(head) < HCPE3_HEAD.size:
                if head:
                    log.warning("%s の末尾 %d バイトは途中で切れた対局なので読みません", path, len(head))
                return
            hcp, move_num, result, opponent = HCPE3_HEAD.unpack(head)
            n += 1
            board.set_hcp(np.frombuffer(hcp, dtype=np.uint8))
            g = KGame(source=f"{path}#{n}", sfen=board.sfen().rsplit(" ", 1)[0] + " 1", opponent=opponent)
            board.set_sfen(g.sfen)
            rep.add("in", "in_ply_assumed")
            for k in range(move_num):
                mi = f.read(HCPE3_MOVE.size)
                if len(mi) < HCPE3_MOVE.size:
                    raise KifuError(f"{path}: 対局 {n} が途中で切れています")
                sel, ev, cn = HCPE3_MOVE.unpack(mi)
                raw = f.read(HCPE3_CAND.size * cn)
                cands = list(HCPE3_CAND.iter_unpack(raw)) if cn else []
                if g.error is not None:
                    continue
                g.scores[k] = ev
                m = board.move_from_move16(sel)
                if not m or not board.is_legal(m):
                    g.error = f"{k + 1} 手目: 非合法手です"
                    rep.add("in", "in_illegal")
                    continue
                if not (cn == 1 and cands[0] == (sel, 1)):  # 指した手 1 つ (訪問回数 1) は、ないのと同じ
                    g.candidates[k] = [(cshogi.move_to_usi(board.move_from_move16(c)), v) for c, v in cands]
                g.moves.append(cshogi.move_to_usi(m))
                board.push(m)
            base = result & 3
            winner = {1: BLACK, 2: WHITE}.get(base)
            set_result(g, winner, "unknown", draw=winner is None)
            if result & HCPE3_SENNICHITE:
                g.reason = "repetition" if winner is None else "perpetual_check"
            elif result & HCPE3_NYUGYOKU:
                g.reason = "declaration"
            elif result & HCPE3_MAXMOVE:
                g.reason = "max_moves"
            else:
                guess_reason(g, board, bool(g.moves))
                rep.add("in", "in_reason_guessed")
            if g.scores and not any(g.scores.values()):
                g.scores.clear()
                rep.add("in", "in_zero_scores")
            yield g


def read_pack(path: Path, cfg: argparse.Namespace, rep: Report) -> Iterator[KGame]:
    data = path.read_bytes() if path.stat().st_size < (1 << 31) else None
    if data is None:
        raise KifuError(f"{path} は 2 GiB を超えるので読めません (分けてから変換してください)")
    board = cshogi.Board()
    p, n, size = 0, 0, len(data)
    while p < size:
        flag = data[p]
        if flag == 0:
            if p + 35 > size:
                break
            board.set_hcp(np.frombuffer(data[p + 1:p + 33], dtype=np.uint8))
            ply = struct.unpack_from("<H", data, p + 33)[0]
            sfen = board.sfen().rsplit(" ", 1)[0] + f" {max(1, ply)}"
            p += 35
        elif flag == 1:
            sfen = STARTPOS
            p += 1
        else:
            log.warning("%s の %d バイト目からは .pack の対局ではないので読みません", path, p)
            return
        board.set_sfen(sfen)
        n += 1
        g = KGame(source=f"{path}#{n}", sfen=sfen)
        ended = False
        while p + 3 <= size:
            m16 = struct.unpack_from("<H", data, p)[0]
            if (m16 & 0x7F) == ((m16 >> 7) & 0x7F):  # 終局マーカー (from == to)
                res = m16 & 0x7F
                reason = PACK_REASON_NAME.get(data[p + 2], "unknown")
                set_result(g, {1: BLACK, 2: WHITE}.get(res), reason, draw=res == 0)
                p += 3
                ended = True
                break
            if p + 4 > size:
                break
            ev = struct.unpack_from("<h", data, p + 2)[0]
            p += 4
            if g.error is not None:
                continue
            k = len(g.moves)
            if ev != PACK_NO_SCORE:
                g.scores[k] = ev
            m = board.move_from_move16(m16)
            if not m or not board.is_legal(m):
                g.error = f"{k + 1} 手目: 非合法手です"
                rep.add("in", "in_illegal")
                continue
            g.moves.append(cshogi.move_to_usi(m))
            board.push(m)
        if not ended:
            log.warning("%s の最後の対局 (%d 局目) は途中で切れているので読みません", path, n)
            return
        if g.reason == "unknown" and g.result != "unknown":
            guess_reason(g, board, bool(g.moves))
            rep.add("in", "in_reason_guessed")
        yield g


def read_text_kifu(path: Path | str, kind: str, cfg: argparse.Namespace, rep: Report,
                   data: bytes | None = None) -> Iterator[KGame]:
    """KIF / KIFU / KI2 / KI2U / CSA を読む。data があればそれを (圧縮ファイルの中のファイル。path は表示用の名前)。"""
    text = decode_text(Path(path).read_bytes() if data is None else data, cfg.encoding_in)
    parser = {"kif": parse_kif, "kifu": parse_kif, "ki2": parse_ki2, "ki2u": parse_ki2, "csa": parse_csa}[kind]
    for g in parser(text, str(path), cfg, rep):
        if g.error is not None:
            rep.add("in", "in_illegal")
        if g.result == "unknown":
            rep.add("in", "in_no_result")
        yield g


def read_games(path: Path, kind: str, cfg: argparse.Namespace, rep: Report,
               start: int = 0, stop: int | None = None) -> Iterator[KGame]:
    if kind in KIFU_TEXT:
        return read_text_kifu(path, kind, cfg, rep)
    if kind in ("psv", "hcpe"):
        return read_chain(path, kind, cfg, rep, start, stop)
    return {"sfen": read_sfen, "kifujsonl": read_kifujsonl, "hcpe3": read_hcpe3, "pack": read_pack}[kind](
        path, cfg, rep)


# ---------------------------------------------------------------------------
# KIF / KI2 / CSA の表記 (kifujsonl_to_kif.py と同じ)
# ---------------------------------------------------------------------------

PAWN, LANCE, KNIGHT, SILVER, BISHOP, ROOK, GOLD, KING = range(1, 9)
PROMOTE = 8
SFEN_PIECE = {"P": PAWN, "L": LANCE, "N": KNIGHT, "S": SILVER, "B": BISHOP, "R": ROOK, "G": GOLD, "K": KING}
ZEN = "０１２３４５６７８９"
KAN = "〇一二三四五六七八九"
MOVE_NAME = {PAWN: "歩", LANCE: "香", KNIGHT: "桂", SILVER: "銀", BISHOP: "角", ROOK: "飛", GOLD: "金",
             KING: "玉", PAWN + PROMOTE: "と", LANCE + PROMOTE: "成香", KNIGHT + PROMOTE: "成桂",
             SILVER + PROMOTE: "成銀", BISHOP + PROMOTE: "馬", ROOK + PROMOTE: "龍"}
BOD_NAME = {**MOVE_NAME, LANCE + PROMOTE: "杏", KNIGHT + PROMOTE: "圭", SILVER + PROMOTE: "全"}
HAND_ORDER = (ROOK, BISHOP, GOLD, SILVER, KNIGHT, LANCE, PAWN)
CSA_NAME = {PAWN: "FU", LANCE: "KY", KNIGHT: "KE", SILVER: "GI", BISHOP: "KA", ROOK: "HI", GOLD: "KI", KING: "OU",
            PAWN + PROMOTE: "TO", LANCE + PROMOTE: "NY", KNIGHT + PROMOTE: "NK", SILVER + PROMOTE: "NG",
            BISHOP + PROMOTE: "UM", ROOK + PROMOTE: "RY"}
CS_TYPE = {1: PAWN, 2: LANCE, 3: KNIGHT, 4: SILVER, 5: BISHOP, 6: ROOK, 7: GOLD, 8: KING,
           9: PAWN + PROMOTE, 10: LANCE + PROMOTE, 11: KNIGHT + PROMOTE, 12: SILVER + PROMOTE,
           13: BISHOP + PROMOTE, 14: ROOK + PROMOTE}
MARK = ("▲", "△")
TIME0 = "( 0:00/00:00:00)"


def kanji_num(n: int) -> str:
    return KAN[n] if n < 10 else "十" + (KAN[n - 10] if n > 10 else "")


class KifBoard:
    """KIF / CSA の表記に必要なだけの盤面 (合法性は確かめない)。升は (筋, 段) で 1 始まり。"""

    def __init__(self, sfen: str) -> None:
        toks = sfen.split()
        self.board: dict[tuple[int, int], tuple[int, int]] = {}
        for r, row in enumerate(toks[0].split("/"), 1):
            f = 9
            promoted = False
            for ch in row:
                if ch.isdigit():
                    f -= int(ch)
                elif ch == "+":
                    promoted = True
                else:
                    self.board[(f, r)] = (BLACK if ch.isupper() else WHITE,
                                          SFEN_PIECE[ch.upper()] + (PROMOTE if promoted else 0))
                    f -= 1
                    promoted = False
        self.turn = BLACK if toks[1] == "b" else WHITE
        self.hands = [dict.fromkeys(HAND_ORDER, 0), dict.fromkeys(HAND_ORDER, 0)]
        if toks[2] != "-":
            n = 0
            for ch in toks[2]:
                if ch.isdigit():
                    n = n * 10 + int(ch)
                    continue
                self.hands[BLACK if ch.isupper() else WHITE][SFEN_PIECE[ch.upper()]] += n or 1
                n = 0
        self.ply = int(toks[3]) if len(toks) > 3 else 1
        self.last_to: tuple[int, int] | None = None

    def clone(self) -> "KifBoard":
        c = KifBoard.__new__(KifBoard)
        c.board = dict(self.board)
        c.turn = self.turn
        c.hands = [dict(h) for h in self.hands]
        c.ply = self.ply
        c.last_to = self.last_to
        return c

    def kif_move(self, usi: str) -> str:
        to = (int(usi[2]), ord(usi[3]) - ord("a") + 1)
        dest = "同　" if to == self.last_to else ZEN[to[0]] + KAN[to[1]]
        if usi[1] == "*":
            pt = SFEN_PIECE[usi[0]]
            self.hands[self.turn][pt] -= 1
            self.board[to] = (self.turn, pt)
            text = ZEN[to[0]] + KAN[to[1]] + MOVE_NAME[pt] + "打"
        else:
            frm = (int(usi[0]), ord(usi[1]) - ord("a") + 1)
            promote = usi.endswith("+")
            color, pt = self.board.pop(frm)
            captured = self.board.get(to)
            if captured:
                cpt = captured[1]
                self.hands[self.turn][cpt - PROMOTE if cpt > KING else cpt] += 1
            self.board[to] = (color, pt + PROMOTE if promote else pt)
            # ShogiGUI と同じく「不成」は書かない (KIF は移動元があるので区別できる)
            text = f"{dest}{MOVE_NAME[pt]}{'成' if promote else ''}({frm[0]}{frm[1]})"
        self.last_to = to
        self.turn ^= 1
        self.ply += 1
        return text

    def csa_move(self, usi: str) -> str:
        sign = "+" if self.turn == BLACK else "-"
        to = (int(usi[2]), ord(usi[3]) - ord("a") + 1)
        if usi[1] == "*":
            return f"{sign}00{to[0]}{to[1]}{CSA_NAME[SFEN_PIECE[usi[0]]]}"
        frm = (int(usi[0]), ord(usi[1]) - ord("a") + 1)
        pt = self.board[frm][1] + (PROMOTE if usi.endswith("+") else 0)
        return f"{sign}{frm[0]}{frm[1]}{to[0]}{to[1]}{CSA_NAME[pt]}"

    def csa_position(self, alpha_hands: bool = False) -> list[str]:
        """floodgate と同じく、平手でも P1〜P9 で書く。alpha_hands: 持ち駒を FU GI HI … の順に (floodgate の終局図)。"""
        lines = []
        for r in range(1, 10):
            row = ""
            for f in range(9, 0, -1):
                pc = self.board.get((f, r))
                row += " * " if pc is None else ("+" if pc[0] == BLACK else "-") + CSA_NAME[pc[1]]
            lines.append(f"P{r}{row}")
        order = sorted(HAND_ORDER, key=lambda pt: CSA_NAME[pt]) if alpha_hands else HAND_ORDER
        for c, sign in ((BLACK, "+"), (WHITE, "-")):
            items = "".join(f"00{CSA_NAME[pt]}" * n for pt in order if (n := self.hands[c][pt]))
            if items:
                lines.append(f"P{sign}{items}")
        lines.append("+" if self.turn == BLACK else "-")
        return lines

    def is_hirate(self) -> bool:
        return self.board == KifBoard(STARTPOS).board and self.turn == BLACK and not any(
            any(h.values()) for h in self.hands)

    def bod(self) -> list[str]:
        def hand(c: int) -> str:
            items = [BOD_NAME[pt] + (kanji_num(n) if n > 1 else "") for pt in HAND_ORDER if (n := self.hands[c][pt])]
            return "　".join(items) + "　" if items else "なし"

        lines = [f"後手の持駒：{hand(WHITE)}", "  ９ ８ ７ ６ ５ ４ ３ ２ １", "+---------------------------+"]
        for r in range(1, 10):
            cells = ""
            for f in range(9, 0, -1):
                pc = self.board.get((f, r))
                cells += " ・" if pc is None else ("v" if pc[0] == WHITE else " ") + BOD_NAME[pc[1]]
            lines.append(f"|{cells}|{KAN[r]}")
        lines += ["+---------------------------+", f"先手の持駒：{hand(BLACK)}"]
        if self.turn == WHITE:
            lines.append("後手番")
        return lines


def ki2_text(cboard, m: int, last_to: int | None) -> str:
    """cshogi の指し手を KI2 の表記にする (kifujsonl_to_kif.py と同じ区別のしかた)。"""
    cs = cshogi
    to = cs.move_to(m)
    f, r = to // 9 + 1, to % 9 + 1
    dest = "同" if last_to == to else ZEN[f] + KAN[r]
    mark = MARK[cboard.turn]
    legal = list(cboard.legal_moves)
    if cs.move_is_drop(m):
        pt = CS_HAND_TYPE[cs.move_drop_hand_piece(m)]
        board_can = any(not cs.move_is_drop(x) and cs.move_to(x) == to
                        and CS_TYPE[cboard.piece(cs.move_from(x)) & 15] == pt for x in legal)
        return ki2_join(mark, dest, MOVE_NAME[pt] + ("打" if board_can else ""))
    frm = cs.move_from(m)
    pt = CS_TYPE[cboard.piece(frm) & 15]
    promo = cs.move_is_promotion(m)
    other = cboard.move_from_usi(cs.move_to_usi(m)[:4] + ("" if promo else "+"))
    suffix = "成" if promo else ("不成" if other and cboard.is_legal(other) else "")
    cands = [x for x in legal if not cs.move_is_drop(x) and cs.move_to(x) == to
             and CS_TYPE[cboard.piece(cs.move_from(x)) & 15] == pt and cs.move_is_promotion(x) == promo]
    mods = ""
    if len(cands) > 1:
        fwd = -1 if cboard.turn == BLACK else 1

        def dy(x: int) -> int:
            return (to % 9 - cs.move_from(x) % 9) * fwd

        def fl(x: int) -> int:
            return cs.move_from(x) // 9

        def vert(x: int) -> str:
            return "上" if dy(x) > 0 else ("引" if dy(x) < 0 else "寄")

        same_v = [x for x in cands if vert(x) == vert(m)]
        right = min if cboard.turn == BLACK else max
        left = max if cboard.turn == BLACK else min
        fs_all = [fl(x) for x in cands]
        fs_v = [fl(x) for x in same_v]
        if len(same_v) == 1:
            mods = vert(m)
        elif pt not in (BISHOP + PROMOTE, ROOK + PROMOTE) and fl(m) == to // 9 and dy(m) > 0 \
                and sum(1 for x in cands if fl(x) == to // 9 and dy(x) > 0) == 1:
            mods = "直"
        elif fs_all.count(fl(m)) == 1 and fl(m) in (right(fs_all), left(fs_all)):
            mods = "右" if fl(m) == right(fs_all) else "左"
        elif fs_v.count(fl(m)) == 1 and fl(m) in (right(fs_v), left(fs_v)):
            mods = ("右" if fl(m) == right(fs_v) else "左") + vert(m)
        else:
            raise KifuError(f"KI2 で区別できない指し手です ({cs.move_to_usi(m)})")
    return ki2_join(mark, dest, MOVE_NAME[pt] + mods + suffix)


def ki2_join(mark: str, dest: str, rest: str) -> str:
    """ShogiGUI と同じく、「同」の後ろが 1 文字なら全角の空白を入れる (「同　歩」「同銀引」「同成桂」「同飛成」)。"""
    return mark + dest + ("　" if dest == "同" and len(rest) == 1 else "") + rest


def kif_time(ms: int | None, total_ms: int) -> str:
    if ms is None:
        return TIME0
    m, sec = divmod(ms // 1000, 60)
    h, rest = divmod(total_ms // 1000, 3600)
    return f"({m:2d}:{sec:02d}/{h:02d}:{rest // 60:02d}:{rest % 60:02d})"


def end_info(g: KGame, last: int, turn: int) -> tuple[str, str]:
    """終局の (KIF の終局の指し手, 「まで…」の行)。last は最後に指した手の手数、turn は終局の局面の手番。"""
    reason = g.reason
    win_side = {"black": "先手", "white": "後手"}.get(g.result)
    table = {
        "resign": ("投了", f"まで{last}手で{win_side}の勝ち"),
        "declaration": ("入玉勝ち", f"まで{last}手で入玉宣言により{win_side}の勝ち"),
        # 詰み: ShogiGUI・floodgate と同じく、詰まされた側の投了として書く
        "mate": ("投了", f"まで{last}手で{win_side}の勝ち"),
        "perpetual_check": ("千日手", f"まで{last}手で連続王手の千日手により{win_side}の勝ち"),
        "repetition": ("千日手", f"まで{last}手で千日手"),
        "max_moves": ("持将棋", f"まで{last}手で最大手数により持将棋"),
        "jishogi": ("持将棋", f"まで{last}手で持将棋"),
        "draw": ("中断", f"まで{last}手で引き分け"),
        "time_loss": ("切れ負け", f"まで{last}手で時間切れにより{win_side}の勝ち"),
        "illegal": ("反則勝ち" if g.winner == turn else "反則負け",
                    f"まで{last}手で反則により{win_side}の勝ち"),
    }
    term, summary = table.get(reason, ("中断", f"まで{last}手で中断"))
    if g.result in ("black", "white") and reason not in table:
        term, summary = "投了", f"まで{last}手で{win_side}の勝ち"  # 勝敗はあるが理由の分からない対局
    if g.result == "draw" and reason not in table:
        term, summary = "中断", f"まで{last}手で引き分け"  # 理由の分からない引き分け (「まで…」の行で引き分けとわかる)
    if win_side is None and "勝ち" in summary:
        summary = f"まで{last}手で{term}"
    return term, summary


TIMED_END = ("resign", "declaration", "time_loss")


def is_selfplay_extra(ex: dict | None) -> bool:
    """yo_selfplay_psv.py の解析値 (解析ごとの評価値・採用の仕方) があるか。"""
    return bool(ex) and bool(ex.get("analyses") or ex.get("from"))


def has_selfplay(g: KGame) -> bool:
    return any(is_selfplay_extra(ex) for ex in g.extra.values())


def info_time(ms: int | None) -> str:
    """ShogiGUI の「時間 00:01.0」。"""
    m, rest = divmod(ms or 0, 60000)
    return f"{m:02d}:{rest // 1000:02d}.{rest % 1000 // 100}"


def engine_line(head: str, info: dict | None, usi: str, turn: int, pv: str) -> str:
    """ShogiGUI の「**対局 候補1 時間 00:01.0 深さ 17/33 ノード数 2548167 評価値 2↓ 読み筋 ▲２六歩(27) …」の行。
    usi は手番 turn から見た評価値 (書くのは先手から見た値)、pv は表記にした読み筋 (各手の後ろに空白)。"""
    info = info or {}
    return (f"{head} 候補{info.get('multipv', 1)} 時間 {info_time(info.get('time_ms'))} 深さ {info.get('depth', '0')} "
            f"ノード数 {info.get('nodes', 0)} 評価値 {kif_score_text(usi, turn)} 読み筋 {pv}")


def ana_head(info: dict) -> str:
    return f"**解析 {info.get('engine', 0)} {'○' if info.get('match') else ''}"


def raw_pv(info: dict, kind: str) -> str | None:
    """読み解けなかった読み筋を、読んだときと同じ表記に書くときの元の文字列。"""
    pt = info.get("pv_text")
    return pt[1] if pt and pt[0] == kind else None


def pv_kif(board: KifBoard, pv: list[str]) -> str:
    """読み筋 (USI) を ShogiGUI の表記「▲２六歩(27) △同　歩(23) 」にする (board は書き換える)。"""
    out = []
    for u in pv:
        mark = MARK[board.turn]
        if u in ("resign", "win"):
            out.append(f"{mark}{'投了' if u == 'resign' else '入玉勝ち'} ")
            break
        try:
            out.append(f"{mark}{board.kif_move(u)} ")
        except (KeyError, ValueError, IndexError):
            break
    return "".join(out)


def pv_csa(board: KifBoard, pv: list[str]) -> str:
    """読み筋 (USI) を CSA の「+2726FU -3334FU」にする (board は書き換える)。"""
    out = []
    for u in pv:
        if u in ("resign", "win"):
            out.append("%TORYO" if u == "resign" else "%KACHI")
            break
        try:
            out.append(board.csa_move(u))
            board.kif_move(u)
        except (KeyError, ValueError, IndexError):
            break
    return " ".join(out)


ADOPT_LABEL = {"play": "対局時", "mean": "勝率平均", "mate": "詰み優先"}


def score_comments(g: KGame, k: int, board: KifBoard, csa: bool = False) -> list[str]:
    """局面 k (board) の評価値・解析の行 (KIF / KI2 は先頭の * も含む。csa なら CSA の「'」の後ろの形)。"""
    ex = g.extra.get(k)
    v = g.scores.get(k)
    turn = board.turn
    pv_of = pv_csa if csa else pv_kif
    if not is_selfplay_extra(ex):
        if ex and ex.get("ana"):
            return [engine_line(ana_head(a), a, a["score"], turn,
                                (r + " ") if (r := raw_pv(a, "csa" if csa else "kif")) is not None
                                else pv_of(board.clone(), a.get("pv") or []))
                    for a in ex["ana"]]
        if v is None:
            return []
        return [engine_line("**解析 0 ", None, value_usi(v), turn, "")]
    lines = []
    for i, sc in enumerate(ex.get("analyses") or []):
        if sc:
            lines.append(engine_line(f"**解析 {i} ", None, sc, turn, ""))
    src = ex.get("from") or ""
    if v is None:
        lines.append("*採用 なし (詰ます詰みと詰まされる詰みが食い違ったため書き出さない)" if src == "mate_conflict"
                     else "*採用 なし (評価値が取れなかった局面)")
    else:
        conflict = src.startswith("conflict:")
        src = src.removeprefix("conflict:")
        label = ADOPT_LABEL.get(src) or (f"解析{src.removeprefix('analysis')}回目" if src.startswith("analysis")
                                         else "入力")
        if conflict:
            label += " (詰みの食い違いで最後の詰みを採用)"
        bv = v if turn == BLACK else -v
        lines.append(f"*採用 {label} PSV値 {bv} (先手視点) {'書出' if ex.get('written', True) else '書出なし'}")
    return lines


def play_line(g: KGame, k: int, turn: int, before: KifBoard | None, default_pv: str) -> str | None:
    """局面 k (手番 turn。before は k + 1 手目を指す前の盤面) で指した手の探索の「**対局」の行 (なければ None)。"""
    ex = g.extra.get(k) or {}
    if not ex.get("play"):
        return None
    info = ex.get("play_info") or {}
    pv = info.get("pv")
    if (r := raw_pv(info, "kif")) is not None:
        text = r + " "
    else:
        text = pv_kif(before.clone(), pv) if pv and before is not None else default_pv
    return engine_line("**対局", info, ex["play"], turn, text)


def needs_before(g: KGame, k: int) -> bool:
    info = (g.extra.get(k) or {}).get("play_info") or {}
    return bool(info.get("pv")) and raw_pv(info, "kif") is None


def kif_head(g: KGame, board: KifBoard, ki2: bool = False) -> list[str]:
    """KIF / KI2 の対局の情報と開始局面 (ShogiGUI と同じく、KI2 の平手は手合割の行を書かない)。"""
    out = [f"{k}：{v}" for k, v in g.headers]
    base = g.sfen.rsplit(" ", 1)[0]
    if board.is_hirate():
        if not ki2:
            out.append("手合割：平手")
    elif base in HANDICAP_OF and g.start_ply == 1:
        out.append(f"手合割：{HANDICAP_OF[base]}")
    else:
        out += board.bod()
        if g.start_ply > 1:
            out.append(f"手数＝{g.start_ply - 1}")
    return out + [f"先手：{g.names[0]}", f"後手：{g.names[1]}"]


def head_marks(g: KGame) -> list[str]:
    """解析のエンジンの行 (ShogiGUI の「**Engines 0 名前」) と、yo_selfplay の局番号の行。"""
    if not has_selfplay(g):
        return [f"**Engines {i} {name}" for i, name in g.engines]
    n_passes = max((len(ex.get("analyses") or []) for ex in g.extra.values()), default=0)
    out = [f"**Engines {k} YaneuraOu 解析{k + 1}回目" for k in range(n_passes)]
    if g.game_no is not None:
        out.append(f"*game {g.game_no}  終局理由 {g.reason}")
    return out


def game_to_kif(g: KGame) -> list[str]:
    board = KifBoard(g.sfen)
    # 手数 = gamePly (局面図から始まる対局は「手数＝N」の行を書き、N + 1 手目から数える)
    out = kif_head(g, board) + ["手数----指手---------消費時間--"] + head_marks(g)
    out += score_comments(g, 0, board) + ["*" + c for c in g.pre_comments + g.comments.get(0, [])]
    total = [0, 0]

    def time_of(k: int, turn: int) -> str:
        ms = g.times.get(k)
        if ms is None:
            return TIME0 if not g.times else kif_time(0, total[turn])
        total[turn] += ms
        return kif_time(ms, total[turn])

    for k, usi in enumerate(g.moves):
        ply, turn = board.ply, board.turn
        before = board.clone() if needs_before(g, k) else None
        text = board.kif_move(usi)
        out.append(f"{ply:4d} {text.ljust(15)}{time_of(k, turn)}")
        if (line := play_line(g, k, turn, before, f"{MARK[turn]}{text} ")) is not None:
            out.append(line)
        out += score_comments(g, k + 1, board) + ["*" + c for c in g.comments.get(k + 1, [])]
    n = board.ply
    term, summary = end_info(g, n - 1, board.turn)
    n_moves = len(g.moves)
    out.append(f"{n:4d} {term.ljust(15)}{time_of(n_moves, board.turn)}")
    if (line := play_line(g, n_moves, board.turn, board, f"{MARK[board.turn]}{term} ")) is not None:
        out.append(line)
    out += ["*" + c for c in g.end_comments]
    out.append(summary)
    return out


def game_to_ki2(g: KGame) -> list[str]:
    board = KifBoard(g.sfen)
    cboard = cshogi.Board(g.sfen)
    out = kif_head(g, board, ki2=True) + head_marks(g)
    out += score_comments(g, 0, board) + ["*" + c for c in g.pre_comments + g.comments.get(0, [])]
    row: list[str] = []
    last_to = None
    for k, usi in enumerate(g.moves):
        turn = board.turn
        before = board.clone() if needs_before(g, k) else None
        m = cboard.move_from_usi(usi)
        text = ki2_text(cboard, m, last_to)
        cboard.push(m)
        kif_text = board.kif_move(usi)
        last_to = cshogi.move_to(m)
        row.append(text)
        comments = []
        # 対局の行の読み筋は KIF の表記 (ShogiGUI と同じ)
        if (line := play_line(g, k, turn, before, f"{text[0]}{kif_text} ")) is not None:
            comments.append(line)
        comments += score_comments(g, k + 1, board) + ["*" + c for c in g.comments.get(k + 1, [])]
        if comments or len(row) >= 6:
            out.append("　".join(row))
            out += comments
            row = []
    if row:
        out.append("　".join(row))
    # KI2 は「まで…」の行だけで終局を表す。終局の行の対局の評価値とコメントは、ShogiGUI と同じく「まで…」の前に書く
    term, summary = end_info(g, board.ply - 1, board.turn)
    if (line := play_line(g, len(g.moves), board.turn, board, f"{MARK[board.turn]}{term} ")) is not None:
        out.append(line)
    out += ["*" + c for c in g.end_comments]
    out.append(summary)
    return out


# 終局の指し手と floodgate の summary の語 (詰みは floodgate と同じく、詰まされた側の投了として書く)
CSA_END = {"resign": ("%TORYO", "toryo"), "mate": ("%TORYO", "toryo"), "declaration": ("%KACHI", "kachi"),
           "time_loss": ("%TIME_UP", "time up"), "repetition": ("%SENNICHITE", "sennichite"),
           "perpetual_check": ("%SENNICHITE", "oute_sennichite"), "max_moves": ("%MAX_MOVES", "max_moves"),
           "jishogi": ("%JISHOGI", "jishogi"), "draw": ("%HIKIWAKE", "hikiwake"),
           "illegal": ("%ILLEGAL_MOVE", "illegal move"), "abort": ("%CHUDAN", "abnormal")}


# floodgate が局面の前に書く対局条件のコメント (CSA プロトコルの Game_Summary の項目)
STAR_BLACK_MARK = "'*対局の評価値は先手視点"  # yo_selfplay の解析値を書いた CSA の「'**」が先手視点である印
RE_CSA_PRE = re.compile(r"^(Max_Moves|Least_Time_Per_Move|Increment|Time_Unit|Total_Time|Byoyomi|Delay|Time_Roundup):")


def star_value(usi: str, turn: int) -> int:
    """手番 turn から見た USI の評価値を、floodgate の「'**」の値 (先手から見た値。詰みは ±(32000 - 手数)) にする。"""
    v = usi_score_value(usi) or 0
    return v if turn == BLACK else -v


def game_to_csa(g: KGame) -> list[str]:
    """floodgate と同じ形の CSA。指した手の探索の評価値 (先手から見た値) と読み筋 (次の手から) は「'** 値 読み筋」、
    ShogiGUI の解析は「'*解析 0 ○ 候補1 … 読み筋 +2726FU …」(読み筋は CSA の表記) にする。"""
    board = KifBoard(g.sfen)
    selfplay = has_selfplay(g)
    has_play = any(ex.get("play") for ex in g.extra.values())
    has_ana = any(ex.get("ana") for ex in g.extra.values())
    # 対局時の評価値も解析もない (psv などからの変換) なら、局面の評価値を floodgate と同じ「'**」(指した後の局面の値) で書く
    scores_as_star = not selfplay and not has_play and not has_ana
    out = ["V2", f"N+{g.names[0]}", f"N-{g.names[1]}"]
    comments0 = g.comments.get(0, [])
    pre = g.pre_comments
    if not pre:  # KIF などから: floodgate の対局条件のコメント (Max_Moves など) は局面の前に戻す
        pre = [c for c in comments0 if RE_CSA_PRE.match(c)]
        comments0 = [c for c in comments0 if not RE_CSA_PRE.match(c)]
    out += ["'" + c for c in pre]
    marks = head_marks(g)
    if selfplay and g.game_no is not None and not any(k == "棋戦" for k, _ in g.headers):
        out.append(f"$EVENT:yo_selfplay_psv game {g.game_no}")  # kifujsonl_to_kif.py と同じ (読むときは捨てる)
    end_time = next((v for k, v in g.headers if k == "終了日時"), None)
    for k, v in g.headers:
        if k == "終了日時":
            continue  # floodgate と同じく、最後に「'$END_TIME:」で書く
        if k in KIF_TO_CSA:
            out.append(f"{KIF_TO_CSA[k]}:{v}")
        elif k.startswith("$"):
            out.append(f"{k}:{v}")
    out += [f"'{k}：{v}" for k, v in g.headers if k not in KIF_TO_CSA and not k.startswith("$")]
    out += board.csa_position()
    out += [f"'game {g.game_no} 終局理由 {g.reason}" for x in marks if x.startswith("*game")]
    out += ["'" + x[1:] for x in marks if not x.startswith("*game")]
    if selfplay and has_play:
        out.append(STAR_BLACK_MARK)
    if not scores_as_star or (0 in g.scores and not selfplay):
        out += ["'" + x[1:] for x in score_comments(g, 0, board, csa=True)]
    out += ["'" + c for c in comments0]
    for k, usi in enumerate(g.moves):
        turn = board.turn
        ex = g.extra.get(k) or {}
        out.append(board.csa_move(usi))
        board.kif_move(usi)
        if (t := g.times.get(k)) is not None:
            out.append(f"T{t // 1000}")
        if ex.get("play"):
            info = ex.get("play_info") or {}
            pv = info.get("pv") or []
            if (r := raw_pv(info, "csa_next")) is not None:
                rest = r
            else:
                rest = pv_csa(board.clone(), pv[1:]) if len(pv) > 1 and pv[0] == usi else ""
            out.append(f"'** {star_value(ex['play'], turn)}" + (f" {rest}" if rest else ""))
        elif scores_as_star and (v := g.scores.get(k + 1)) is not None:
            out.append(f"'** {v if board.turn == BLACK else -v}")
        if not scores_as_star:
            out += ["'" + x[1:] for x in score_comments(g, k + 1, board, csa=True)]
        out += ["'" + c for c in g.comments.get(k + 1, [])]
    special, kind = CSA_END.get(g.reason, ("%CHUDAN", "abnormal"))
    if g.result in ("black", "white") and g.reason not in CSA_END:
        special, kind = "%TORYO", "toryo"
    elif g.result == "draw" and g.reason not in CSA_END:
        special, kind = "%HIKIWAKE", "hikiwake"
    if g.reason == "illegal" and g.winner == board.turn:  # 手番でない側 (直前に指した側) の反則
        special = "%-ILLEGAL_ACTION" if board.turn == BLACK else "%+ILLEGAL_ACTION"
    out.append(special)
    if (t := g.times.get(len(g.moves))) is not None:
        out.append(f"T{t // 1000}")
    if (play := (g.extra.get(len(g.moves)) or {}).get("play")):
        out.append(f"'*対局 評価値 {kif_score_text(play, board.turn)} (先手視点)")
    out += ["'" + c for c in g.end_comments]
    out += ["'" + x for x in board.csa_position(alpha_hands=True)]  # floodgate と同じ終局の局面
    if special != "%CHUDAN":
        res = {"black": ("win", "lose"), "white": ("lose", "win")}.get(g.result, ("draw", "draw"))
        out.append(f"'summary:{kind}:{g.names[0] or 'sente'} {res[0]}:{g.names[1] or 'gote'} {res[1]}")
    if end_time is not None:
        out.append(f"'$END_TIME:{end_time}")
    return out


# ---------------------------------------------------------------------------
# psv / hcpe / hcpe3 / pack を書く
# ---------------------------------------------------------------------------




def walk(g: KGame) -> Iterator[tuple[int, object, int]]:
    """(局面の番号 k, その局面の cshogi の盤面, k 手目の cshogi の指し手) を順に返す (盤面は返した後に進める)。"""
    board = cshogi.Board(g.sfen)
    for k, usi in enumerate(g.moves):
        m = board.move_from_usi(usi)
        yield k, board, m
        board.push(m)


def teacher_rows(g: KGame, cfg: argparse.Namespace, final: bool) -> list[int]:
    """psv / hcpe に書く局面の番号 (--min-ply より前と、--skip-no-score の評価値のない局面を除く)。
    final: 指し手のない最後の局面 (psv の投了の局面など) も書くか。"""
    n = len(g.moves)
    rows = [k for k in range(n + (1 if final else 0))
            if g.start_ply + k >= cfg.min_ply and not (cfg.skip_no_score and k not in g.scores)]
    return rows


def game_to_psv(g: KGame, rows: list[int]) -> bytes:
    arr = np.zeros(32, dtype=np.uint8)
    want = set(rows)
    out = []
    start = g.start_ply
    n = len(g.moves)
    board = cshogi.Board(g.sfen)
    for k in range(n + 1):
        if k in want:
            board.to_psfen(arr)
            m16 = cshogi.move16_to_psv(cshogi.move16(board.move_from_usi(g.moves[k]))) if k < n else 0
            out.append(PSV_STRUCT.pack(arr.tobytes(), clamp16(g.scores.get(k, 0)), m16, min(start + k, 0xFFFF),
                                       g.result_for(board.turn), 0))
        if k < n:
            board.push_usi(g.moves[k])
    return b"".join(out)


def game_to_hcpe(g: KGame, rows: list[int]) -> bytes:
    arr = np.zeros(32, dtype=np.uint8)
    want = set(rows)
    res = {"black": 1, "white": 2}.get(g.result, 0)
    out = []
    for k, board, m in walk(g):
        if k in want:
            board.to_hcp(arr)
            out.append(HCPE_STRUCT.pack(arr.tobytes(), clamp16(g.scores.get(k, 0)), cshogi.move16(m), res, 0))
    return b"".join(out)


def game_to_hcpe3(g: KGame, cfg: argparse.Namespace) -> bytes:
    arr = np.zeros(32, dtype=np.uint8)
    cshogi.Board(g.sfen).to_hcp(arr)
    result = {"black": 1, "white": 2}.get(g.result, 0)
    if g.reason_guessed:
        pass  # 推し量った終局理由では印を付けない (入力の hcpe3 に印がなかったときも、これで元に戻る)
    elif g.reason in ("repetition", "perpetual_check"):
        result |= HCPE3_SENNICHITE
    elif g.reason == "declaration":
        result |= HCPE3_NYUGYOKU
    elif g.reason == "max_moves":
        result |= HCPE3_MAXMOVE
    out = bytearray(HCPE3_HEAD.pack(arr.tobytes(), len(g.moves), result, g.opponent & 0xFF))
    for k, board, m in walk(g):
        sel = cshogi.move16(m)
        if g.start_ply + k < cfg.min_ply:
            cands16 = []  # 候補手 0 = dlshogi はこの局面を学習に使わない
        elif (cands := g.candidates.get(k)) is None:
            cands16 = [(sel, 1)]
        else:
            cands16 = [(cshogi.move16(board.move_from_usi(u)), v) for u, v in cands]
        out += HCPE3_MOVE.pack(sel, clamp16(g.scores.get(k, 0)), len(cands16))
        for c, v in cands16:
            out += HCPE3_CAND.pack(c, min(v, 0xFFFF))
    return bytes(out)


def game_to_pack(g: KGame, cfg: argparse.Namespace) -> bytes:
    arr = np.zeros(32, dtype=np.uint8)
    cshogi.Board(g.sfen).to_hcp(arr)
    # 平手からでも start_flag 1 は使わない (本家の BulletOu は 1 の初期局面の角と飛車が入れ替わっているため)
    out = bytearray(b"\x00" + arr.tobytes() + struct.pack("<H", min(g.start_ply, 0xFFFF)))
    for k, _board, m in walk(g):
        v = g.scores.get(k)
        if v is None or g.start_ply + k < cfg.min_ply:
            v = PACK_NO_SCORE
        out += struct.pack("<Hh", cshogi.move16(m), clamp16(v) if v != PACK_NO_SCORE else v)
    res = {"black": 1, "white": 2}.get(g.result, 0)
    out += struct.pack("<HB", res | (res << 7), PACK_REASON.get(g.reason, 0))
    return bytes(out)


# ---------------------------------------------------------------------------
# 1 局を書き出す形にする (--jobs では子プロセスで行う)
# ---------------------------------------------------------------------------

# 形式ごとに書ける情報 (書けない情報は「変わった情報」に数える)
CAPS = {
    "kif": {"result", "reason", "score", "ply", "names", "headers", "times", "comments", "extra", "final"},
    "ki2": {"result", "reason", "score", "ply", "names", "headers", "comments", "extra", "final"},
    "csa": {"result", "reason", "score", "names", "headers", "times", "comments", "extra", "final"},
    "sfen": {"ply"},
    "psv": {"result", "score", "ply", "final_record"},
    "hcpe": {"result", "score"},
    "hcpe3": {"result", "score", "cand", "opponent"},
    "pack": {"result", "reason", "score", "ply"},
    "kifujsonl": {"result", "reason", "score", "ply", "names", "headers", "times", "comments", "extra", "final",
                  "cand", "opponent"},
}
CAPS["kifu"], CAPS["ki2u"] = CAPS["kif"], CAPS["ki2"]


def account(g: KGame, fmt: str, rep: Report, cfg: argparse.Namespace, rows: list[int] | None) -> None:
    """g を fmt に書くと消える情報・補う情報を数える。rows は psv / hcpe に書く局面。"""
    caps = CAPS[fmt]
    n = len(g.moves)
    if "result" not in caps and g.result != "unknown":
        rep.add(fmt, "result_lost")
    if "reason" in caps and g.reason_guessed and g.reason != "unknown" and fmt != "kifujsonl":
        rep.add(fmt, "reason_set")
    if "reason" not in caps and g.reason not in ("unknown", "abort") and not g.reason_guessed:
        if fmt == "hcpe3":
            if g.reason not in ("repetition", "perpetual_check", "declaration", "max_moves"):
                rep.add(fmt, "reason_partial")
        else:
            rep.add(fmt, "reason_lost")
    if "score" not in caps:
        rep.add(fmt, "score_lost", len(g.scores))
    else:
        if "final" not in caps and n in g.scores and not ("final_record" in caps and g.final_record):
            rep.add(fmt, "final_lost")
        if fmt in ("psv", "hcpe"):
            assert rows is not None
            if cfg.skip_no_score:
                rep.add(fmt, "score_skip", sum(1 for k in range(n) if k not in g.scores
                                               and g.start_ply + k >= cfg.min_ply))
            else:
                rep.add(fmt, "score_zero", sum(1 for k in rows if k not in g.scores))
            rep.add(fmt, "minply_skip", sum(1 for k in range(n) if g.start_ply + k < cfg.min_ply))
            if n == 0 and not rows:
                rep.add(fmt, "empty_lost")
        elif fmt == "hcpe3":
            rep.add(fmt, "score_zero", sum(1 for k in range(n) if k not in g.scores))
            rep.add(fmt, "minply_nocand", sum(1 for k in range(n) if g.start_ply + k < cfg.min_ply))
        elif fmt == "pack":
            rep.add(fmt, "score_none", sum(1 for k in range(n) if k not in g.scores))
            rep.add(fmt, "minply_none", sum(1 for k in range(n) if g.start_ply + k < cfg.min_ply and k in g.scores))
        if fmt in TEACHER:
            rep.add(fmt, "score_clamped", sum(1 for v in g.scores.values() if abs(v) > VALUE_MATE))
    if "ply" not in caps and g.start_ply != 1:
        rep.add(fmt, "ply_lost")
    if "names" not in caps and any(g.names):
        rep.add(fmt, "names_lost")
    if "names" in caps and fmt != "kifujsonl" and not any(g.names):
        rep.add(fmt, "names_empty")
    if "headers" not in caps and g.headers:
        rep.add(fmt, "headers_lost")
    if fmt == "csa" and any(k not in KIF_TO_CSA and not k.startswith("$") for k, _ in g.headers):
        rep.add(fmt, "headers_comment")
    if "times" not in caps and g.times:
        rep.add(fmt, "times_lost")
    if fmt in ("csa", "kif", "kifu") and any(t % 1000 for t in g.times.values()):
        rep.add(fmt, "times_rounded")
    if "comments" not in caps and (any(g.comments.values()) or g.end_comments):
        rep.add(fmt, "comments_lost")
    if "extra" not in caps and has_selfplay(g):
        rep.add(fmt, "extra_lost")
    elif "extra" not in caps and any(ex.get("play") or ex.get("ana") for ex in g.extra.values()):
        rep.add(fmt, "engine_lost")
    if fmt == "csa" and any(any(i.get(x) for x in ("time_ms", "nodes", "depth") if i.get(x) != "0")
                            for ex in g.extra.values() if (i := ex.get("play_info"))):
        rep.add(fmt, "engine_info_lost")
    if "cand" not in caps and g.candidates:
        rep.add(fmt, "cand_lost")
    if fmt == "hcpe3" and n and len(g.candidates) < n:
        rep.add(fmt, "cand_set")
    if "opponent" not in caps and g.opponent:
        rep.add(fmt, "opponent_lost")


@dataclass
class Rendered:
    """書き出す形にした 1 局 (子プロセスから親プロセスに渡す)。"""

    source: str
    status: str = "ok"  # "ok" / 書かない理由
    error: str | None = None
    game_no: int | None = None
    digest: bytes = b""
    items: dict[str, object] = field(default_factory=dict)  # 形式 → 書く中身 (行のリスト / 文字列 / bytes)
    positions: dict[str, int] = field(default_factory=dict)  # 形式 → 書いた局面の数
    notes: collections.Counter = field(default_factory=collections.Counter)  # 変わった情報 (この局の分)
    result: str = "unknown"
    reason: str = "unknown"
    conflict: bool = False
    agree: tuple[int, int] = (0, 0)  # コメントの評価値の符号と勝敗の向きが (一致した, 比べた) 局面の数
    scored: int = 0  # psv に書いた局面のうち評価値のあった数


STATUS_NAMES = {
    "error": "読めなかった (最初の手から読めない・非合法手の後にも指し手が続く)",
    "short": "手数が --min-moves より少ない",
    "pieces": "開始局面の駒が 40 枚でない (駒落ちの途中の局面・詰将棋など。--hirate-only)",
    "start": "開始局面が平手の初期局面でない (局面指定・途中から始まる対局。--hirate-start-only)",
    "time_control": "持ち時間が --time-control にない (棋戦名から持ち時間が分からない対局も)",
    "date": "対局日が --since / --until の範囲にない (対局日が分からない対局も)",
    "player": "対局者が --players / --exclude-players の条件に合わない",
    "rate": "レーティングが --min-rate より低い (または書いていない)",
    "broken:chain": "壊れた対局: gamePly が続いているのに局面がつながらない (局面の抜けなど)",
    "broken:move0": "壊れた対局: 指し手が 0 の局面が最後以外にある",
    "broken:result": "壊れた対局: 勝敗の向きが局の途中で変わる",
    "broken:illegal": "壊れた対局: 合法手でない指し手がある",
    "duplicate": "同じ対局がすでにあった (--dedup-games)",
    "exists": "同じ名前のファイルがあった (上書きするなら --force)",
}


def play_scores(g: KGame) -> dict[int, int]:
    """対局時の評価値 (局面 k で指した手の探索の値) を、指した後の局面 k + 1 の評価値にしたもの。"""
    out = {}
    for k, ex in g.extra.items():
        if k < len(g.moves) and ex.get("play") and (v := usi_score_value(ex["play"])) is not None:
            out[k + 1] = clamp16(-v)
    return out


def teacher_scores(g: KGame) -> dict[int, int] | None:
    """教師の形式に書く局面の評価値。局面の評価値がない局面は、対局時の評価値で補う (yo_selfplay の棋譜は補わない)。
    補うものがなければ None。"""
    if has_selfplay(g):
        return None
    extra = {k: v for k, v in play_scores(g).items() if k not in g.scores}
    return {**extra, **g.scores} if extra else None


def render(g: KGame, cfg: argparse.Namespace) -> Rendered:
    r = Rendered(source=g.source, error=g.error, game_no=g.game_no, result=g.result, reason=g.reason,
                 conflict=g.conflict)
    if cfg.drop_scores and (g.scores or g.extra):
        g.scores.clear()
        g.extra.clear()
    if g.error is not None and not g.moves:
        r.status = "error"
        return r
    if g.broken and cfg.broken == "drop":
        r.status = "broken:" + g.broken
        return r
    if cfg.hirate_only or cfg.hirate_start_only:
        kind = start_kind(g.sfen)
        if kind != "hirate" and (cfg.hirate_start_only or kind != "start"):
            r.status = kind
            return r
    if g.reason in cfg.skip_reasons:
        r.status = "reason:" + g.reason
        return r
    if len(g.moves) < cfg.min_moves:
        r.status = "short"
        return r
    if cfg.min_rate is not None and not all(x is not None and x >= cfg.min_rate for x in g.rates):
        r.status = "rate"
        return r
    if cfg.time_controls and game_time_control(g) not in cfg.time_controls:
        r.status = "time_control"
        return r
    if cfg.since or cfg.until:
        d = game_date(g)
        if d is None or (cfg.since and d < cfg.since) or (cfg.until and d > cfg.until):
            r.status = "date"
            return r
    if cfg.players or cfg.exclude_players:
        match = lambda pats: any(n and any(fnmatch.fnmatchcase(n, x) for x in pats) for n in g.names)
        if (cfg.players and not match(cfg.players)) or (cfg.exclude_players and match(cfg.exclude_players)):
            r.status = "player"
            return r
    if not g.names[0] and cfg.black_name:
        g.names[0] = cfg.black_name
    if not g.names[1] and cfg.white_name:
        g.names[1] = cfg.white_name
    r.digest = hashlib.blake2b((g.sfen + " " + " ".join(g.moves)).encode(), digest_size=12).digest()
    rep = Report()
    if any(f in cfg.formats for f in KIFU_TEXT + ("kifujsonl",)):
        resolve_pvs(g)
    # 教師の形式は局面の評価値を使う。局面の評価値がない対局 (floodgate・将棋所・ShogiGUI の対局だけの棋譜) は、
    # 対局時の評価値 (指した側の探索の値) を指した後の局面の評価値にする
    tg = g
    if any(f in TEACHER for f in cfg.formats) and (ps := teacher_scores(g)) is not None:
        tg = KGame(**{**g.__dict__, "scores": ps})
    paired = "psv" in cfg.formats  # psv と kifujsonl を一緒に書くと、JSONL は psv の対局・局面と組になる
    unknown_skip = g.result == "unknown" and cfg.unknown_result == "skip"
    psv_rows = teacher_rows(tg, cfg, final=g.final_record)
    for fmt in cfg.formats:
        g2 = tg if fmt in TEACHER else g
        if fmt in TEACHER and tg is not g:
            rep.add(fmt, "play_as_score", len(tg.scores) - len(g.scores))
        if fmt in TEACHER and g.result == "unknown":
            if unknown_skip:
                rep.add(fmt, "unknown_skip")
                continue
            rep.add(fmt, "unknown_draw")
            g2 = KGame(**{**g2.__dict__, "result": "draw"})
        elif fmt == "kifujsonl" and paired and unknown_skip:
            rep.add(fmt, "unknown_skip_paired")
            continue
        elif fmt in KIFU_TEXT and g.result == "unknown" and g.reason == "unknown":
            rep.add(fmt, "unknown_abort")
        rows = psv_rows if fmt == "psv" else teacher_rows(tg, cfg, final=False) if fmt == "hcpe" else None
        account(g2, fmt, rep, cfg, rows)
        try:
            if fmt in ("kif", "kifu"):
                # UTF-8 の KIF は ShogiGUI と同じく、BOM と「#KIF version=2.0 encoding=UTF-8」の行から始める
                r.items[fmt] = (["#KIF version=2.0 encoding=UTF-8"] if fmt == "kifu" else []) + game_to_kif(g2)
            elif fmt in ("ki2", "ki2u"):
                r.items[fmt] = (["#KI2 version=2.0 encoding=UTF-8"] if fmt == "ki2u" else []) + game_to_ki2(g2)
            elif fmt == "csa":
                r.items[fmt] = game_to_csa(g2)
            elif fmt == "sfen":
                r.items[fmt] = g2.position_cmd(cfg.sfen_startpos == "sfen")
            elif fmt == "kifujsonl":
                r.items[fmt] = game_to_jsonl(g2, g.game_no, set(psv_rows))
            elif fmt == "psv":
                r.items[fmt] = game_to_psv(g2, psv_rows)
                r.positions[fmt] = len(psv_rows)
                r.scored = sum(1 for k in psv_rows if k in tg.scores)
            elif fmt == "hcpe":
                r.items[fmt] = game_to_hcpe(g2, rows)
                r.positions[fmt] = len(rows)
            elif fmt == "hcpe3":
                r.items[fmt] = game_to_hcpe3(g2, cfg)
                r.positions[fmt] = len(g.moves)
            elif fmt == "pack":
                r.items[fmt] = game_to_pack(g2, cfg)
                r.positions[fmt] = len(g.moves)
        except KifuError as e:
            log.warning("%s を %s に変換できないので飛ばします: %s", g.source, fmt, e)
    if cfg.comment_score and g.winner is not None:
        board = cshogi.Board(g.sfen)
        agree = [0, 0]
        for k in range(len(g.moves) + 1):
            v = g.scores.get(k)
            if v and g.start_ply + k >= cfg.min_ply:
                agree[1] += 1
                agree[0] += (v > 0) == (g.winner == board.turn)
            if k < len(g.moves):
                board.push_usi(g.moves[k])
        r.agree = (agree[0], agree[1])
    r.notes = rep.counts
    return r


def game_to_jsonl(g: KGame, no: int | None, psv_rows: set[int]) -> dict:
    """kifujsonl の 1 行。"written" は psv に書く局面か (psv_check.py --kifu などが psv と組にして使う)。"""
    n = len(g.moves)
    final_move = {"resign": "resign", "declaration": "win"}.get(g.reason, "")
    plies = []
    for k in range(n + 1):
        has = k < n or g.final_record or k in g.scores or k in g.extra or k in g.times or g.comments.get(k)
        if not has:
            continue
        d: dict = {"ply": g.start_ply + k, "move": g.moves[k] if k < n else final_move,
                   "play": None, "analyses": [], "score": g.scores.get(k)}
        ex = g.extra.get(k) or {}
        d.update({key: v for key, v in ex.items() if key != "written"})
        d["written"] = k in psv_rows
        if (t := g.times.get(k)) is not None:
            d["time_ms"] = t
        if g.comments.get(k):
            d["comments"] = g.comments[k]
        if k in g.candidates:
            d["candidates"] = [[u, v] for u, v in g.candidates[k]]
        plies.append(d)
    out = {"game": no, "position": g.position_cmd(),
           "winner": g.result if g.result != "unknown" else "unknown", "reason": g.reason,
           "black": g.names[0], "white": g.names[1], "plies": plies}
    if g.headers:
        out["headers"] = [[k, v] for k, v in g.headers]
    if g.end_comments:
        out["end_comments"] = g.end_comments
    if g.opponent:
        out["opponent"] = g.opponent
    if g.reason_guessed:
        out["reason_guessed"] = True
    if any(r is not None for r in g.rates):
        out["rates"] = g.rates
    if g.engines:
        out["engines"] = [[i, name] for i, name in g.engines]
    if g.pre_comments:
        out["pre_comments"] = g.pre_comments
    out["source"] = g.source
    return out


def convert_unit(unit: tuple, cfg: argparse.Namespace) -> tuple[list[Rendered], collections.Counter]:
    """入力の一まとまり (ファイルいくつか、または psv の範囲) を読んで書き出す形にする (子プロセスでも動く)。"""
    files, start, stop = unit
    rep = Report()
    out: list[Rendered] = []
    for ent in files:
        path, kind = ent[0], ent[1]
        try:
            games = (read_text_kifu(path, kind, cfg, rep, ent[2]) if len(ent) == 3  # 圧縮ファイルの中のファイル
                     else read_games(Path(path), kind, cfg, rep, start, stop))
            for g in games:
                out.append(render(g, cfg))
        except (OSError, KifuError) as e:
            out.append(Rendered(source=str(path), status="error", error=str(e)))
    return out, rep.counts


# ---------------------------------------------------------------------------
# 書き出し (親プロセス)
# ---------------------------------------------------------------------------


class Outputs:
    def __init__(self, cfg: argparse.Namespace, rep: Report) -> None:
        self.cfg = cfg
        self.rep = rep
        self.formats = cfg.formats
        out = cfg.output
        single = [f for f in self.formats if not FORMATS[f][2]]
        self.file_mode = len(self.formats) == 1 and bool(single) and bool(out.suffix) and not out.is_dir()
        self.dir = out.parent if self.file_mode else out
        self.dir.mkdir(parents=True, exist_ok=True)
        self.handles: dict[str, IO] = {}
        self.paths: dict[str, Path] = {}
        self.tmp: dict[str, Path] = {}
        for f in single:
            ext = FORMATS[f][0]
            path = out if self.file_mode else out / (cfg.stem + ext)
            if path.exists() and not cfg.force:
                raise SystemExit(f"{path} はすでにあります。上書きするなら --force を付けてください")
            self.paths[f] = path
            self.tmp[f] = path.with_name(path.name + ".tmp")  # 最後まで書けたら置き換える
            self.handles[f] = open(self.tmp[f], "w", encoding="utf-8", newline="\n") if f in ("sfen", "kifujsonl") \
                else open(self.tmp[f], "wb")
        self.used_names: collections.Counter[str] = collections.Counter()
        self.counter = 0
        self.seen: set[bytes] = set()
        self.written = collections.Counter()  # 形式 → 書いた対局の数
        self.positions = collections.Counter()  # 形式 → 書いた局面の数
        self.status = collections.Counter()  # 書かなかった理由 → 対局の数
        self.results = collections.Counter()
        self.reasons = collections.Counter()
        self.games = 0  # どれかの形式に書いた対局の数
        self.read = 0
        self.conflicts = 0
        self.agree = [0, 0]
        self.psv_scored = 0
        self.examples: list[str] = []

    def name_for(self, r: Rendered) -> str:
        self.counter += 1
        if r.game_no is not None:
            base = f"game{r.game_no:06d}"
        else:
            src, _, idx = r.source.partition("#")
            p = Path(src)
            base = p.stem + (f"_{idx}" if idx else "") if p.suffix.lower() in (".kif", ".kifu", ".ki2", ".ki2u", ".csa") \
                else f"game{self.counter:06d}"
        self.used_names[base] += 1
        k = self.used_names[base]
        return base if k == 1 else f"{base}_{k}"

    def emit(self, r: Rendered) -> None:
        cfg = self.cfg
        self.read += 1
        if r.error is not None and len(self.examples) < 10:
            self.examples.append(f"{r.source}: {r.error}")
        if r.status == "ok" and cfg.dedup_games:
            if r.digest in self.seen:
                r.status = "duplicate"
            else:
                self.seen.add(r.digest)
        if r.status != "ok":
            self.status[r.status] += 1
            return
        for (where, key), n in r.notes.items():
            self.rep.add(where, key, n)
        name = None
        wrote = False
        for fmt, payload in r.items.items():
            ext, enc, per_game = FORMATS[fmt]
            if per_game:
                if name is None:
                    name = self.name_for(r)
                path = self.dir / (name + ext)
                if path.exists() and not cfg.force:
                    self.status["exists"] += 1
                    continue
                # ShogiGUI の KIF / KI2 は CRLF、floodgate の CSA は LF
                with open(path, "w", encoding=enc or cfg.encoding, errors="replace",
                          newline="\n" if fmt == "csa" else "\r\n") as w:
                    w.write("\n".join(payload) + ("\n" if fmt == "csa" else "\n\n"))
            elif fmt == "sfen":
                self.handles[fmt].write(payload + "\n")
            elif fmt == "kifujsonl":
                if payload["game"] is None:
                    payload["game"] = self.written[fmt]
                self.handles[fmt].write(json.dumps(payload, ensure_ascii=False) + "\n")
            else:
                self.handles[fmt].write(payload)
            self.written[fmt] += 1
            self.positions[fmt] += r.positions.get(fmt, 0)
            wrote = True
        if wrote:
            self.games += 1
            self.results[r.result if r.result in ("black", "white", "draw") else "unknown"] += 1
            self.reasons[r.reason] += 1
            self.conflicts += r.conflict
            self.agree[0] += r.agree[0]
            self.agree[1] += r.agree[1]
            self.psv_scored += r.scored

    def close(self, ok: bool) -> None:
        for f in self.handles.values():
            f.close()
        if ok:
            for fmt, tmp in self.tmp.items():
                tmp.replace(self.paths[fmt])


# ---------------------------------------------------------------------------
# 入力
# ---------------------------------------------------------------------------


ARCHIVE_SUFFIXES = (".zip", ".7z", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz")
ARCHIVE_BATCH_FILES = 200  # 圧縮ファイルの中のファイルを、この数ずつ (または下の大きさずつ) まとめて子プロセスに渡す
ARCHIVE_BATCH_BYTES = 8 << 20


def is_archive(p: Path) -> bool:
    return p.name.lower().endswith(ARCHIVE_SUFFIXES)


def iter_7z(path: Path) -> Iterator[tuple[str, bytes]]:
    """7z の中のファイルを、圧縮ファイルの中の順に (名前, 中身) で返す (一度だけ先頭から展開する)。"""
    try:
        import py7zr
        import py7zr.io
    except ImportError:
        raise SystemExit("7z を読むには py7zr が必要です (pip install py7zr)。"
                         "入れられないときは 7-Zip などで zip に詰め直してください") from None
    items: queue.Queue = queue.Queue(maxsize=64)
    done = object()
    errors: list[BaseException] = []

    class Writer(py7zr.io.Py7zIO):
        def __init__(self, name: str) -> None:
            self.name, self.buf, self.sent = name, io.BytesIO(), False

        def write(self, b: bytes | bytearray) -> int:
            return self.buf.write(b)

        def read(self, size: int | None = None) -> bytes:
            return self.buf.read(size)

        def seek(self, offset: int, whence: int = 0) -> int:
            return self.buf.seek(offset, whence)

        def flush(self) -> None:
            pass

        def size(self) -> int:
            return self.buf.getbuffer().nbytes

        def close(self) -> None:  # 1 ファイルの展開が終わった (py7zr 1.1 以降。それより前は次のファイルの開始で渡す)
            if not self.sent:
                self.sent = True
                items.put((self.name, self.buf.getvalue()))

    class Factory(py7zr.io.WriterFactory):
        def __init__(self) -> None:
            self.last: Writer | None = None

        def create(self, filename: str) -> Writer:
            if self.last is not None:
                self.last.close()
            self.last = Writer(filename)
            return self.last

    def work() -> None:
        f = Factory()
        try:
            with py7zr.SevenZipFile(path, mode="r") as z:
                names = z.getnames()
                good = [n for n in names if n.strip("./\\")]  # 「.」だけの名前は py7zr が展開を断るので除く
                if len(good) == len(names):
                    z.extractall(factory=f)
                else:
                    z.extract(targets=good, factory=f)
            if f.last is not None:
                f.last.close()
        except BaseException as e:  # noqa: BLE001 (呼び出し側で投げ直す)
            errors.append(e)
        finally:
            items.put(done)

    t = threading.Thread(target=work, daemon=True)
    t.start()
    while (item := items.get()) is not done:
        yield item
    t.join()
    if errors:
        raise KifuError(f"{path} を展開できません: {errors[0]}")


def iter_archive(path: Path) -> Iterator[tuple[str, bytes]]:
    """zip / tar (.gz / .bz2 / .xz) / 7z の中のファイルを、中の順に (名前, 中身) で返す。ディレクトリは返さない。"""
    name = path.name.lower()
    try:
        if name.endswith(".zip"):
            with zipfile.ZipFile(path) as z:
                for info in z.infolist():
                    if info.is_dir():
                        continue
                    member = info.filename
                    if not info.flag_bits & 0x800:  # UTF-8 の印がない名前は Windows の zip ならたいてい cp932
                        try:
                            member = member.encode("cp437").decode("cp932")
                        except (UnicodeEncodeError, UnicodeDecodeError):
                            pass
                    yield member, z.read(info)
        elif name.endswith(".7z"):
            yield from iter_7z(path)
        else:
            with tarfile.open(path, mode="r|*") as t:  # 先頭から順に読む (.tar.gz などを何度も展開しない)
                for m in t:
                    if m.isfile() and (f := t.extractfile(m)) is not None:
                        yield m.name, f.read()
    except (zipfile.BadZipFile, tarfile.TarError, EOFError, OSError) as e:
        raise KifuError(f"{path} を読めません: {e}") from e


def archive_units(path: Path, fmt: str | None, rep: Report) -> Iterator[tuple]:
    """圧縮ファイルの中の棋譜を、--jobs で並べて処理する単位にして返す (中身ごと渡す)。"""
    batch: list[tuple[str, str, bytes]] = []
    size = 0
    members = iter_archive(path)
    while True:
        try:
            member, data = next(members)
        except StopIteration:
            break
        except KifuError as e:
            raise SystemExit(str(e)) from None
        kind = fmt or EXT_FORMAT.get(Path(member).suffix.lower())
        if kind not in KIFU_TEXT:
            rep.add("in", "in_archive_other")
            continue
        batch.append((f"{path}::{member}", kind, data))  # 表示用の名前は「圧縮ファイル::中のファイル」
        size += len(data)
        if len(batch) >= ARCHIVE_BATCH_FILES or size >= ARCHIVE_BATCH_BYTES:
            yield batch, 0, None
            batch, size = [], 0
    if batch:
        yield batch, 0, None


def collect_inputs(paths: list[Path], fmt: str | None, list_files: list[Path] | None = None) -> list[tuple[Path, str]]:
    names: list[Path] = list(paths)
    for lf in list_files or []:
        for line in lf.read_text(encoding="utf-8-sig").splitlines():
            if line.strip() and not line.strip().startswith("#"):
                names.append(Path(line.strip()))
    out: list[tuple[Path, str]] = []
    for p in names:
        if p.is_dir():
            files = sorted(x for x in p.rglob("*") if x.is_file() and (
                (fmt is not None and EXT_FORMAT.get(x.suffix.lower()) == fmt) or
                (fmt is None and x.suffix.lower() in EXT_FORMAT and x.suffix.lower() not in (".txt", ".bin"))))
        elif p.exists():
            files = [p]
        elif any(ch in str(p) for ch in "*?["):
            files = sorted(Path(x) for x in glob.glob(str(p), recursive=True) if Path(x).is_file())
            if not files:
                raise SystemExit(f"一致するファイルがありません: {p}")
        else:
            raise SystemExit(f"入力がありません: {p}")
        for f in files:
            if is_archive(f):
                out.append((f, "archive"))
                continue
            kind = fmt or EXT_FORMAT.get(f.suffix.lower())
            if kind is None:
                raise SystemExit(f"{f} の形式が分かりません (拡張子 {f.suffix})。--from で指定してください")
            out.append((f, kind))
    return out


def check_unshuffled(path: Path, kind: str, cfg: argparse.Namespace) -> None:
    """シャッフルした psv / hcpe は 1 局 1 局面ばかりになるので、先頭を調べて止める。"""
    games = records = 0
    for g in read_chain(path, kind, cfg, Report()):
        games += 1
        records += len(g.moves) + (1 if g.final_record else 0)
        if records >= 20000 or games >= 2000:
            break
    if games >= 50 and records < 2 * games:
        raise SystemExit(f"{path} の先頭 {records:,} 局面を 1 局ずつに分けると {games:,} 局になります (1 局あたり "
                         f"{records / games:.2f} 局面)。シャッフルしたファイルは対局の区切りがわからないので変換できません")


def plan_units(inputs: list[tuple[Path, str]], cfg: argparse.Namespace, rep: Report) -> Iterator[tuple]:
    """--jobs で並べて処理する単位を、入力の順に返す。棋譜ファイルはいくつかずつ、psv は対局の切れ目 (gamePly が減る所) で
    --chunk レコードずつ、圧縮ファイルは中の棋譜をいくつかずつ (中身ごと) に分ける。それ以外の形式はファイル 1 つが 1 単位。"""
    n_text = sum(1 for _, k in inputs if k in KIFU_TEXT)
    batch = max(1, min(200, n_text // max(1, cfg.jobs * 8)))
    cur: list[tuple[str, str]] = []
    for p, kind in inputs:
        if kind in KIFU_TEXT:
            cur.append((str(p), kind))
            if len(cur) >= batch:
                yield cur, 0, None
                cur = []
            continue
        if cur:
            yield cur, 0, None
            cur = []
        if kind == "archive":
            yield from archive_units(p, cfg.fmt_from, rep)
            continue
        if kind == "psv" and cfg.jobs > 1:
            n = p.stat().st_size // PSV_STRUCT.size
            ply = np.memmap(p, dtype=np.dtype([("x", "V36"), ("ply", "<u2"), ("y", "V2")]), mode="r",
                            shape=(n,))["ply"] if n else None
            start = 0
            while start < n:
                stop = min(n, start + cfg.chunk)
                while stop < n and ply[stop] > ply[stop - 1]:  # 対局の途中なら、次の対局の始まりまで延ばす
                    nxt = stop + min(4096, n - stop)
                    seg = np.asarray(ply[stop - 1:nxt])
                    hit = np.flatnonzero(seg[1:] <= seg[:-1])
                    stop = stop + int(hit[0]) if len(hit) else nxt
                yield [(str(p), kind)], start, stop
                start = stop
            continue
        yield [(str(p), kind)], 0, None
    if cur:
        yield cur, 0, None


EPILOG = r"""
用途ごとの例 (python C:\ShogiScripts\PsvTools\kifu_convert.py ... のように実行する)

  手持ちの棋譜 (floodgate など) を学習用の PSV にする (評価値はあとで psv_rescore.py で入れる)
    kifu_convert.py D:\kifu\floodgate --to psv kifujsonl -o work --drop-scores --dedup-games --min-moves 30 --hirate-only ^
      --skip-reason time_loss,illegal,perpetual_check --jobs 8
    → work\games.psv (評価値 0) と work\games.jsonl (psv と組。psv_check.py --kifu などに使える)
    psv_rescore.py work\games.psv --output games_scored.psv --engine ... --depth 8 --no-dedup --keep-result

  floodgate の年ごとの圧縮ファイルから、持ち時間・期間・レーティングを選んで学習用とテスト用に分ける
    kifu_convert.py D:\kifu\wdoor2025.7z --to psv kifujsonl -o fg_train --drop-scores --dedup-games --min-moves 30 ^
      --hirate-only --skip-reason time_loss,illegal,perpetual_check --time-control 600-10F,300-10F --min-rate 3500 ^
      --until 2025-11-30 --exclude-players "*_book" --jobs 8
    kifu_convert.py D:\kifu\wdoor2025.7z --to psv kifujsonl -o fg_test ...同じ条件... --since 2025-12-01 --jobs 8
    → 11 月までを学習用、12 月をテスト用にする (同じ対局が両方に入らない)。どちらも psv_rescore.py で評価値を入れる

  floodgate の強い対局だけを、棋譜のコメントの評価値 (「'** 123」) つきで PSV にする
    kifu_convert.py D:\kifu\floodgate --to psv -o fg.psv --min-rate 3500 --skip-no-score --dedup-games --jobs 8

  ShogiGUI・将棋所で指した (解析した) 棋譜を、棋譜の評価値つきで PSV にする
    kifu_convert.py gui_kifu --to psv -o gui.psv --skip-no-score
    (ShogiGUI の解析の値、なければ対局時の値 (ShogiGUI の「**対局」・将棋所のコメントの評価値) を使う)

  ShogiGUI で見るための KIF・floodgate と同じ形の CSA にする
    kifu_convert.py floodgate_csa --to kif -o kif     /     kifu_convert.py gui_kifu --to csa -o csa

  その他のソフトの KIF のコメントの評価値 (「評価値 123」) を使う
    kifu_convert.py analyzed --to psv -o analyzed.psv --comment-score black --skip-no-score
    (評価値が指した側から見た値なら --comment-score mover。最後に表示する一致率が 50% を下回るなら向きが逆)

  yo_selfplay_psv.py の棋譜 (JSONL) を ShogiGUI で見る
    kifu_convert.py teacher.jsonl --to kif -o kif --game 12 --game 15 --black-name YaneuraOu --white-name YaneuraOu
    kifu_convert.py teacher.jsonl --to kif ki2 csa -o kif            (全局を 3 つの形式で)

  シャッフル前の PSV から、進行度の学習 (BulletOu progress-train) 用の .pack を作る
    kifu_convert.py teacher_nomax.psv --to pack -o teacher_nomax.pack --jobs 8
    (局面の抜けなどがある壊れた対局は書かない。分けて書くなら --broken split)

  PSV と dlshogi の形式を相互に変換する
    kifu_convert.py teacher.psv --to hcpe3 -o teacher.hcpe3
    kifu_convert.py selfplay.hcpe3 --to psv -o selfplay.psv
    kifu_convert.py teacher.psv --to hcpe -o teacher.hcpe --min-ply 16

  .pack・hcpe3 の中身を棋譜で確かめる
    kifu_convert.py games.pack --to kif -o check_kif
    kifu_convert.py games.hcpe3 --to kifujsonl -o games.jsonl         (候補手と訪問回数も見える)

  対局の一覧を USI の position 行にする (エンジンに読ませる開始局面など)
    kifu_convert.py D:\kifu --to sfen -o games.sfen
    kifu_convert.py D:\kifu --to sfen -o games.sfen --sfen-startpos sfen  (startpos を sfen ... b - 1 と書く)

  sfen の対局を PSV にする (勝敗がないので引き分けとして書く)
    kifu_convert.py openings.sfen --to psv -o openings.psv --unknown-result draw

  KIF をまとめて CSA に (ヘッダ・コメント・消費時間も移す)
    kifu_convert.py kif_dir --to csa -o csa_dir --jobs 8
"""


class HelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    pass


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="棋譜・教師データ (kif / kifu / ki2 / ki2u / csa / sfen / psv / hcpe / hcpe3 / pack / kifujsonl) を"
                    "相互に変換する。書けない情報と補った情報は、最後に「変わった情報」として表示する",
        epilog=EPILOG, formatter_class=HelpFormatter)
    p.add_argument("inputs", type=Path, nargs="*", help="入力 (ファイル・フォルダ・ワイルドカード)")
    p.add_argument("--input-list", type=Path, action="append", default=None, metavar="FILE",
                   help="入力のファイルの一覧 (1 行に 1 つ。何回でも)")
    p.add_argument("--from", dest="fmt_from", choices=list(FORMATS), default=None,
                   help="入力の形式 (省略時は拡張子で決める。フォルダの中は .txt と .bin を読まない)")
    p.add_argument("--to", nargs="+", choices=list(FORMATS), required=True, help="出力の形式 (いくつでも)")
    p.add_argument("-o", "--output", type=Path, required=True,
                   help="出力先のフォルダ。1 ファイルの形式 (sfen / psv / hcpe / hcpe3 / pack / kifujsonl) を 1 つだけ "
                        "書くときは、出力のファイルも指定できる")
    p.add_argument("--stem", default="games", help="フォルダに書く 1 ファイルの形式の名前 (games.psv など)")
    g = p.add_argument_group("読み方")
    g.add_argument("--encoding-in", default="auto",
                   help="kif / ki2 / csa を読む文字コード (auto は UTF-8 で読めなければ cp932)")
    g.add_argument("--comment-score", choices=["black", "mover"], default=None,
                   help="KIF / KI2 / CSA のふつうのコメントにある「評価値 123」を評価値として読む。black=先手から見た値, "
                        "mover=指した側から見た値。最後に評価値の符号と勝敗の向きの一致率を表示する (ShogiGUI の「**対局」"
                        "「**解析」・将棋所の評価値と読み筋・floodgate の「'**」は、付けなくても読む)")
    g.add_argument("--drop-scores", action="store_true",
                   help="入力の評価値と読み筋 (ShogiGUI・将棋所・floodgate の評価値・psv などの値) を使わない。棋譜を "
                        "psv_rescore.py で探索し直すための PSV (評価値 0) を作るときなど")
    g.add_argument("--broken", choices=["drop", "split"], default="drop",
                   help="psv の壊れた対局 (局面の抜け・途中の指し手 0・勝敗の食い違い・非合法手。gamePly が増え続けている "
                        "間を 1 局とみなす): drop=書かない, split=つながる所ごとに別の対局として書く "
                        "(--skip-no-score で作った PSV など、評価値のない局面が抜けているもの)")
    g.add_argument("--game", type=int, action="append", default=None, metavar="N",
                   help="kifujsonl の入力から、この局番号の対局だけを変換する (何回でも)")
    g = p.add_argument_group("選び方")
    g.add_argument("--min-moves", type=int, default=0, help="手数がこれより少ない対局は書かない")
    g.add_argument("--hirate-only", action="store_true",
                   help="平手の対局だけ書く。駒落ち (手合割・局面から判断) と、駒が 40 枚そろっていない局面 (詰将棋など) から"
                        "始まる対局を書かない。平手の途中の局面から始まる対局 (psv などの途中から書いた対局) は書く")
    g.add_argument("--hirate-start-only", action="store_true",
                   help="平手の初期局面 (先手番) から始まる対局だけ書く (--hirate-only に加えて、局面指定や途中から始まる対局も書かない)")
    g.add_argument("--skip-reason", default="", metavar="理由,...",
                   help="この終局理由の対局を書かない (コンマ区切り)。time_loss (時間切れ), illegal (反則), "
                        "perpetual_check (連続王手の千日手), declaration (入玉宣言), repetition (千日手), jishogi (持将棋), "
                        "max_moves (最大手数), draw (引き分け), resign (投了), mate (詰み)。日本語の名前でもよい。"
                        "例: --skip-reason time_loss,illegal,perpetual_check")
    g.add_argument("--time-control", default="", metavar="300-10F,...",
                   help="floodgate の持ち時間 (棋戦名の「floodgate-300-10F」の部分。なければファイル名から) がこれの対局だけ書く "
                        "(コンマ区切り)。持ち時間が分からない対局は書かない")
    g.add_argument("--since", default=None, metavar="2025-01-01",
                   help="対局日 (開始日時・対局日。なければ棋戦名やファイル名の日時) がこの日以降の対局だけ書く。分からない対局は書かない")
    g.add_argument("--until", default=None, metavar="2025-12-31",
                   help="対局日がこの日以前 (この日を含む) の対局だけ書く。分からない対局は書かない")
    g.add_argument("--players", default="", metavar="名前,...",
                   help="先手か後手の名前がこれに合う対局だけ書く (コンマ区切り。* と ? が使える。大文字と小文字は区別する)")
    g.add_argument("--exclude-players", default="", metavar="名前,...",
                   help="先手か後手の名前がこれに合う対局は書かない (例: --exclude-players \"*_book,MyEngine*\")")
    g.add_argument("--min-rate", type=float, default=None,
                   help="CSA の「'black_rate:」「'white_rate:」(floodgate) で、両者のレーティングがこれ以上の対局だけ書く")
    g.add_argument("--dedup-games", action="store_true", help="同じ対局 (開始局面と指し手がすべて同じ) は 1 つだけ書く")
    g.add_argument("--unknown-result", choices=["skip", "draw"], default="skip",
                   help="勝敗の分からない対局を psv / hcpe / hcpe3 / pack に書くとき: skip=書かない, draw=引き分けとして書く")
    g = p.add_argument_group("書き方")
    g.add_argument("--min-ply", type=int, default=1,
                   help="手数 (gamePly) がこれ未満の局面を学習に使わない: psv / hcpe には書かず、pack は評価値なし (32002)、"
                        "hcpe3 は候補手 0 にする (対局は書く)")
    g.add_argument("--skip-no-score", action="store_true",
                   help="psv / hcpe に、評価値のない局面を書かない (既定では 0 を書く。棋譜のコメントの評価値だけで教師を作るときなど)")
    g.add_argument("--encoding", choices=["cp932", "utf-8"], default="cp932",
                   help="kif / ki2 / csa を書く文字コード (kifu / ki2u は UTF-8)")
    g.add_argument("--sfen-startpos", choices=["startpos", "sfen"], default="startpos",
                   help="sfen に書くとき、平手の初期局面を startpos と書くか sfen lnsgkgsnl/... b - 1 と書くか")
    g.add_argument("--black-name", default=None, help="先手の名前 (入力に名前がない対局だけ。kif / ki2 / csa / kifujsonl)")
    g.add_argument("--white-name", default=None, help="後手の名前 (入力に名前がない対局だけ)")
    g.add_argument("--force", action="store_true", help="出力のファイルがあっても上書きする")
    g = p.add_argument_group("速さ")
    g.add_argument("--jobs", type=int, default=1,
                   help="並べて動かすプロセスの数 (棋譜ファイルの読み込み・psv の変換を分ける。出力の順は 1 のときと同じ)")
    g.add_argument("--chunk", type=int, default=1_000_000, help="--jobs で psv を分けるときの 1 まとまりのレコード数")
    cfg = p.parse_args(argv)
    cfg.formats = list(dict.fromkeys(cfg.to))
    cfg.skip_reasons = parse_reasons(cfg.skip_reason)
    cfg.time_controls = set(split_list(cfg.time_control))
    cfg.since, cfg.until = parse_day(cfg.since, "--since"), parse_day(cfg.until, "--until")
    if cfg.since and cfg.until and cfg.since > cfg.until:
        raise SystemExit("--since が --until より後です")
    cfg.players, cfg.exclude_players = split_list(cfg.players), split_list(cfg.exclude_players)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    if cshogi is None:
        raise SystemExit("cshogi が必要です (pip install cshogi。AVX2 のない CPU では cshogi パッチ版)")
    if not cfg.inputs and not cfg.input_list:
        p.error("入力を指定してください")

    inputs = collect_inputs(cfg.inputs, cfg.fmt_from, cfg.input_list)
    if not inputs:
        raise SystemExit("入力のファイルがありません")
    for f, _ in inputs:
        if f.resolve() == cfg.output.resolve():
            raise SystemExit(f"入力と出力が同じファイルです: {f}")
    for f, kind in inputs:
        if kind in ("psv", "hcpe"):
            check_unshuffled(f, kind, cfg)
    rep = Report()
    outs = Outputs(cfg, rep)
    kinds = collections.Counter(k for _, k in inputs)
    log.info("入力: %d ファイル (%s) → %s", len(inputs), ", ".join(f"{k} {n}" for k, n in kinds.items()),
             ", ".join(f"{f} ({outs.paths.get(f) or outs.dir})" for f in outs.formats))
    units = plan_units(inputs, cfg, rep)
    first = list(itertools.islice(units, 2))  # 2 単位以上あるときだけ子プロセスを使う
    units = itertools.chain(first, units)
    t0 = last = time.monotonic()
    ok = False

    def handle(res: tuple[list[Rendered], collections.Counter]) -> None:
        nonlocal last
        batch, counts = res
        for (where, key), n in counts.items():
            rep.add(where, key, n)
        for r in batch:
            outs.emit(r)
        if time.monotonic() - last >= 5.0:
            last = time.monotonic()
            log.info("%s 局を読みました (%.0f 秒)", f"{outs.read:,}", last - t0)

    try:
        if cfg.jobs > 1 and len(first) > 1:
            with ProcessPoolExecutor(min(cfg.jobs, 61)) as ex:
                pending: collections.deque = collections.deque()
                it = iter(units)
                for u in itertools.islice(it, cfg.jobs * 2):
                    pending.append(ex.submit(convert_unit, u, cfg))
                while pending:
                    handle(pending.popleft().result())  # 出す順は入力の順 (先に終わったものも待つ)
                    for u in itertools.islice(it, 1):
                        pending.append(ex.submit(convert_unit, u, cfg))
        else:
            for u in units:
                handle(convert_unit(u, cfg))
        ok = True
    finally:
        outs.close(ok)

    log.info("対局 %s 局を読み、%s 局を書きました (%.0f 秒)", f"{outs.read:,}", f"{outs.games:,}", time.monotonic() - t0)
    for fmt in outs.formats:
        extra = f" ({outs.positions[fmt]:,} 局面)" if fmt in ("psv", "hcpe", "hcpe3", "pack") else ""
        log.info("  %s: %s 局%s → %s", fmt, f"{outs.written[fmt]:,}", extra, outs.paths.get(fmt) or outs.dir)
    for k, n in outs.status.items():
        name = STATUS_NAMES.get(k) or (f"駒落ち ({k.split(':', 1)[1]}。--hirate-only)" if k.startswith("handicap:") else
                                       f"終局理由が{REASON_JA.get(k.split(':', 1)[1], k)} (--skip-reason)"
                                       if k.startswith("reason:") else k)
        log.info("  書かなかった: %s %s 局%s", name, f"{n:,}",
                 " (つながる所ごとに数えた数。--broken split で分けて書く)" if k.startswith("broken") else "")
    if outs.games:
        log.info("  勝敗: 先手勝ち %s / 後手勝ち %s / 引き分け %s%s", f"{outs.results['black']:,}",
                 f"{outs.results['white']:,}", f"{outs.results['draw']:,}",
                 f" / 不明 {outs.results['unknown']:,}" if outs.results["unknown"] else "")
        log.info("  終局理由: %s", ", ".join(f"{REASON_JA.get(k, k)} {v:,}" for k, v in outs.reasons.most_common()))
    if outs.conflicts:
        log.warning("  結果の行 (まで…) と終局の指し手 (投了・詰みなど) の勝敗が食い違った対局が %s 局ありました "
                    "(終局の指し手の方を使いました)", f"{outs.conflicts:,}")
    for e in outs.examples:
        log.info("  読めなかった例: %s", e)
    if (lines := rep.lines()):
        log.info("変わった情報 (入力にあって出力に書けない情報・足りないので補った情報):\n%s", "\n".join(lines))
    else:
        log.info("変わった情報はありません")
    if "psv" in outs.formats and outs.positions["psv"] and outs.psv_scored == 0:
        log.warning("psv の評価値はすべて 0 です。学習に使う前に psv_rescore.py %s --output <出力> --engine ... --depth 8 "
                    "--no-dedup --keep-result で探索し直してください (--keep-result で対局の勝敗を残します)",
                    outs.paths["psv"])
    if cfg.comment_score and outs.agree[1]:
        rate = outs.agree[0] / outs.agree[1]
        log.info("コメントの評価値の符号と勝敗の向きの一致: %.1f%% (%s 局面)", 100 * rate, f"{outs.agree[1]:,}")
        if rate < 0.45:
            log.warning("一致が 50%% を下回っています。評価値の向きが逆かもしれません (--comment-score を %s にしてみてください)",
                        "black" if cfg.comment_score == "mover" else "mover")
        elif rate < 0.55:
            log.warning("一致がほぼ 50%% です。評価値と勝敗の関係が見られません (コメントの評価値ではない数を読んでいるかもしれません)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
