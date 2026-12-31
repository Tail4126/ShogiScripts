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
  kifujsonl  yo_selfplay_psv.py の --kifu-out・本スクリプトの JSONL (1 行に 1 局)  .jsonl

用途ごとのコマンドの例は --help の最後にある。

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
  - yo_selfplay_psv.py の JSONL (とそれを変換した棋譜) を psv / hcpe にするときは、yo_selfplay_psv.py が PSV に書いた局面だけを
    書く (ランダムな序盤や --skip-in-check などで除いた局面は書かない。--all-positions ですべて書く)。
  - 壊れた対局 (読めない局面・文字など) があれば、その対局だけを飛ばして続け、最後に数と例を表示する。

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
  --zero-as-no-score  先手・後手それぞれで、最初から続く対局時の評価値 0 (定跡の手や、評価値を出さないエンジンの「'** 0」など) を
                      「評価値なし」とみなす (教師の形式だけ。--skip-no-score と一緒に使う)
  --drop-scores       評価値を読まない (評価値 0 の教師になる)
  --broken drop|split 局面のつながらない psv / hcpe の対局 (局面の抜け・途中の開始局面・勝敗の食い違い・
                      非合法手) を書かない (drop。既定) か、つながる所で分けて書く (split)

速さ
  --jobs N            N 個のプロセスで読み書きする (棋譜はファイルごと、psv は --chunk レコードごとに対局の切れ目で、sfen と
                      kifujsonl は行の切れ目で分ける。大きな hcpe / hcpe3 / pack は分けられないので 1 個で読む)。
                      出力は --jobs 1 と同じになる。
  使うメモリは、入力の大きさによらない (1 局ずつ書く。--jobs では、1 まとまりの分 × N の 2 倍まで)。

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
     し、読み直すと元の値に戻る。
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
    定跡の手などに 0 と書くエンジンの 0 は、本物の 0 と区別できないのでそのまま使う。--zero-as-no-score を付けると、
    先手・後手それぞれで 0 でない評価値が初めて出るまでの 0 を「評価値なし」とみなす (その後の 0 は残す)。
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
  - psv / hcpe / hcpe3 の評価値がすべて 0 の対局 (--drop-scores で作ったものなど) は、評価値なしとして読む
    (psv の評価値を付けるには psv_rescore.py)。
  - 対局者名がなければ空にする (--black-name / --white-name で補える)。

共通の部品のフォルダ psvlib を、同じフォルダに置いて使う (形式ごとの読み書きは psvlib/kifu_formats.py)。

必要なもの: Python 3.15 (3.10 以降なら動く), ``pip install numpy cshogi`` (AVX2 のない CPU では cshogi パッチ版)
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import fnmatch
import glob
import hashlib
import io
import itertools
import json
import logging
import queue
import re
import signal
import sys
import tarfile
import threading
import time
import zipfile
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Iterable, Iterator

import numpy as np

from psvlib.kifu_formats import (BROKEN_INPUT, EXT_FORMAT, FORMATS, HANDICAP_OF, KIF_TO_CSA, KIFU_TEXT, PSV_STRUCT,
                                 REASON_JA, TEACHER, VALUE_MATE, KGame, KifuError, Report, broken_text, clamp16,
                                 cshogi, game_to_csa, game_to_hcpe, game_to_hcpe3, game_to_jsonl, game_to_ki2,
                                 game_to_kif, game_to_pack, game_to_psv, has_selfplay, read_chain, read_games,
                                 read_text_kifu, resolve_pvs, teacher_rows, usi_score_value)

log = logging.getLogger("kifu_convert")

# ---------------------------------------------------------------------------
# 対局を選ぶ
# ---------------------------------------------------------------------------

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
                rep.add(fmt, "score_skip", sum(1 for k in range(n) if k not in g.scores and g.start_ply + k >= cfg.min_ply
                                               and (g.written is None or cfg.all_positions or k in g.written)))
            else:
                rep.add(fmt, "score_zero", sum(1 for k in rows if k not in g.scores))
            rep.add(fmt, "minply_skip", sum(1 for k in range(n) if g.start_ply + k < cfg.min_ply))
            if g.written is not None and not cfg.all_positions:
                rep.add(fmt, "written_skip", sum(1 for k in range(n) if k not in g.written and g.start_ply + k >= cfg.min_ply))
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
    if fmt != "kifujsonl" and (g.selfplay.get("branches") or g.selfplay.get("better")):
        rep.add(fmt, "selfplay_lost")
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
    items: dict[str, bytes | str] = field(default_factory=dict)  # 形式 → 書く中身 (kifujsonl と sfen は文字列)
    positions: dict[str, int] = field(default_factory=dict)  # 形式 → 書いた局面の数
    notes: collections.Counter = field(default_factory=collections.Counter)  # 変わった情報 (この局の分)
    result: str = "unknown"
    reason: str = "unknown"
    conflict: bool = False
    agree: tuple[int, int] = (0, 0)  # コメントの評価値の符号と勝敗の向きが (一致した, 比べた) 局面の数
    scored: int = 0  # psv に書いた局面のうち評価値のあった数


STATUS_NAMES = {
    "error": "読めなかった (壊れている・最初の手から読めない)",
    "file": "ファイルを (途中から) 読めなかった",
    "short": "手数が --min-moves より少ない",
    "pieces": "開始局面の駒が 40 枚でない (駒落ちの途中の局面・詰将棋など。--hirate-only)",
    "start": "開始局面が平手の初期局面でない (局面指定・途中から始まる対局。--hirate-start-only)",
    "time_control": "持ち時間が --time-control にない (棋戦名から持ち時間が分からない対局も)",
    "date": "対局日が --since / --until の範囲にない (対局日が分からない対局も)",
    "player": "対局者が --players / --exclude-players の条件に合わない",
    "rate": "レーティングが --min-rate より低い (または書いていない)",
    "broken:record": "壊れた対局: 局面の読めないレコードがある",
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


def leading_zeros(scores: dict[int, int]) -> set[int]:
    """play_scores() のうち、指した側ごとに、0 でない評価値が初めて出るまでの 0 の局面。1 局を通して 0 の側はすべて。"""
    out = set()
    started = [False, False]
    for k in sorted(scores):
        if scores[k]:
            started[k % 2] = True
        elif not started[k % 2]:
            out.add(k)
    return out


def teacher_scores(g: KGame, zero_as_none: bool = False) -> tuple[dict[int, int] | None, int]:
    """教師の形式に書く局面の評価値。局面の評価値がない局面は、対局時の評価値で補う (yo_selfplay の棋譜は補わない)。
    補うものがなければ None。zero_as_none (--zero-as-no-score) なら、最初から続く 0 では補わない。
    2 つ目は、それで補わなかった局面の数 (指し手のない最後の局面は数えない)。"""
    if has_selfplay(g):
        return None, 0
    play = play_scores(g)
    fake = {k for k in leading_zeros(play) if k not in g.scores} if zero_as_none else set()
    extra = {k: v for k, v in play.items() if k not in g.scores and k not in fake}
    return ({**extra, **g.scores} if extra else None), sum(k < len(g.moves) for k in fake)


def encode_kifu(lines: list[str], fmt: str, cfg: argparse.Namespace, rep: Report) -> bytes:
    """1 局 1 ファイルの形式の中身。ShogiGUI の KIF / KI2 は CRLF、floodgate の CSA は LF。"""
    enc = FORMATS[fmt][1] or cfg.encoding
    text = "\n".join(lines) + ("\n" if fmt == "csa" else "\n\n")
    if fmt != "csa":
        text = text.replace("\n", "\r\n")
    try:
        return text.encode(enc)
    except UnicodeEncodeError:
        rep.add(fmt, "chars_lost")
        return text.encode(enc, errors="replace")


def render(g: KGame, cfg: argparse.Namespace) -> Rendered:
    r = Rendered(source=g.source, error=g.error, game_no=g.game_no, result=g.result, reason=g.reason,
                 conflict=g.conflict)
    if cfg.drop_scores:
        g.scores.clear()
        g.extra.clear()
        for key in ("branches", "better"):
            g.selfplay.pop(key, None)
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
    n_fake = 0
    if any(f in TEACHER for f in cfg.formats):
        ps, n_fake = teacher_scores(g, cfg.zero_as_no_score)
        if ps is not None:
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
        if fmt in TEACHER:
            rep.add(fmt, "zero_as_none", n_fake)
        rows = psv_rows if fmt == "psv" else teacher_rows(tg, cfg, final=False) if fmt == "hcpe" else None
        account(g2, fmt, rep, cfg, rows)
        try:
            if fmt in ("kif", "kifu"):
                # UTF-8 の KIF は ShogiGUI と同じく、BOM と「#KIF version=2.0 encoding=UTF-8」の行から始める
                lines = (["#KIF version=2.0 encoding=UTF-8"] if fmt == "kifu" else []) + game_to_kif(g2)
                r.items[fmt] = encode_kifu(lines, fmt, cfg, rep)
            elif fmt in ("ki2", "ki2u"):
                lines = (["#KI2 version=2.0 encoding=UTF-8"] if fmt == "ki2u" else []) + game_to_ki2(g2)
                r.items[fmt] = encode_kifu(lines, fmt, cfg, rep)
            elif fmt == "csa":
                r.items[fmt] = encode_kifu(game_to_csa(g2), fmt, cfg, rep)
            elif fmt == "sfen":
                r.items[fmt] = g2.position_cmd(cfg.sfen_startpos == "sfen")
            elif fmt == "kifujsonl":
                r.items[fmt] = json.dumps(game_to_jsonl(g2, g.game_no, set(psv_rows)), ensure_ascii=False)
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


@dataclass
class Unit:
    """--jobs で並べて処理する 1 まとまり。"""

    files: list[tuple]  # (ファイル, 形式) か、圧縮ファイルの中なら (表示用の名前, 形式, 中身)
    start: int = 0  # 1 つのファイルを分けて読むときの範囲 (read_games)
    stop: int | None = None
    before: int = 0
    alone: bool = False  # 分けられない大きなファイル。親プロセスで 1 局ずつ読みながら書く


def iter_unit(unit: Unit, cfg: argparse.Namespace, rep: Report) -> Iterator[Rendered]:
    """1 まとまりの対局を読んで、書き出す形にする。壊れた対局やファイルは、理由を返して次に進む。"""
    for ent in unit.files:
        path, kind = ent[0], ent[1]
        games = (read_text_kifu(path, kind, cfg, rep, ent[2]) if len(ent) == 3  # 圧縮ファイルの中のファイル
                 else read_games(Path(path), kind, cfg, rep, unit.start, unit.stop, unit.before))
        while True:
            try:
                g = next(games, None)
            except (OSError, *BROKEN_INPUT) as e:  # ファイルが開けない・途中で切れているなど (続きは読めない)
                yield Rendered(source=str(path), status="file", error=broken_text(e) if not isinstance(e, OSError) else str(e))
                break
            if g is None:
                break
            try:
                yield render(g, cfg)
            except BROKEN_INPUT as e:
                yield Rendered(source=g.source, status="error", error=broken_text(e))


def convert_unit(unit: Unit, cfg: argparse.Namespace) -> tuple[list[Rendered], collections.Counter]:
    """子プロセスで、1 まとまりをまとめて変換する。"""
    rep = Report()
    return list(iter_unit(unit, cfg, rep)), rep.counts


def ignore_ctrl_c() -> None:
    """Ctrl+C は親プロセスだけが受ける。"""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


# ---------------------------------------------------------------------------
# 書き出し (親プロセス)
# ---------------------------------------------------------------------------


RE_KIFU_SOURCE = re.compile(r"(.*)\.(?:kifu?|ki2u?|csa)(?:#(\d+))?", re.I | re.S)  # KGame.source (棋譜ファイルから読んだもの)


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
        self.used_names: set[str] = set()  # 書いた棋譜の名前 (Windows に合わせて、大文字と小文字は区別しない)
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
            m = RE_KIFU_SOURCE.fullmatch(r.source.split("::")[-1])  # 圧縮ファイルの中なら、中のファイルの名前
            base = Path(m.group(1)).name + (f"_{m.group(2)}" if m.group(2) else "") if m else f"game{self.counter:06d}"
        name, k = base, 1
        while name.casefold() in self.used_names:
            k += 1
            name = f"{base}_{k}"
        self.used_names.add(name.casefold())
        return name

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
            ext, _, per_game = FORMATS[fmt]
            if per_game:
                if name is None:
                    name = self.name_for(r)
                path = self.dir / (name + ext)
                if path.exists() and not cfg.force:
                    self.status["exists"] += 1
                    continue
                path.write_bytes(payload)
            elif fmt == "sfen":
                self.handles[fmt].write(payload + "\n")
            elif fmt == "kifujsonl":
                if r.game_no is None:  # 局番号のない入力では、書いた順の番号にする
                    payload = f'{{"game": {self.written[fmt]}' + payload.removeprefix('{"game": null')
                self.handles[fmt].write(payload + "\n")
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
        """うまく終わったときだけ本来の名前にし、そうでなければ書きかけのファイルを消す。"""
        try:
            for f in self.handles.values():
                f.close()
            if ok:
                for fmt, tmp in self.tmp.items():
                    tmp.replace(self.paths[fmt])
        finally:
            for f in self.handles.values():
                with contextlib.suppress(OSError):  # ディスクがいっぱいのときは、close でも同じエラーになる
                    f.close()
            for tmp in self.tmp.values():
                tmp.unlink(missing_ok=True)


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


def archive_units(path: Path, fmt: str | None, rep: Report) -> Iterator[Unit]:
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
            yield Unit(batch)
            batch, size = [], 0
    if batch:
        yield Unit(batch)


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


LINE_CHUNK = 16 << 20  # --jobs で sfen / kifujsonl を分けるときの大きさ
ALONE_SIZE = 16 << 20  # これより大きい hcpe / hcpe3 / pack は、子プロセスに渡さずに 1 局ずつ書く (結果をメモリにためない)


def psv_units(path: Path, chunk: int) -> Iterator[Unit]:
    """psv を、対局の切れ目 (gamePly が減る所) で chunk レコードずつに分ける。"""
    n = path.stat().st_size // PSV_STRUCT.size
    if n == 0:
        return
    ply = np.memmap(path, dtype=np.dtype([("x", "V36"), ("ply", "<u2"), ("y", "V2")]), mode="r", shape=(n,))["ply"]
    start = 0
    while start < n:
        stop = min(n, start + chunk)
        while stop < n and ply[stop] > ply[stop - 1]:  # 対局の途中なら、次の対局の始まりまで延ばす
            nxt = stop + min(4096, n - stop)
            seg = np.asarray(ply[stop - 1:nxt])
            hit = np.flatnonzero(seg[1:] <= seg[:-1])
            stop = stop + int(hit[0]) if len(hit) else nxt
        yield Unit([(str(path), "psv")], start, stop)
        start = stop


def line_units(path: Path, kind: str) -> Iterator[Unit]:
    """sfen / kifujsonl を、行の切れ目で LINE_CHUNK バイトくらいずつに分ける。"""
    before = at = 0
    with open(path, "rb") as f:
        while block := f.read(LINE_CHUNK):
            block += f.readline()
            yield Unit([(str(path), kind)], at, at + len(block), before)
            at += len(block)
            if kind == "kifujsonl":  # 表示する番号は、JSONL では行の番号、sfen では対局の番号 (空行と # の行を数えない)
                before += block.count(b"\n")
            else:
                before += sum(1 for ln in block.split(b"\n") if (s := ln.removeprefix(b"\xef\xbb\xbf").strip())
                              and not s.startswith(b"#"))


def plan_units(inputs: list[tuple[Path, str]], cfg: argparse.Namespace, rep: Report) -> Iterator[Unit]:
    """--jobs で並べて処理する単位を、入力の順に返す。棋譜ファイルはいくつかずつ、圧縮ファイルは中の棋譜をいくつかずつ
    (中身ごと)、psv は対局の切れ目、sfen / kifujsonl は行の切れ目で分ける。それ以外はファイル 1 つが 1 単位。"""
    n_text = sum(1 for _, k in inputs if k in KIFU_TEXT)
    batch = max(1, min(200, n_text // max(1, cfg.jobs * 8)))
    cur: list[tuple[str, str]] = []
    for p, kind in inputs:
        if kind in KIFU_TEXT:
            cur.append((str(p), kind))
            if len(cur) >= batch:
                yield Unit(cur)
                cur = []
            continue
        if cur:
            yield Unit(cur)
            cur = []
        if kind == "archive":
            yield from archive_units(p, cfg.fmt_from, rep)
        elif cfg.jobs > 1 and kind == "psv":
            yield from psv_units(p, cfg.chunk)
        elif cfg.jobs > 1 and kind in ("sfen", "kifujsonl"):
            yield from line_units(p, kind)
        else:
            yield Unit([(str(p), kind)], alone=p.stat().st_size > ALONE_SIZE)
    if cur:
        yield Unit(cur)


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
    kifu_convert.py D:\kifu\floodgate --to psv -o fg.psv --min-rate 3500 --skip-no-score --zero-as-no-score ^
      --dedup-games --jobs 8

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
    g.add_argument("--all-positions", action="store_true",
                   help="yo_selfplay_psv.py の棋譜を psv / hcpe にするとき、yo_selfplay_psv.py が PSV に書かなかった局面 "
                        "(ランダムな序盤・--skip-in-check などで除いた局面) も書く")
    g.add_argument("--skip-no-score", action="store_true",
                   help="psv / hcpe に、評価値のない局面を書かない (既定では 0 を書く。棋譜のコメントの評価値だけで教師を作るときなど)")
    g.add_argument("--zero-as-no-score", action="store_true",
                   help="先手・後手それぞれで、0 でない評価値が初めて出るまでの対局時の評価値 0 (定跡の手や、評価値を出さない"
                        "エンジンの「'** 0」など) を「評価値なし」とみなす。その後の 0 は残す。psv / hcpe / hcpe3 / pack に書く"
                        "ときだけ働く (kifujsonl や棋譜の形式には 0 のまま書く)。--skip-no-score と一緒に使う")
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
    g.add_argument("--chunk", type=int, default=250_000, help="--jobs で psv を分けるときの 1 まとまりのレコード数 (大きいほどメモリを使う)")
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
    if cfg.zero_as_no_score and not cfg.skip_no_score and any(f in ("psv", "hcpe") for f in cfg.formats):
        log.warning("--zero-as-no-score だけでは、評価値なしとみなした局面にも 0 を書くので、psv / hcpe は変わりません。"
                    "--skip-no-score も付けてください")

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
    t0 = time.monotonic()
    ok = False
    try:
        convert_all(plan_units(inputs, cfg, rep), cfg, outs, rep)
        ok = True
    except KeyboardInterrupt:
        raise SystemExit("中断しました" + (" (書きかけのファイルは消しました)" if outs.tmp else "")) from None
    except BrokenProcessPool:
        raise SystemExit("子プロセスが異常終了しました。--jobs を付けずに実行すると、どの入力で落ちるか分かることがあります") from None
    finally:
        outs.close(ok)
    log_results(cfg, outs, rep, time.monotonic() - t0)
    return 0


def convert_all(units: Iterator[Unit], cfg: argparse.Namespace, outs: Outputs, rep: Report) -> None:
    """すべての単位を変換して、入力の順に書く。"""
    t0 = last = time.monotonic()

    def write(games: Iterable[Rendered]) -> None:
        nonlocal last
        for r in games:
            outs.emit(r)
            if time.monotonic() - last >= 5.0:
                last = time.monotonic()
                log.info("%s 局を読みました (%.0f 秒)", f"{outs.read:,}", last - t0)

    first = list(itertools.islice(units, 2))  # 2 単位以上あるときだけ子プロセスを使う
    units = itertools.chain(first, units)
    if cfg.jobs <= 1 or len(first) <= 1:
        for u in units:
            write(iter_unit(u, cfg, rep))
        return
    pending: collections.deque[Unit | Future] = collections.deque()
    ex = ProcessPoolExecutor(min(cfg.jobs, 61), initializer=ignore_ctrl_c)
    try:
        while True:
            for u in itertools.islice(units, cfg.jobs * 2 - len(pending)):
                pending.append(u if u.alone else ex.submit(convert_unit, u, cfg))
            if not pending:
                return
            head = pending.popleft()  # 出す順は入力の順 (先に終わったものも待つ)
            if isinstance(head, Unit):
                write(iter_unit(head, cfg, rep))
                continue
            while True:
                try:
                    batch, counts = head.result(timeout=0.5)  # Windows では、待っている間は Ctrl+C が効かない
                    break
                except TimeoutError:
                    pass
            for (where, key), n in counts.items():
                rep.add(where, key, n)
            write(batch)
    finally:
        ex.shutdown(cancel_futures=True)


def log_results(cfg: argparse.Namespace, outs: Outputs, rep: Report, seconds: float) -> None:
    """終わったときの集計を表示する。"""
    log.info("対局 %s 局を読み、%s 局を書きました (%.0f 秒)", f"{outs.read:,}", f"{outs.games:,}", seconds)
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
            log.warning("一致がほぼ 50% です。評価値と勝敗の関係が見られません (コメントの評価値ではない数を読んでいるかもしれません)")


if __name__ == "__main__":
    sys.exit(main())
