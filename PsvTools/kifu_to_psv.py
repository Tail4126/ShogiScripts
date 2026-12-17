#!/usr/bin/env python3
"""棋譜ファイル (KIF / KIFU / KI2 / KI2U / CSA) を PSV (PackedSfenValue, 40 バイト/局面) に変換する。

対局の各局面 (指し手を指す前の局面) を 1 レコードにする。
  sfen        : 局面 (PackedSfen)
  score       : --score zero (既定) なら 0。--score comment なら棋譜のコメントの評価値 (下の「評価値」)
  move        : その局面で実際に指された手
  gamePly     : 手数 (開始局面が 1。局面図から始まる棋譜は「手数＝N」があれば N + 1 から)
  game_result : 対局の勝敗 (その局面の手番側から見て 勝ち 1 / 引き分け 0 / 負け -1)
最後の局面 (投了・詰みなどで指し手のない局面) は書かない (yo_selfplay_psv.py と同じ)。

評価値
  棋譜にはふつう評価値がないので、既定 (--score zero) では 0 を入れる。そのままでは学習に使えないので、
  psv_rescore.py で探索し直して評価値を入れる。対局の勝敗を残すため、--keep-result と、
  対局の局面をすべて残すための --no-dedup を付ける:
      psv_rescore.py games.psv --output games_scored.psv --engine ... --depth 8 --no-dedup --keep-result
  yo_selfplay_psv.py --input-psv games.psv ... で、自己対局と同じように逆順解析して評価値を入れることもできる
  (枝分かれ局面・tree.psv なども出せる。出力の PSV は対局の順のまま渡す)。
  --score comment にすると、棋譜のコメントの評価値を使う (コメントに評価値がない局面は書かない)。
    CSA : 指し手の後の「'** 123 ...」「'* 123 ...」(floodgate の形式)
    KIF / KI2 : 指し手の後の「*」で始まるコメントの「評価値 123」「評価値=123」 (ShogiGUI・将棋所などの解析の形式)
  コメントの評価値は「指し手を指した後の局面」のものとして、その局面のレコードに入れる (読み筋がその局面から始まるため)。
  評価値の向きは --comment-view で指定する: mover (指した側から見た値。floodgate・将棋所の対局のコメント) /
  black (先手から見た値。ShogiGUI の解析など)。向きが逆だと、評価値と勝敗の向きの一致率が 50% を下回るので、
  変換の最後に注意を表示する。評価値の尺度はエンジンごとに違うので、学習には psv_rescore.py で入れ直した値を勧める。

勝敗
  「まで77手で先手の勝ち」のような行、終局の指し手 (投了・詰み・切れ負け・反則勝ち/負け・入玉勝ち・千日手・持将棋)、
  CSA の %TORYO などと floodgate の「'summary:」行から決める。中断や結果の書いていない棋譜は、
  --unknown-result skip (既定) なら書かない (draw なら引き分けとして書く)。

読める棋譜
  - KIF (.kif は cp932、.kifu は UTF-8)、KI2 (.ki2 は cp932、.ki2u は UTF-8)、CSA (V2 / V2.1 / V2.2 / V3.0)。
    文字コードは中身を見て UTF-8 か cp932 かを決める (--encoding で指定もできる)。
  - 平手・駒落ち (手合割)、局面図 (KIF / KI2 の BOD、CSA の P1〜P9・PI・P+/P-) から始まる棋譜。
  - KI2 の「右・左・直・上・引・寄・打・成・不成」。KIF / KI2 の変化 (分岐) は本譜だけを読む。
  - CSA の 1 ファイルに複数の対局 (「/」で区切ったもの)。KIF で 1 ファイルに続けて書いた複数の対局。
  - 指し手が非合法・読めないときは、その手の前までを書き、勝敗が分かっていればその勝敗を使う
    (反則負けで終わった対局など)。読めない手の後に指し手が続いていれば、その対局は書かない。

そのほか
  - 入力にはファイル・フォルダ (中の .kif / .kifu / .ki2 / .ki2u / .csa をすべて。サブフォルダも)・ワイルドカード・
    --input-list (1 行に 1 つ) を指定できる。ファイルの順は名前の順 (何度実行しても同じ出力になる)。
  - 同じ対局 (開始局面と指し手がすべて同じ) が何度もあれば 1 つだけ書く (--no-dedup-games で全部書く)。
  - --kifu-out を付けると、yo_selfplay_psv.py の --kifu-out と同じ形の JSONL を書く
    (psv_check.py --kifu / psv_drop_maxmoves.py --kifu がそのまま使える)。
  - --min-rate R: CSA の「'black_rate:」「'white_rate:」(floodgate) で、両者のレーティングが R 以上の対局だけ書く。
  - CPU の数だけのプロセスで並列に読む (--jobs)。出力の順は 1 プロセスのときと同じ。

使い方
  kifu_to_psv.py D:\\kifu\\floodgate -o games.psv --kifu-out games.jsonl
  kifu_to_psv.py *.kif *.ki2 -o games.psv --min-moves 30
  kifu_to_psv.py D:\\kifu\\floodgate -o fg.psv --score comment --comment-view mover --min-rate 3500

必要なもの: Python 3.15 (3.10 以降なら動く), ``pip install numpy cshogi``
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import logging
import os
import re
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

try:
    import cshogi
except ImportError:  # main で知らせる
    cshogi = None

log = logging.getLogger("kifu_to_psv")

PSV_STRUCT = struct.Struct("<32shHHbB")
VALUE_MATE = 32000
EXT_FORMAT = {".kif": "kif", ".kifu": "kif", ".ki2": "ki2", ".ki2u": "ki2", ".csa": "csa"}
STARTPOS = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1"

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

# 駒の名前 → (成っていない駒の種類 1〜8, 成っているか)。種類は cshogi と同じ (歩 1 香 2 桂 3 銀 4 角 5 飛 6 金 7 玉 8)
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
HAND_ORDER = (6, 5, 7, 4, 3, 2, 1)  # SFEN の持ち駒の順 (飛 角 金 銀 桂 香 歩)
HAND_TYPE = (1, 2, 3, 4, 7, 5, 6)  # cshogi の持ち駒の番号 (歩 香 桂 銀 金 角 飛) → 駒の種類
INITIAL_COUNT = {1: 18, 2: 4, 3: 4, 4: 4, 5: 2, 6: 2, 7: 4, 8: 2}

ZEN_DIGIT = {c: i + 1 for i, c in enumerate("１２３４５６７８９")}
ZEN_DIGIT.update({str(i): i for i in range(1, 10)})
KAN_DIGIT = {c: i + 1 for i, c in enumerate("一二三四五六七八九")}
KAN_DIGIT.update(ZEN_DIGIT)

_SQ = r"([1-9１-９])([1-9１-９一二三四五六七八九])"
_PIECE = r"(成香|成桂|成銀|[歩香桂銀金角飛玉王と杏圭全馬竜龍])"
RE_KIF_MOVE = re.compile(r"^\s*([0-9]+)\s+(.*?)\s*(?:\(\s*[0-9:]+\s*/\s*[0-9:]*\s*\))?\s*\+?\s*$")
RE_KIF_MOVE_BODY = re.compile(r"^(?:" + _SQ + r"|同[\s　]*)" + _PIECE + r"(不成|生|成|打)?(?:\((\d)(\d)\))?")
RE_KI2_MOVE = re.compile(r"([▲△▽☗☖])(?:" + _SQ + r"|同[\s　]*)" + _PIECE + r"([右左直上引寄行入]*)(不成|生|成|打)?")
RE_RESULT = re.compile(r"まで、?\s*(\d+)\s*手(?:目)?で(.*)")
RE_EVAL = re.compile(r"評価値[\s　=:：]*([+\-−－]?\d+)(?!\d)")
RE_CSA_EVAL = re.compile(r"^'\*{1,2}\s*([+\-]?\d+)(?:\s|$)")
RE_CSA_MOVE = re.compile(r"^([+-])(\d\d)(\d\d)([A-Z]{2})$")

# 終局の指し手 → (勝つのはどちらか: "stm" 手番側 / "other" 手番でない側 / "draw" / None 分からない, 理由)
KIF_SPECIAL = {
    "投了": ("other", "resign"), "詰み": ("other", "mate"), "切れ負け": ("other", "time_loss"),
    "時間切れ": ("other", "time_loss"), "反則勝ち": ("stm", "illegal"), "反則負け": ("other", "illegal"),
    "入玉勝ち": ("stm", "declaration"), "宣言勝ち": ("stm", "declaration"), "入玉宣言": ("stm", "declaration"), "千日手": ("draw", "repetition"),
    "持将棋": ("draw", "jishogi"), "中断": (None, "abort"), "不詰": (None, "abort"), "封じ手": (None, "abort"),
    "エラー": (None, "abort"),
}
CSA_SPECIAL = {
    "%TORYO": ("other", "resign"), "%TSUMI": ("other", "mate"), "%TIME_UP": ("other", "time_loss"),
    "%ILLEGAL_MOVE": ("stm", "illegal"), "%KACHI": ("stm", "declaration"), "%SENNICHITE": ("draw", "repetition"),
    "%JISHOGI": ("draw", "jishogi"), "%HIKIWAKE": ("draw", "draw"), "%MAX_MOVES": ("draw", "max_moves"),
    "%CHUDAN": (None, "abort"), "%MATTA": (None, "abort"), "%FUZUMI": (None, "abort"), "%ERROR": (None, "abort"),
}


class KifuError(Exception):
    pass


@dataclass
class Game:
    source: str
    sfen: str = STARTPOS
    start_ply: int = 1
    moves: list[int] = field(default_factory=list)  # cshogi の指し手
    usi: list[str] = field(default_factory=list)
    comment_scores: dict[int, int] = field(default_factory=dict)  # 指し手 k (0 から) を指した後の局面の評価値 (コメントの値のまま)
    winner: int | None = None  # 0 先手 / 1 後手 / None 引き分けか不明
    result: str = "unknown"  # "black" / "white" / "draw" / "unknown"
    reason: str = "unknown"
    error: str | None = None  # 読めなかった指し手 (その手の前までを使う)
    conflict: bool = False  # 結果の行 (まで…) と終局の指し手の勝敗が食い違った (終局の指し手を使った)
    trailing: bool = False  # 読めなかった手の後にまだ指し手があった
    names: tuple[str, str] = ("", "")
    rates: list[float | None] = field(default_factory=lambda: [None, None])


# ---------------------------------------------------------------------------
# 開始局面
# ---------------------------------------------------------------------------


def kanji_number(s: str) -> int:
    """「十八」「三」「」(=1) などを数にする。"""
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


def board_to_sfen(cells: list[list[tuple[int, int, bool] | None]], hands: list[dict[int, int]], turn: int,
                  ply: int) -> str:
    """cells[段 0〜8][筋 9〜1 の順 (左から)] = (色, 種類, 成り) を SFEN にする。"""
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
        for pt in HAND_ORDER:
            n = hands[color].get(pt, 0)
            if n:
                ch = SFEN_LETTER[pt]
                hand += (str(n) if n > 1 else "") + (ch.upper() if color == 0 else ch)
    return f"{'/'.join(rows)} {'b' if turn == 0 else 'w'} {hand or '-'} {max(1, ply)}"


def parse_hand_kif(text: str) -> dict[int, int]:
    """「飛　角　金二　歩十八」「なし」を {種類: 枚数} にする。"""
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
    if turn is None:
        turn = 0
    return board_to_sfen(rows, hands, turn, start_no or 1), start_no or 1


def parse_csa_position(lines: list[str]) -> str:
    """CSA の開始局面 (PI / P1〜P9 / P+ / P- と手番の行) を SFEN にする。"""
    cells: list[list] = [[None] * 9 for _ in range(9)]
    hands: list[dict[int, int]] = [{}, {}]
    turn = 0
    have_board = False
    al: list[int] = []  # 00AL の色
    for ln in lines:
        if ln.startswith("PI"):
            for r, row in enumerate(STARTPOS.split()[0].split("/")):
                c = 0
                for ch in row:
                    if ch.isdigit():
                        c += int(ch)
                        continue
                    cells[r][c] = (0 if ch.isupper() else 1, {v: k for k, v in SFEN_LETTER.items()}[ch.lower()], False)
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
        for pt in HAND_ORDER:
            rest = INITIAL_COUNT[pt] - used[pt]
            if rest > 0:
                hands[al[-1]][pt] = hands[al[-1]].get(pt, 0) + rest
    return board_to_sfen(cells, hands, turn, 1)


# ---------------------------------------------------------------------------
# 指し手
# ---------------------------------------------------------------------------


def sq_index(file: int, rank: int) -> int:
    return (file - 1) * 9 + (rank - 1)


def usi_square(file: int, rank: int) -> str:
    return f"{file}{chr(ord('a') + rank - 1)}"


def piece_type_at(board, sq: int) -> int:
    return board.piece(sq) & 15


def kif_move(board, to: tuple[int, int] | None, last_to: tuple[int, int] | None, piece: str, suffix: str | None,
             frm: tuple[int, int] | None) -> int:
    """KIF の指し手 (移動元つき) を cshogi の指し手にする。"""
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
        if piece_type_at(board, sq_index(*frm)) != want:
            raise KifuError(f"移動元の駒が違います ({usi})")
    m = board.move_from_usi(usi)
    if not m or not board.is_legal(m):
        raise KifuError(f"非合法手です ({usi})")
    return m


def ki2_move(board, to: tuple[int, int] | None, last_to: tuple[int, int] | None, piece: str, mods: str,
             suffix: str | None) -> int:
    """KI2 の指し手 (移動元なし。右・左・直・上・引・寄・打で区別) を cshogi の指し手にする。"""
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
            if not promoted and HAND_TYPE[cshogi.move_drop_hand_piece(m)] == pt:
                drops.append(m)
            continue
        if piece_type_at(board, cshogi.move_from(m)) != want:
            continue
        is_promo = cshogi.move_is_promotion(m)
        if suffix == "成":
            if not is_promo:
                continue
        elif is_promo:  # 「成」がなければ成らない手 (不成 と同じ)
            continue
        moves.append(m)
    if suffix == "打":
        cand = drops
    elif moves:
        cand = moves  # 盤上の駒が動けるなら、「打」がないのは盤上の駒の手
    else:
        cand = drops
    if len(cand) > 1 and cand is moves:
        fwd = -1 if turn == 0 else 1  # 前に進むと段 (0 が一段目) がこの向きに変わる

        def rank_of(m: int) -> int:
            return cshogi.move_from(m) % 9

        def file_of(m: int) -> int:
            return cshogi.move_from(m) // 9  # 0 = 1 筋

        dy = {m: (to_sq % 9 - rank_of(m)) * fwd for m in cand}  # 正 = 前に進む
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
            # 先手から見て右 = 筋の小さい方。後手から見て右 = 筋の大きい方
            right = min(files) if turn == 0 else max(files)
            left = max(files) if turn == 0 else min(files)
            cand = [m for m in cand if file_of(m) == (right if "右" in mods else left)]
    if len(cand) != 1:
        raise KifuError(f"指し手を 1 つに決められません ({len(cand)} 通り)")
    return cand[0]


def csa_move(board, tok: str) -> int:
    m = RE_CSA_MOVE.match(tok)
    if not m:
        raise KifuError(f"CSA の指し手が読めません: {tok}")
    if (m.group(1) == "+") != (board.turn == 0):
        raise KifuError(f"手番が違います: {tok}")
    mv = board.move_from_csa(tok[1:])
    if not mv or not board.is_legal(mv):
        raise KifuError(f"非合法手です: {tok}")
    return mv


# ---------------------------------------------------------------------------
# 勝敗
# ---------------------------------------------------------------------------


def set_winner(g: Game, who: str | None, reason: str, stm: int) -> None:
    """who: "stm" 手番側が勝ち / "other" 手番でない側が勝ち / "draw" / None (不明)。"""
    g.reason = reason
    if who == "draw":
        g.winner, g.result = None, "draw"
    elif who in ("stm", "other"):
        g.winner = stm if who == "stm" else 1 - stm
        g.result = "black" if g.winner == 0 else "white"
    else:
        g.winner, g.result = None, "unknown"


def apply_summary(g: Game, text: str) -> None:
    """「まで77手で先手の勝ち」の「で」の後ろを読む。

    終局の指し手 (投了・詰みなど、盤面から勝ちが決まるもの) で勝敗が決まっていれば、そちらを使う
    (結果の行は、駒落ちで先手・後手を取り違えるソフトがあるため)。終局の指し手がない・中断・引き分けのときは、
    結果の行を使う (連続王手の千日手で勝ち負けが付いたときなど)。"""
    if g.result in ("black", "white"):
        probe = Game(source=g.source)
        _apply_summary(probe, text)
        if probe.result in ("black", "white", "draw") and probe.result != g.result:
            g.conflict = True
        return
    _apply_summary(g, text)


def _apply_summary(g: Game, text: str) -> None:
    t = text.strip()
    side = None
    m = re.search(r"(先手|下手|後手|上手)", t)
    if m:
        side = 0 if m.group(1) in ("先手", "下手") else 1
    if side is not None and "勝" in t and "負" not in t:
        win = side
    elif side is not None and "負" in t:
        win = 1 - side
    else:
        win = None
    if win is not None:
        g.winner = win
        g.result = "black" if win == 0 else "white"
        if "連続王手" in t:
            g.reason = "perpetual_check"
        elif "反則" in t:
            g.reason = "illegal"
        elif "入玉" in t or "宣言" in t:
            g.reason = "declaration"
        elif "時間" in t or "切れ" in t:
            g.reason = "time_loss"
        elif "詰" in t:
            g.reason = "mate"
        elif g.reason in ("unknown", "abort"):
            g.reason = "resign"
        return
    if "千日手" in t:
        g.winner, g.result, g.reason = None, "draw", "repetition"
    elif "持将棋" in t or "引き分け" in t or "引分" in t:
        g.winner, g.result, g.reason = None, "draw", "jishogi"
    elif "中断" in t:
        g.winner, g.result, g.reason = None, "unknown", "abort"


# ---------------------------------------------------------------------------
# 棋譜を読む
# ---------------------------------------------------------------------------


def decode(data: bytes, ext: str, encoding: str) -> str:
    if encoding != "auto":
        return data.decode(encoding, errors="replace")
    try:
        return data.decode("utf-8-sig")  # cp932 の日本語が UTF-8 として正しく読めることはまずない
    except UnicodeDecodeError:
        return data.decode("cp932", errors="replace")


KIF_HEADER_KEYS = ("開始日時", "終了日時", "棋戦", "手合割", "先手", "後手", "下手", "上手", "場所", "持ち時間", "戦型", "表題")


def split_kif_games(lines: list[str]) -> list[list[str]]:
    """1 ファイルに続けて書いた KIF の対局を分ける (指し手の後に、また対局の情報の行が出てきたら次の対局)。"""
    games: list[list[str]] = [[]]
    seen_move = False
    for ln in lines:
        s = ln.strip()
        head = s.split("：", 1)[0] if "：" in s else None
        if seen_move and head in KIF_HEADER_KEYS:
            games.append([])
            seen_move = False
        games[-1].append(ln)
        if RE_KIF_MOVE.match(ln) and not s.startswith("手数"):
            seen_move = True
        if s.startswith("▲") or s.startswith("△") or s.startswith("☗") or s.startswith("☖"):
            seen_move = True
    return [g for g in games if any(x.strip() for x in g)]


def header_start(g: Game, lines: list[str]) -> None:
    """KIF / KI2 の対局の情報と開始局面を読む。"""
    for ln in lines:
        s = ln.strip()
        m = re.match(r"^(先手|下手)[：:](.*)$", s)
        if m:
            g.names = (m.group(2).strip(), g.names[1])
        m = re.match(r"^(後手|上手)[：:](.*)$", s)
        if m:
            g.names = (g.names[0], m.group(2).strip())
        m = re.match(r"^手合割[：:](.*)$", s)
        if m:
            name = m.group(1).strip()
            if name in HANDICAP_SFENS:
                g.sfen = HANDICAP_SFENS[name]
            elif name not in ("", "その他"):
                raise KifuError(f"手合割が分かりません: {name}")
    bod = parse_bod(lines)
    if bod is not None:
        g.sfen, g.start_ply = bod
    else:
        g.sfen = g.sfen.rsplit(" ", 1)[0] + f" {g.start_ply}"


def parse_kif(text: str, source: str) -> list[Game]:
    out = []
    lines = text.splitlines()
    for k, glines in enumerate(split_kif_games(lines)):
        g = Game(source=f"{source}#{k}" if k else source)
        try:
            # 対局の情報と局面図は、最初の指し手 (「手数----指手」の行) より前
            head_end = next((i for i, ln in enumerate(glines) if re.match(r"^\s*手数-", ln)), None)
            if head_end is None:
                head_end = next((i for i, ln in enumerate(glines) if RE_KIF_MOVE.match(ln)), len(glines))
            header_start(g, glines[:head_end])
            board = cshogi.Board(g.sfen)
            last_to = None
            summary = None
            ended = False
            for ln in glines[head_end:]:
                s = ln.strip()
                if s.startswith("変化"):
                    break  # 分岐は読まない (本譜だけ)
                if s.startswith("*") or s.startswith("#") or s.startswith("&"):
                    if s.startswith("*") and g.moves:
                        m = RE_EVAL.search(s)
                        if m and len(g.moves) - 1 not in g.comment_scores:
                            g.comment_scores[len(g.moves) - 1] = int(m.group(1).replace("−", "-").replace("－", "-"))
                    continue
                m = RE_RESULT.search(s)
                if m and s.startswith("まで"):
                    summary = m.group(2)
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
                    set_winner(g, who, reason, board.turn)
                    ended = True  # この後の「まで…」の行は読む
                    continue
                if g.error is not None:
                    g.trailing = True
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
                g.moves.append(mv)
                g.usi.append(cshogi.move_to_usi(mv))
                board.push(mv)
                last_to = (cshogi.move_to(mv) // 9 + 1, cshogi.move_to(mv) % 9 + 1)
            if summary is not None:
                apply_summary(g, summary)
        except KifuError as e:
            g.error, g.moves, g.usi, g.trailing = str(e), [], [], True
        out.append(g)
    return out


def parse_ki2(text: str, source: str) -> list[Game]:
    out = []
    lines = text.splitlines()
    for k, glines in enumerate(split_kif_games(lines)):
        g = Game(source=f"{source}#{k}" if k else source)
        try:
            head_end = next((i for i, ln in enumerate(glines) if ln.lstrip().startswith(("▲", "△", "▽", "☗", "☖"))),
                            len(glines))
            header_start(g, glines[:head_end])
            board = cshogi.Board(g.sfen)
            last_to = None
            summary = None
            for ln in glines[head_end:]:
                s = ln.strip()
                if s.startswith("変化"):
                    break
                if s.startswith("*"):
                    if g.moves:
                        m = RE_EVAL.search(s)
                        if m and len(g.moves) - 1 not in g.comment_scores:
                            g.comment_scores[len(g.moves) - 1] = int(m.group(1).replace("−", "-").replace("－", "-"))
                    continue
                m = RE_RESULT.search(s)
                if m and s.startswith("まで"):
                    summary = m.group(2)
                    continue
                for tok in RE_KI2_MOVE.finditer(s):
                    if g.error is not None:
                        g.trailing = True
                        break
                    color = 0 if tok.group(1) in ("▲", "☗") else 1
                    if color != board.turn:
                        g.error = f"{len(g.moves) + 1} 手目: 手番が違います ({tok.group(0)})"
                        break
                    to = (ZEN_DIGIT[tok.group(2)], KAN_DIGIT[tok.group(3)]) if tok.group(2) else None
                    try:
                        mv = ki2_move(board, to, last_to, tok.group(4), tok.group(5), tok.group(6))
                    except KifuError as e:
                        g.error = f"{len(g.moves) + 1} 手目: {e} ({tok.group(0)})"
                        break
                    g.moves.append(mv)
                    g.usi.append(cshogi.move_to_usi(mv))
                    board.push(mv)
                    last_to = (cshogi.move_to(mv) // 9 + 1, cshogi.move_to(mv) % 9 + 1)
                if g.error is None:
                    special = next((x for x in KIF_SPECIAL if re.search(r"[▲△▽☗☖]" + x, s)), None)
                    if special is not None:
                        who, reason = KIF_SPECIAL[special]
                        set_winner(g, who, reason, board.turn)
            if summary is not None:
                apply_summary(g, summary)
        except KifuError as e:
            g.error, g.moves, g.usi, g.trailing = str(e), [], [], True
        out.append(g)
    return out


def parse_csa(text: str, source: str) -> list[Game]:
    out = []
    blocks: list[list[str]] = [[]]
    for raw in text.splitlines():
        ln = raw.strip()
        if ln == "/":
            blocks.append([])
            continue
        if ln.startswith("'"):
            blocks[-1].append(ln)  # コメントは「,」で分けない
            continue
        for part in ln.split(","):
            part = part.strip()
            if part:
                blocks[-1].append(part)
    for k, lines in enumerate(b for b in blocks if b):
        g = Game(source=f"{source}#{k}" if k else source)
        try:
            pos_lines = []
            i = 0
            names = ["", ""]
            while i < len(lines):
                ln = lines[i]
                if ln.startswith("N+"):
                    names[0] = ln[2:]
                elif ln.startswith("N-"):
                    names[1] = ln[2:]
                elif ln.startswith("P") or ln in ("+", "-"):
                    pos_lines.append(ln)
                    if ln in ("+", "-"):
                        i += 1
                        break
                elif ln[0] in "+-%" and len(ln) > 1:
                    break
                elif ln.startswith("'"):
                    rate = re.match(r"^'(black|white)_rate:(?:.*):([\d.]+)\s*$", ln)
                    if rate:
                        g.rates[0 if rate.group(1) == "black" else 1] = float(rate.group(2))
                i += 1
            g.names = (names[0], names[1])
            g.sfen = parse_csa_position(pos_lines)
            board = cshogi.Board(g.sfen)
            summary = None
            ended = False
            for ln in lines[i:]:
                if ln.startswith("'"):
                    m = RE_CSA_EVAL.match(ln)
                    if m and g.moves and len(g.moves) - 1 not in g.comment_scores:
                        g.comment_scores[len(g.moves) - 1] = int(m.group(1))
                    rate = re.match(r"^'(black|white)_rate:(?:.*):([\d.]+)\s*$", ln)
                    if rate:
                        g.rates[0 if rate.group(1) == "black" else 1] = float(rate.group(2))
                    if ln.startswith("'summary:"):
                        summary = ln
                    continue
                if ln.startswith("T") or ln.startswith("$") or ln.startswith("V") or ln.startswith("N"):
                    continue
                if ended:
                    continue
                if ln.startswith("%"):
                    key = ln.split()[0]
                    if key in ("%+ILLEGAL_ACTION", "%-ILLEGAL_ACTION"):
                        set_winner(g, "other" if (key[1] == "+") == (board.turn == 0) else "stm", "illegal", board.turn)
                    elif key in CSA_SPECIAL:
                        who, reason = CSA_SPECIAL[key]
                        set_winner(g, who, reason, board.turn)
                    ended = True  # この後の「'summary:」などのコメントは読む
                    continue
                if ln[0] in "+-":
                    if g.error is not None:
                        g.trailing = True
                        continue
                    try:
                        mv = csa_move(board, ln)
                    except KifuError as e:
                        g.error = f"{len(g.moves) + 1} 手目: {e}"
                        continue
                    g.moves.append(mv)
                    g.usi.append(cshogi.move_to_usi(mv))
                    board.push(mv)
            if summary is not None:
                apply_csa_summary(g, summary)
        except KifuError as e:
            g.error, g.moves, g.usi, g.trailing = str(e), [], [], True
        out.append(g)
    return out


def apply_csa_summary(g: Game, line: str) -> None:
    """floodgate の「'summary:toryo:名前A win:名前B lose」を読む (終局の指し手より、こちらを優先する)。

    floodgate は先手・後手の順に書く。名前で先手・後手を決め、2 人の名前が同じか N+ / N- がないときは順番で決める。"""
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
    by_name = {}
    if g.names[0] and g.names[1] and g.names[0] != g.names[1]:
        by_name = {name: res for name, res in pairs}
    res_of = [by_name.get(g.names[c]) if by_name else pairs[c][1] for c in (0, 1)]
    if res_of[0] is None or res_of[1] is None:
        res_of = [pairs[0][1], pairs[1][1]]
    if res_of == ["draw", "draw"]:
        g.winner, g.result = None, "draw"
        g.reason = {"sennichite": "repetition", "max_moves": "max_moves"}.get(reason, "jishogi" if "jishogi" in reason else "draw")
        return
    if "win" in res_of and "lose" in res_of:
        color = res_of.index("win")
        g.winner, g.result = color, "black" if color == 0 else "white"
        g.reason = {"toryo": "resign", "time up": "time_loss", "time_up": "time_loss", "kachi": "declaration",
                    "illegal move": "illegal", "tsumi": "mate", "oute_sennichite": "perpetual_check",
                    "outesennichite": "perpetual_check"}.get(reason, g.reason if g.reason != "unknown" else reason)
        return
    if "abnormal" in reason or "chudan" in reason:
        g.winner, g.result, g.reason = None, "unknown", "abort"


def read_games(path: str, fmt: str | None, encoding: str) -> list[Game]:
    p = Path(path)
    ext = p.suffix.lower()
    kind = fmt or EXT_FORMAT.get(ext)
    if kind is None:
        raise KifuError(f"形式が分かりません (拡張子 {ext})。--format で指定してください")
    text = decode(p.read_bytes(), ext, encoding)
    if kind == "kif":
        return parse_kif(text, path)
    if kind == "ki2":
        return parse_ki2(text, path)
    return parse_csa(text, path)


# ---------------------------------------------------------------------------
# 変換 (並列に呼ばれる)
# ---------------------------------------------------------------------------


@dataclass
class Converted:
    """1 局を変換した結果 (メインのプロセスに返す)。"""
    source: str
    status: str  # "ok" / 書かない理由
    digest: bytes = b""
    psv: bytes = b""
    record: dict | None = None  # --kifu-out の 1 行
    n_written: int = 0
    reason: str = ""
    result: str = "draw"  # "black" / "white" / "draw" (書いた対局の勝敗)
    conflict: bool = False
    error: str | None = None
    agree: tuple[int, int] = (0, 0)  # コメントの評価値の符号と勝敗の向きが (一致した, 比べた) 数


def convert_game(g: Game, cfg: dict) -> Converted:
    res = Converted(source=g.source, status="ok", reason=g.reason, error=g.error)
    if g.error is not None and (g.trailing or not g.moves):
        res.status = "error"
        return res
    if g.result == "unknown":
        if cfg["unknown_result"] == "skip":
            res.status = "unknown_result"
            return res
        g.winner = None
    if len(g.moves) < cfg["min_moves"]:
        res.status = "short"
        return res
    if cfg["min_rate"] is not None and not all(r is not None and r >= cfg["min_rate"] for r in g.rates):
        res.status = "rate"
        return res
    res.result = g.result if g.result in ("black", "white") else "draw"
    res.conflict = g.conflict
    res.digest = hashlib.blake2b((g.sfen + " " + " ".join(g.usi)).encode(), digest_size=12).digest()
    board = cshogi.Board(g.sfen)
    arr = np.zeros(32, dtype=np.uint8)
    rows = []
    plies = []
    agree = [0, 0]
    for k, mv in enumerate(g.moves):
        ply = g.start_ply + k
        stm = board.turn
        score = 0
        ok = ply >= cfg["min_ply"]
        if cfg["score"] == "comment":
            c = g.comment_scores.get(k - 1)  # 1 つ前の手 (この局面を作った手) の後のコメント
            if c is None:
                ok = False
            else:
                v = c if cfg["comment_view"] == "black" else -c  # mover: 1 つ前の手を指した側 = 手番でない側
                if cfg["comment_view"] == "black" and stm == 1:
                    v = -v
                score = max(-VALUE_MATE, min(VALUE_MATE, v))
        result = 0 if g.winner is None else (1 if g.winner == stm else -1)
        if ok:
            board.to_psfen(arr)
            m16 = cshogi.move16_to_psv(cshogi.move16(mv))
            rows.append(PSV_STRUCT.pack(arr.tobytes(), score, m16, min(ply, 0xFFFF), result, 0))
            if cfg["score"] == "comment" and result != 0 and score != 0:
                agree[1] += 1
                agree[0] += (score > 0) == (result > 0)
        plies.append({"ply": ply, "move": g.usi[k], "score": score if ok else None, "written": ok})
        board.push(mv)
    res.psv = b"".join(rows)
    res.n_written = len(rows)
    res.agree = (agree[0], agree[1])
    if cfg["kifu_out"]:
        res.record = {
            "game": 0, "position": "startpos" if g.sfen.rsplit(" ", 1)[0] == STARTPOS.rsplit(" ", 1)[0] else f"sfen {g.sfen}",
            "winner": g.result if g.result in ("black", "white") else "draw",
            "reason": g.reason, "plies": plies, "source": g.source,
            "black": g.names[0], "white": g.names[1],
        }
    return res


def convert_files(paths: list[str], cfg: dict) -> list[Converted]:
    out: list[Converted] = []
    for p in paths:
        try:
            games = read_games(p, cfg["format"], cfg["encoding"])
        except (OSError, KifuError) as e:
            out.append(Converted(source=p, status="error", error=str(e)))
            continue
        for g in games:
            out.append(convert_game(g, cfg))
    return out


# ---------------------------------------------------------------------------
# 本体
# ---------------------------------------------------------------------------


def read_input_list(path: Path) -> list[Path]:
    if not path.is_file():
        raise SystemExit(f"--input-list のファイルが見つかりません: {path}")
    data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp932", errors="replace")
    out = []
    for line in text.splitlines():
        s = line.strip().strip('"').strip()
        if s and not s.startswith("#"):
            p = Path(s)
            out.append(p if p.is_absolute() else path.parent / p)
    return out


def collect_inputs(paths: list[Path], lists: list[Path] | None, fmt: str | None) -> list[str]:
    raw = list(paths)
    for lst in lists or []:
        raw += read_input_list(lst)
    out: list[str] = []
    seen: set[str] = set()

    def add(p: Path) -> None:
        r = str(p.resolve())
        if r not in seen:
            seen.add(r)
            out.append(r)

    for p in raw:
        if p.is_dir():
            found = []
            for root, dirs, files in os.walk(p):
                dirs.sort()
                for f in sorted(files):
                    if Path(f).suffix.lower() in EXT_FORMAT:
                        found.append(Path(root) / f)
            for f in found:
                add(f)
        elif p.exists():
            add(p)
        elif any(ch in str(p) for ch in "*?["):
            matched = sorted(glob.glob(str(p), recursive=True))
            if not matched:
                raise SystemExit(f"一致するファイルがありません: {p}")
            for m in matched:
                if Path(m).is_file() and (fmt or Path(m).suffix.lower() in EXT_FORMAT):
                    add(Path(m))
        else:
            raise SystemExit(f"見つかりません: {p}")
    return out


STATUS_NAMES = {
    "error": "棋譜が読めない (途中に非合法手・読めない手があり、その後にも指し手が続く)",
    "unknown_result": "勝敗が分からない (中断・結果の書いていない棋譜。--unknown-result draw で引き分けとして書ける)",
    "short": "指し手が --min-moves より少ない",
    "rate": "レーティングが --min-rate より低いか書いていない",
    "duplicate": "同じ対局がすでにあった (--no-dedup-games で全部書く)",
}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="棋譜 (KIF / KIFU / KI2 / KI2U / CSA) を PSV に変換する",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("inputs", type=Path, nargs="*", help="棋譜ファイル・フォルダ (サブフォルダも)・ワイルドカード")
    p.add_argument("--input-list", type=Path, action="append", metavar="TXT", help="棋譜のパスを 1 行に 1 つ書いたファイル")
    p.add_argument("-o", "--output", type=Path, required=True, help="出力 PSV")
    p.add_argument("--kifu-out", type=Path, default=None,
                   help="yo_selfplay_psv.py の --kifu-out と同じ形の JSONL (psv_check.py --kifu などで使える)")
    p.add_argument("--format", choices=["kif", "ki2", "csa"], default=None, help="拡張子によらず、この形式として読む")
    p.add_argument("--encoding", default="auto", help="文字コード (auto: UTF-8 として読めなければ cp932)")
    p.add_argument("--score", choices=["zero", "comment"], default="zero",
                   help="zero: 評価値は 0 (あとで psv_rescore.py --keep-result で入れる) / comment: 棋譜のコメントの評価値")
    p.add_argument("--comment-view", choices=["mover", "black"], default="mover",
                   help="コメントの評価値の向き。mover: 指した側から見た値 (floodgate など) / black: 先手から見た値")
    p.add_argument("--unknown-result", choices=["skip", "draw"], default="skip",
                   help="勝敗が分からない対局 (中断など) を書かないか、引き分けとして書くか")
    p.add_argument("--min-moves", type=int, default=1, help="指し手がこれより少ない対局は書かない")
    p.add_argument("--min-ply", type=int, default=1, help="手数がこれ未満の局面は書かない (対局は書く)")
    p.add_argument("--min-rate", type=float, default=None,
                   help="CSA の black_rate / white_rate (floodgate) が両方この値以上の対局だけ書く")
    p.add_argument("--no-dedup-games", action="store_true", help="同じ対局が何度あっても全部書く")
    p.add_argument("--jobs", type=int, default=0, help="棋譜を読むプロセスの数 (0 なら CPU の数)")
    p.add_argument("--force", action="store_true", help="出力ファイルがあっても上書きする")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    if cshogi is None:
        raise SystemExit("cshogi が見つかりません (pip install cshogi)")
    if not args.inputs and not args.input_list:
        raise SystemExit("棋譜のファイルかフォルダを指定してください")
    for o in (args.output, args.kifu_out):
        if o is not None and o.exists() and not args.force:
            raise SystemExit(f"出力ファイルがすでにあります (上書きするなら --force): {o}")
    files = collect_inputs(args.inputs, args.input_list, args.format)
    if not files:
        raise SystemExit("棋譜のファイルが見つかりません (.kif / .kifu / .ki2 / .ki2u / .csa)")
    log.info("棋譜のファイル %s 個", f"{len(files):,}")

    cfg = {"format": args.format, "encoding": args.encoding, "score": args.score, "comment_view": args.comment_view,
           "unknown_result": args.unknown_result, "min_moves": args.min_moves, "min_ply": args.min_ply,
           "min_rate": args.min_rate, "kifu_out": args.kifu_out is not None}
    jobs = args.jobs if args.jobs > 0 else (os.cpu_count() or 1)
    per_task = max(1, min(256, len(files) // (jobs * 8) or 1))
    tasks = [files[i:i + per_task] for i in range(0, len(files), per_task)]

    tmp_psv = args.output.with_name(args.output.name + ".tmp")
    tmp_js = args.kifu_out.with_name(args.kifu_out.name + ".tmp") if args.kifu_out else None
    seen: set[bytes] = set()
    status: dict[str, int] = {}
    reasons: dict[str, int] = {}
    results = {"black": 0, "white": 0, "draw": 0}
    examples: list[str] = []
    n_games = n_pos = 0
    agree = [0, 0]
    n_conflict = [0]
    t0 = last = time.monotonic()
    done_files = 0
    with open(tmp_psv, "wb") as fp, (open(tmp_js, "w", encoding="utf-8", newline="\n") if tmp_js else
                                      open(os.devnull, "w")) as fj:
        def handle(batch: list[Converted]) -> None:
            nonlocal n_games, n_pos
            for c in batch:
                if c.error is not None and len(examples) < 10:
                    examples.append(f"{c.source}: {c.error}")
                if c.status == "ok" and not args.no_dedup_games:
                    if c.digest in seen:
                        c.status = "duplicate"
                    else:
                        seen.add(c.digest)
                status[c.status] = status.get(c.status, 0) + 1
                if c.status != "ok":
                    continue
                if c.n_written == 0:
                    status["no_position"] = status.get("no_position", 0) + 1
                fp.write(c.psv)
                if c.record is not None:
                    c.record["game"] = n_games
                    fj.write(json.dumps(c.record, ensure_ascii=False) + "\n")
                n_games += 1
                n_pos += c.n_written
                reasons[c.reason] = reasons.get(c.reason, 0) + 1
                results[c.result] += 1
                n_conflict[0] += c.conflict
                agree[0] += c.agree[0]
                agree[1] += c.agree[1]

        if jobs > 1 and len(tasks) > 1:
            with ProcessPoolExecutor(min(jobs, 61)) as ex:
                for paths, batch in zip(tasks, ex.map(convert_files, tasks, [cfg] * len(tasks))):
                    handle(batch)
                    done_files += len(paths)
                    if time.monotonic() - last >= 2.0:
                        last = time.monotonic()
                        print(f"\r  {done_files / len(files):.1%} ({last - t0:.0f}s)", end="", file=sys.stderr, flush=True)
        else:
            for paths in tasks:
                handle(convert_files(paths, cfg))
                done_files += len(paths)
                if time.monotonic() - last >= 2.0:
                    last = time.monotonic()
                    print(f"\r  {done_files / len(files):.1%} ({last - t0:.0f}s)", end="", file=sys.stderr, flush=True)
        if last > t0:
            print(file=sys.stderr)
    os.replace(tmp_psv, args.output)
    if tmp_js:
        os.replace(tmp_js, args.kifu_out)

    total_games = sum(status.values()) - status.get("no_position", 0)
    log.info("対局 %s 局を読み、%s 局 %s 局面を書きました → %s", f"{total_games:,}", f"{n_games:,}", f"{n_pos:,}", args.output)
    for k, v in status.items():
        if k not in ("ok", "no_position"):
            log.info("  書かなかった: %s %s 局", STATUS_NAMES.get(k, k), f"{v:,}")
    if status.get("no_position"):
        log.info("  (書いた対局のうち %s 局は、条件に合う局面がありませんでした)", f"{status['no_position']:,}")
    if n_games:
        log.info("  勝敗: 先手勝ち %s / 後手勝ち %s / 引き分け %s", f"{results['black']:,}", f"{results['white']:,}",
                 f"{results['draw']:,}")
    if n_conflict[0]:
        log.warning("  結果の行 (まで…) と終局の指し手 (投了・詰みなど) の勝敗が食い違った対局が %s 局ありました "
                    "(終局の指し手の方を使いました)", f"{n_conflict[0]:,}")
    if reasons:
        log.info("  終局理由: %s", ", ".join(f"{k} {v:,}" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])))
    for e in examples:
        log.info("  読めなかった例: %s", e)
    if args.score == "zero" and n_pos:
        log.warning("評価値はすべて 0 です。学習に使う前に psv_rescore.py %s --output <出力> --engine ... --depth 8 "
                    "--no-dedup --keep-result で探索し直してください (--keep-result で対局の勝敗を残します)", args.output)
    if args.score == "comment" and agree[1]:
        rate = agree[0] / agree[1]
        log.info("コメントの評価値の符号と勝敗の向きの一致: %.1f%% (%s 局面)", 100 * rate, f"{agree[1]:,}")
        if rate < 0.45:
            log.warning("一致が 50%% を下回っています。評価値の向きが逆かもしれません (--comment-view を %s にしてみてください)",
                        "black" if args.comment_view == "mover" else "mover")
        elif rate < 0.55:
            log.warning("一致がほぼ 50%% です。評価値と勝敗の関係が見られません (コメントの評価値ではない数を読んでいるかもしれません)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
