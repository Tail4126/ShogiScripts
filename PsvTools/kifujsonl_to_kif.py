#!/usr/bin/env python3
"""yo_selfplay_psv.py の --kifu-out (JSONL) を棋譜ファイル (KIF / KIFU / KI2 / KI2U / CSA) に変換する。

1 局 = JSONL の 1 行 = 棋譜ファイル 1 本。出力先ディレクトリに game000012.kif のように書き出す。
同じ局番号の棋譜が 2 局以上ある (古い版の yo_selfplay_psv.py で生成を再開すると局番号が 0 から振り直された)
ときは、2 局目以降を game000012_2.kif, game000012_3.kif のように JSONL の順に別名で書き出す。

形式 (--format。いくつか並べると、それぞれの形式で書く。例: --format kif csa)
  kif   KIF (ShogiGUI 形式)。文字コードは --encoding (既定 cp932 = Shift_JIS。多くのソフトでそのまま開ける)
  kifu  KIF の UTF-8 版 (拡張子 .kifu は UTF-8 と決まっている)
  ki2   KI2 (移動元を書かず、必要なときだけ「右・左・直・上・引・寄・打」で区別する形式)。文字コードは --encoding
  ki2u  KI2 の UTF-8 版
  csa   CSA (V2.2)。対局時の評価値は floodgate と同じ「'** 評価値」(指した側から見た値) に、消費時間は T に書く。
        終局は %TORYO などと、floodgate と同じ「'summary:」行。文字コードは --encoding
  KI2 では、ほかの駒が同じ升に動けるかを調べるので cshogi が要る (KIF・CSA は標準ライブラリだけで書ける)。
  どの形式も、kifu_to_psv.py で読み直すと、指し手と勝敗が元の対局と同じになる。

コメントの置き方 (ShogiGUI の KIF に合わせる)
  **対局 ...  指し手の直後。その手を指したときの対局時の評価値。読み筋は指した手だけ
  **解析 k .. 局面の解析値。ShogiGUI と同じく「その手を指した後の局面」の解析として
              1 手前の指し手の直後 (開始局面なら指し手より前) に置く。k = 解析回数 - 1
  *採用 ...   その局面で PSV に書いた評価値と、どれを採用したか
評価値はすべて先手視点に直す。kifu-out には思考時間・深さ・ノード数・解析の読み筋が
記録されていないので、時間/深さ/ノード数は 0、解析の読み筋は空にする。

KI2 と CSA のコメント
  KI2 のコメントは KIF と同じ (「*」で始まる行を、その手のある行の後に置く)。
  CSA は「'** 433」(対局時の評価値。詰みは書かない) と、「'*解析 0 評価値 548 (先手視点)」「'*採用 ...」のような行。

必要なもの: Python 3.15 (3.10 以降なら動く。KIF / CSA は標準ライブラリのみ。KI2 は ``pip install cshogi``)
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import logging
import re
import sys
from pathlib import Path

log = logging.getLogger("kifujsonl_to_kif")

# yo_selfplay_psv.py が書く行の先頭 (json.dumps の既定の区切り)。局番号だけを速く読むのに使う
_RE_GAME = re.compile(rb'^\{"game": (-?\d+), ')

BLACK, WHITE = 0, 1
PAWN, LANCE, KNIGHT, SILVER, BISHOP, ROOK, GOLD, KING = range(1, 9)
PROMOTE = 8
SFEN_PIECE = {"P": PAWN, "L": LANCE, "N": KNIGHT, "S": SILVER, "B": BISHOP, "R": ROOK, "G": GOLD, "K": KING}
START_SFEN = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1"

ZEN = "０１２３４５６７８９"
KAN = "〇一二三四五六七八九"
# 指し手で使う駒名
MOVE_NAME = {PAWN: "歩", LANCE: "香", KNIGHT: "桂", SILVER: "銀", BISHOP: "角", ROOK: "飛", GOLD: "金",
             KING: "玉", PAWN + PROMOTE: "と", LANCE + PROMOTE: "成香", KNIGHT + PROMOTE: "成桂",
             SILVER + PROMOTE: "成銀", BISHOP + PROMOTE: "馬", ROOK + PROMOTE: "龍"}
# 局面図 (BOD) で使う 1 文字の駒名
BOD_NAME = {**MOVE_NAME, LANCE + PROMOTE: "杏", KNIGHT + PROMOTE: "圭", SILVER + PROMOTE: "全"}
HAND_ORDER = (ROOK, BISHOP, GOLD, SILVER, KNIGHT, LANCE, PAWN)
CSA_NAME = {PAWN: "FU", LANCE: "KY", KNIGHT: "KE", SILVER: "GI", BISHOP: "KA", ROOK: "HI", GOLD: "KI", KING: "OU",
            PAWN + PROMOTE: "TO", LANCE + PROMOTE: "NY", KNIGHT + PROMOTE: "NK", SILVER + PROMOTE: "NG",
            BISHOP + PROMOTE: "UM", ROOK + PROMOTE: "RY"}
# 形式 → (拡張子, 文字コード。None なら --encoding)
FORMATS = {"kif": (".kif", None), "kifu": (".kifu", "utf-8"), "ki2": (".ki2", None), "ki2u": (".ki2u", "utf-8"),
           "csa": (".csa", None)}
MARK = ("▲", "△")
SIDE = ("先手", "後手")
TIME = "( 0:00/00:00:00)"


def kif_time(ms: int | None, total_ms: int) -> str:
    """KIF の消費時間欄 "( 分:秒/時:分:秒)"。その手の時間と、その手番側の累計 (秒未満は切り捨て)。"""
    if ms is None:
        return TIME
    m, sec = divmod(ms // 1000, 60)
    h, rest = divmod(total_ms // 1000, 3600)
    return f"({m:2d}:{sec:02d}/{h:02d}:{rest // 60:02d}:{rest % 60:02d})"


def kanji_num(n: int) -> str:
    if n < 10:
        return KAN[n]
    return "十" + (KAN[n - 10] if n > 10 else "")


class Board:
    """KIF 表記に必要なだけの盤面 (合法性は確認しない)。升は (筋, 段) で 1 始まり。"""

    def __init__(self, sfen: str) -> None:
        toks = sfen.split()
        self.board: dict[tuple[int, int], tuple[int, int]] = {}  # (筋, 段) -> (手番, 駒種)
        for r, row in enumerate(toks[0].split("/"), 1):
            f = 9
            promoted = False
            for ch in row:
                if ch.isdigit():
                    f -= int(ch)
                elif ch == "+":
                    promoted = True
                else:
                    pt = SFEN_PIECE[ch.upper()] + (PROMOTE if promoted else 0)
                    self.board[(f, r)] = (BLACK if ch.isupper() else WHITE, pt)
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

    def kif_move(self, usi: str) -> str:
        """USI の指し手を KIF 表記にして盤面を進める。"""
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
            # 成らなかった手には何も付けない (「不成」は書かない)
            suffix = "成" if promote else ""
            self.board[to] = (color, pt + PROMOTE if promote else pt)
            text = f"{dest}{MOVE_NAME[pt]}{suffix}({frm[0]}{frm[1]})"
        self.last_to = to
        self.turn ^= 1
        self.ply += 1
        return text

    def csa_move(self, usi: str) -> str:
        """USI の指し手を CSA 表記 ("+7776FU" など。駒は動いた後の駒) にする (盤面は進めない)。"""
        sign = "+" if self.turn == BLACK else "-"
        to = (int(usi[2]), ord(usi[3]) - ord("a") + 1)
        if usi[1] == "*":
            return f"{sign}00{to[0]}{to[1]}{CSA_NAME[SFEN_PIECE[usi[0]]]}"
        frm = (int(usi[0]), ord(usi[1]) - ord("a") + 1)
        pt = self.board[frm][1] + (PROMOTE if usi.endswith("+") else 0)
        return f"{sign}{frm[0]}{frm[1]}{to[0]}{to[1]}{CSA_NAME[pt]}"

    def csa_position(self) -> list[str]:
        """CSA の開始局面 (平手なら PI)。"""
        if self.is_hirate():
            return ["PI", "+"]
        lines = []
        for r in range(1, 10):
            row = ""
            for f in range(9, 0, -1):
                pc = self.board.get((f, r))
                row += " * " if pc is None else ("+" if pc[0] == BLACK else "-") + CSA_NAME[pc[1]]
            lines.append(f"P{r}{row}")
        for c, sign in ((BLACK, "+"), (WHITE, "-")):
            items = "".join(f"00{CSA_NAME[pt]}" * n for pt in HAND_ORDER if (n := self.hands[c][pt]))
            if items:
                lines.append(f"P{sign}{items}")
        lines.append("+" if self.turn == BLACK else "-")
        return lines

    def is_hirate(self) -> bool:
        return self.board == Board(START_SFEN).board and self.turn == BLACK and not any(
            any(h.values()) for h in self.hands)

    def bod(self) -> list[str]:
        def hand(c: int) -> str:
            items = [BOD_NAME[pt] + (kanji_num(n) if n > 1 else "") for pt in HAND_ORDER
                     if (n := self.hands[c][pt])]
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


def kif_score(s: str, turn: int) -> str:
    """kifu-out の評価値 ("cp 12" / "mate -5 lowerbound" など、手番側視点) を先手視点の KIF 表記にする。"""
    toks = s.split()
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
        lower = (bound == "lowerbound") != flip  # 視点を反転すると下限と上限が入れ替わる
        text += "↑" if lower else "↓"
    return text


def info_line(head: str, score: str | None, turn: int, pv: str = "") -> str | None:
    if score is None:
        return None
    return f"{head} 候補1 時間 00:00.0 深さ 0 ノード数 0 評価値 {kif_score(score, turn)} 読み筋 {pv}"


def position_comments(d: dict, turn: int) -> list[str]:
    """局面 (ply = d["ply"]) の解析値と採用値のコメント行。"""
    lines = []
    for k, sc in enumerate(d["analyses"]):
        if (line := info_line(f"**解析 {k} ", sc, turn)) is not None:
            lines.append(line)
    src = d.get("from") or ""
    if d.get("score") is None:
        if src == "mate_conflict":
            lines.append("*採用 なし (詰ます詰みと詰まされる詰みが食い違ったため書き出さない)")
        else:
            lines.append("*採用 なし (評価値が取れなかった局面)")
    else:
        conflict = src.startswith("conflict:")
        src = src.removeprefix("conflict:")
        if src == "play":
            label = "対局時"
        elif src == "mean":
            label = "勝率平均"
        elif src == "mate":
            label = "詰み優先"
        else:
            label = f"解析{src.removeprefix('analysis')}回目"
        if conflict:
            label += " (詰みの食い違いで最後の詰みを採用)"
        v = d["score"] if turn == BLACK else -d["score"]
        lines.append(f"*採用 {label} PSV値 {v} (先手視点) {'書出' if d.get('written') else '書出なし'}")
    return lines


def parse_position(cmd: str) -> tuple[str, list[str]]:
    toks = cmd.split()
    if toks and toks[0] == "position":
        toks = toks[1:]
    if toks[0] == "startpos":
        sfen, rest = START_SFEN, toks[1:]
    else:
        sfen, rest = " ".join(toks[1:5]), toks[5:]
    return sfen, rest[1:] if rest and rest[0] == "moves" else []


def load_game(g: dict) -> tuple[str, list[str], dict[int, dict], int]:
    """(開始局面の SFEN, 指し手, 手数ごとの記録, 解析の回数)。"""
    sfen, moves = parse_position(g["position"])
    plies: dict[int, dict] = {}
    for d in g["plies"]:
        if "analyses" not in d:  # 解析回数の指定を入れる前の kifu-out ("analysis" が 1 つ)
            d["analyses"] = [d.get("analysis")]
        plies[d["ply"]] = d
    n_passes = max((len(d["analyses"]) for d in plies.values()), default=0)
    return sfen, moves, plies, n_passes


def kif_header(g: dict, board: Board, black: str, white: str) -> list[str]:
    """KIF / KI2 の対局の情報と開始局面 (平手なら手合割、それ以外は局面図)。"""
    out = ["手合割：平手"] if board.is_hirate() else board.bod()
    if g.get("time_control"):
        out.append(f"持ち時間：{g['time_control']}")
    return out + [f"先手：{black}", f"後手：{white}"]


def end_info(g: dict, last: int) -> tuple[str, str]:
    """終局の (KIF の終局の指し手, 「まで…」の行)。last は最後に指した手の手数。"""
    reason, winner = g["reason"], g["winner"]
    win_side = {"black": "先手", "white": "後手"}.get(winner)
    if reason == "resign":
        term, summary = "投了", f"まで{last}手で{win_side}の勝ち"
    elif reason == "declaration":
        term, summary = "入玉勝ち", f"まで{last}手で入玉宣言により{win_side}の勝ち"
    elif reason == "mate":
        term, summary = "詰み", f"まで{last}手で{win_side}の勝ち"
    elif reason == "perpetual_check":
        term, summary = "千日手", f"まで{last}手で連続王手の千日手により{win_side}の勝ち"
    elif reason == "repetition":
        term, summary = "千日手", f"まで{last}手で千日手"
    elif reason == "max_moves":
        term, summary = "持将棋", f"まで{last}手で持将棋"
    elif reason == "time_loss":
        term, summary = "切れ負け", f"まで{last}手で時間切れにより{win_side}の勝ち"
    else:
        term, summary = "中断", f"まで{last}手で中断"
    if win_side is None and "勝ち" in summary:  # 勝者が記録されていない (通常は起きない) ときは勝敗を書かない
        summary = f"まで{last}手で{term}"
    return term, summary


# 思考した時間を終局の行に書く終局 (その局面で手番側が考えてから終わったもの)
TIMED_END = ("resign", "declaration", "time_loss")


def game_to_kif(g: dict, engine_name: str, black: str, white: str) -> list[str]:
    sfen, moves, plies, n_passes = load_game(g)
    board = Board(sfen)
    hirate = board.is_hirate()
    out = kif_header(g, board, black, white) + ["手数----指手---------消費時間--"]
    out += [f"**Engines {k} {engine_name} 解析{k + 1}回目" for k in range(n_passes)]
    out.append(f"*game {g['game']}  終局理由 {g['reason']}")

    # 平手は手数 = gamePly、駒落ち・任意局面は 1 から数える
    offset = 0 if hirate else board.ply - 1

    if (d := plies.get(board.ply)) is not None:
        out += position_comments(d, board.turn)

    total = [0, 0]  # 先手・後手の消費時間の累計 (ミリ秒)

    def time_of(ply: int, turn: int) -> str:
        ms = (plies.get(ply) or {}).get("time_ms")
        if ms is None:
            return TIME
        total[turn] += ms
        return kif_time(ms, total[turn])

    for usi in moves:
        ply, turn = board.ply, board.turn
        text = board.kif_move(usi)
        out.append(f"{ply - offset:4d} {text.ljust(15)}{time_of(ply, turn)}")
        if (d := plies.get(ply)) is not None and (line := info_line("**対局", d["play"], turn,
                                                                   f"{MARK[turn]}{text} ")) is not None:
            out.append(line)
        if (d := plies.get(board.ply)) is not None:
            out += position_comments(d, board.turn)

    # 終局
    n = board.ply - offset  # 終局の行の手数
    term, summary = end_info(g, n - 1)
    reason = g["reason"]
    end_time = time_of(board.ply, board.turn) if reason in TIMED_END else TIME
    out.append(f"{n:4d} {term.ljust(15)}{end_time}")
    if reason in TIMED_END and (d := plies.get(board.ply)) is not None:
        if (line := info_line("**対局", d["play"], board.turn, f"{MARK[board.turn]}{term} ")) is not None:
            out.append(line)
    out.append(summary)
    return out


# ---------------------------------------------------------------------------
# KI2
# ---------------------------------------------------------------------------

KI2_PER_LINE = 6  # 1 行に並べる指し手の数 (コメントのある手のあとは改行する)
HAND_TYPE = (PAWN, LANCE, KNIGHT, SILVER, GOLD, BISHOP, ROOK)  # cshogi の持ち駒の番号 → 駒種
CS_TYPE = {1: PAWN, 2: LANCE, 3: KNIGHT, 4: SILVER, 5: BISHOP, 6: ROOK, 7: GOLD, 8: KING,
           9: PAWN + PROMOTE, 10: LANCE + PROMOTE, 11: KNIGHT + PROMOTE, 12: SILVER + PROMOTE,
           13: BISHOP + PROMOTE, 14: ROOK + PROMOTE}  # cshogi の駒種 → この表の駒種


def ki2_move(cs, cboard, m: int, last_to: int | None) -> str:
    """cshogi の指し手 m を KI2 の表記にする (日本将棋連盟の棋譜の表記方法に沿って区別の記号を付ける)。

    同じ升に動ける同じ駒 (成る / 成らないも同じ) がほかにもあるときだけ、次の順で区別する:
      1. 動き (上・引・寄) だけで決まれば、それを付ける
      2. 金・銀などが真っすぐ上がる手は「直」
      3. 位置 (右・左。先手は筋の小さい方が右、後手は大きい方が右)
      4. 位置 + 動き (右上・左引 など)
    駒打ちは、盤上の同じ駒がその升に動けるときだけ「打」を付ける。成れる手で成らなければ「不成」。"""
    to = cs.move_to(m)
    f, r = to // 9 + 1, to % 9 + 1
    dest = "同　" if last_to == to else ZEN[f] + KAN[r]
    mark = MARK[cboard.turn]
    legal = list(cboard.legal_moves)
    if cs.move_is_drop(m):
        pt = HAND_TYPE[cs.move_drop_hand_piece(m)]
        board_can = any(not cs.move_is_drop(x) and cs.move_to(x) == to and CS_TYPE[cboard.piece(cs.move_from(x)) & 15] == pt
                        for x in legal)
        return mark + dest + MOVE_NAME[pt] + ("打" if board_can else "")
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

        def dy(x: int) -> int:  # 正 = 前に進む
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
            raise ValueError(f"KI2 で区別できない指し手です ({cs.move_to_usi(m)})")
    return mark + dest + MOVE_NAME[pt] + mods + suffix


def game_to_ki2(g: dict, engine_name: str, black: str, white: str) -> list[str]:
    import cshogi as cs  # KI2 のときだけ使う

    sfen, moves, plies, n_passes = load_game(g)
    board = Board(sfen)
    cboard = cs.Board(sfen)
    out = kif_header(g, board, black, white)
    out += [f"**Engines {k} {engine_name} 解析{k + 1}回目" for k in range(n_passes)]
    out.append(f"*game {g['game']}  終局理由 {g['reason']}")
    if (d := plies.get(board.ply)) is not None:
        out += position_comments(d, board.turn)
    start_ply = board.ply
    row: list[str] = []
    last_to = None
    for usi in moves:
        ply, turn = board.ply, board.turn
        m = cboard.move_from_usi(usi)
        if not m or not cboard.is_legal(m):
            raise ValueError(f"非合法手です ({usi})")
        text = ki2_move(cs, cboard, m, last_to)
        cboard.push(m)
        board.kif_move(usi)  # 手数と手番を進める (Board の盤面も同じに保つ)
        last_to = cs.move_to(m)
        row.append(text)
        comments = []
        if (d := plies.get(ply)) is not None and (line := info_line("**対局", d["play"], turn, f"{text} ")) is not None:
            comments.append(line)
        if (d := plies.get(board.ply)) is not None:
            comments += position_comments(d, board.turn)
        if comments or len(row) >= KI2_PER_LINE:
            out.append("　".join(row))
            out += comments
            row = []
    if row:
        out.append("　".join(row))
    _, summary = end_info(g, board.ply - start_ply)
    out.append(summary)
    return out


# ---------------------------------------------------------------------------
# CSA
# ---------------------------------------------------------------------------

CSA_END = {"resign": ("%TORYO", "toryo"), "mate": ("%TSUMI", "tsumi"), "declaration": ("%KACHI", "kachi"),
           "time_loss": ("%TIME_UP", "time up"), "repetition": ("%SENNICHITE", "sennichite"),
           "perpetual_check": ("%SENNICHITE", "oute_sennichite"), "max_moves": ("%MAX_MOVES", "max_moves")}


def csa_score(s: str | None) -> int | None:
    """kifu-out の評価値 (手番側視点) の数値。詰みは None。"""
    if s is None:
        return None
    toks = s.split()
    return int(toks[1]) if toks[0] == "cp" else None


def game_to_csa(g: dict, engine_name: str, black: str, white: str) -> list[str]:
    sfen, moves, plies, n_passes = load_game(g)
    board = Board(sfen)
    out = ["V2.2", f"N+{black}", f"N-{white}", f"$EVENT:yo_selfplay_psv game {g['game']}"]
    if g.get("time_control"):
        out.append(f"'持ち時間 {g['time_control']}")
    out += board.csa_position()
    out.append(f"'game {g['game']} 終局理由 {g['reason']}")
    out += [f"'*Engines {k} {engine_name} 解析{k + 1}回目" for k in range(n_passes)]

    def comments(d: dict | None, turn: int) -> list[str]:
        """局面の解析値と採用値 (KIF と同じ内容。評価値は先手視点)。"""
        if d is None:
            return []
        lines = []
        for k, sc in enumerate(d["analyses"]):
            if sc is not None:
                lines.append(f"'*解析 {k} 評価値 {kif_score(sc, turn)} (先手視点)")
        return lines + ["'" + x for x in position_comments(d, turn) if x.startswith("*採用")]

    out += comments(plies.get(board.ply), board.turn)

    def t_line(ply: int) -> list[str]:
        ms = (plies.get(ply) or {}).get("time_ms")
        return [] if ms is None else [f"T{ms // 1000}"]

    for usi in moves:
        ply, turn = board.ply, board.turn
        out.append(board.csa_move(usi))
        board.kif_move(usi)
        out += t_line(ply)
        d = plies.get(ply)
        if d is not None and (v := csa_score(d.get("play"))) is not None:
            out.append(f"'** {v}")  # 指した側 (この局面の手番側) から見た値 (floodgate と同じ)
        elif d is not None and d.get("play"):
            out.append(f"'*対局 評価値 {kif_score(d['play'], turn)} (先手視点)")
        out += comments(plies.get(board.ply), board.turn)

    reason, winner = g["reason"], g["winner"]
    special, kind = CSA_END.get(reason, ("%CHUDAN", "abnormal"))
    if reason in TIMED_END and (d := plies.get(board.ply)) is not None and d.get("time_ms") is not None:
        out += [special, f"T{d['time_ms'] // 1000}"]
    else:
        out.append(special)
    if special != "%CHUDAN":
        if winner in ("black", "white"):
            res = ("win", "lose") if winner == "black" else ("lose", "win")
        else:
            res = ("draw", "draw")
        out.append(f"'summary:{kind}:{black} {res[0]}:{white} {res[1]}")
    return out


WRITERS = {"kif": game_to_kif, "kifu": game_to_kif, "ki2": game_to_ki2, "ki2u": game_to_ki2, "csa": game_to_csa}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="yo_selfplay_psv.py の --kifu-out (JSONL) を棋譜ファイル (KIF / KIFU / KI2 / KI2U / CSA。1 局 1 ファイル) に変換する",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("input", type=Path, help="--kifu-out で出力した JSONL ファイル")
    p.add_argument("-o", "--out-dir", type=Path, required=True, help="棋譜の出力先ディレクトリ")
    p.add_argument("--format", nargs="+", choices=list(FORMATS), default=["kif"],
                   help="出力の形式 (いくつか並べると、それぞれ書く)。kif / ki2 / csa の文字コードは --encoding、"
                        "kifu / ki2u は UTF-8")
    p.add_argument("--game", type=int, action="append", default=None, metavar="N",
                   help="変換する局番号 (複数指定可。省略時は全局)")
    p.add_argument("--engine-name", default="YaneuraOu", help="対局者名・解析エンジン名に使う名前")
    p.add_argument("--black-name", default=None,
                   help="先手の名前 (省略時は kifu-out に記録された先手用エンジン名、なければ --engine-name)")
    p.add_argument("--white-name", default=None,
                   help="後手の名前 (省略時は kifu-out に記録された後手用エンジン名、なければ --engine-name)")
    p.add_argument("--encoding", choices=["cp932", "utf-8"], default="cp932",
                   help="kif / ki2 / csa の文字コード (cp932 = Shift_JIS。多くのソフトでそのまま開ける)")
    p.add_argument("--force", action="store_true", help="同名の棋譜ファイルがあっても上書きする")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")

    formats = list(dict.fromkeys(args.format))  # 同じ形式を 2 回書かない
    if any(f in ("ki2", "ki2u") for f in formats):
        if importlib.util.find_spec("cshogi") is None:
            raise SystemExit("KI2 を書くには cshogi が要ります (pip install cshogi)")
    wanted = set(args.game) if args.game else None
    args.out_dir.mkdir(parents=True, exist_ok=True)
    written = skipped = 0
    seen: collections.Counter[int] = collections.Counter()  # 局番号ごとの出現回数 (重複したら別名にする)
    with open(args.input, "rb", buffering=1 << 20) as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            # --game で局を選ぶときは、局番号だけを先に読み、選ばない局は JSON として読まずに飛ばす
            # (数十 GB の棋譜から数局を取り出すのが、読み込みの速さだけで済む)
            if wanted is not None and line.rstrip(b"\r\n").endswith(b"}"):
                mg = _RE_GAME.match(line)
                if mg is not None and int(mg.group(1)) not in wanted:
                    seen[int(mg.group(1))] += 1
                    continue
            try:
                g = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                log.warning("%d 行目を読めないので飛ばします: %s", lineno, e)
                continue
            if not isinstance(g, dict) or not isinstance(g.get("game"), int):
                log.warning("%d 行目は棋譜の形式ではない (局番号がない) ので飛ばします", lineno)
                continue
            seen[g["game"]] += 1
            if wanted is not None and g["game"] not in wanted:
                continue
            k = seen[g["game"]]
            stem = f"game{g['game']:06d}" if k == 1 else f"game{g['game']:06d}_{k}"
            black = args.black_name or g.get("black_engine") or args.engine_name
            white = args.white_name or g.get("white_engine") or args.engine_name
            for fmt in formats:
                ext, enc = FORMATS[fmt]
                path = args.out_dir / (stem + ext)
                if path.exists() and not args.force:
                    skipped += 1
                    continue
                try:
                    lines = WRITERS[fmt](g, args.engine_name, black, white)
                except (KeyError, ValueError, IndexError) as e:
                    log.warning("game %s を %s に変換できないので飛ばします: %s", g.get("game"), fmt, e)
                    continue
                with open(path, "w", encoding=enc or args.encoding, errors="replace", newline="\r\n") as w:
                    # KIF / KI2 は ShogiGUI と同じく最後に空行を入れる
                    w.write("\n".join(lines) + ("\n" if fmt == "csa" else "\n\n"))
                written += 1
    msg = f"完了: {written} ファイル ({', '.join(formats)}) を {args.out_dir} に書き出しました"
    if skipped:
        msg += f" (既にあるため飛ばした {skipped} 局。上書きするなら --force)"
    log.info(msg)
    if (n_dup := sum(c - 1 for c in seen.values() if c > 1)):
        log.info("同じ局番号の棋譜が %d 局あったので、2 局目以降は game000012_2%s のような名前にしました", n_dup,
                 FORMATS[formats[0]][0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
