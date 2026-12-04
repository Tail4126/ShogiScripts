#!/usr/bin/env python3
"""yo_selfplay_psv.py の --kifu-out (JSONL) を ShogiGUI 形式の KIF ファイルに変換する。

1 局 = JSONL の 1 行 = KIF ファイル 1 本。出力先ディレクトリに game000012.kif のように書き出す。
同じ局番号の棋譜が 2 局以上ある (古い版の yo_selfplay_psv.py で生成を再開すると局番号が 0 から振り直された)
ときは、2 局目以降を game000012_2.kif, game000012_3.kif のように JSONL の順に別名で書き出す。

コメントの置き方 (ShogiGUI の KIF に合わせる)
  **対局 ...  指し手の直後。その手を指したときの対局時の評価値。読み筋は指した手だけ
  **解析 k .. 局面の解析値。ShogiGUI と同じく「その手を指した後の局面」の解析として
              1 手前の指し手の直後 (開始局面なら指し手より前) に置く。k = 解析回数 - 1
  *採用 ...   その局面で PSV に書いた評価値と、どれを採用したか
評価値はすべて先手視点に直す。kifu-out には思考時間・深さ・ノード数・解析の読み筋が
記録されていないので、時間/深さ/ノード数は 0、解析の読み筋は空にする。

必要なもの: Python 3.15 (3.10 以降なら動く。標準ライブラリのみ)
"""

from __future__ import annotations

import argparse
import collections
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


def game_to_kif(g: dict, engine_name: str, black: str, white: str) -> list[str]:
    sfen, moves = parse_position(g["position"])
    board = Board(sfen)
    plies: dict[int, dict] = {}
    for d in g["plies"]:
        if "analyses" not in d:  # 解析回数の指定を入れる前の kifu-out ("analysis" が 1 つ)
            d["analyses"] = [d.get("analysis")]
        plies[d["ply"]] = d
    n_passes = max((len(d["analyses"]) for d in plies.values()), default=0)

    hirate = board.is_hirate()
    out = ["手合割：平手"] if hirate else board.bod()
    if g.get("time_control"):
        out.append(f"持ち時間：{g['time_control']}")
    out += [f"先手：{black}", f"後手：{white}", "手数----指手---------消費時間--"]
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
                                                                   f"{MARK[turn]}{text} ")):
            out.append(line)
        if (d := plies.get(board.ply)) is not None:
            out += position_comments(d, board.turn)

    # 終局
    n = board.ply - offset  # 終局の行の手数
    last = n - 1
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
    # 投了・入玉宣言・時間切れは、その局面で思考した時間を終局の行に書く
    end_time = time_of(board.ply, board.turn) if reason in ("resign", "declaration", "time_loss") else TIME
    out.append(f"{n:4d} {term.ljust(15)}{end_time}")
    if reason in ("resign", "declaration", "time_loss") and (d := plies.get(board.ply)) is not None:
        if (line := info_line("**対局", d["play"], board.turn, f"{MARK[board.turn]}{term} ")) is not None:
            out.append(line)
    out.append(summary)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="yo_selfplay_psv.py の --kifu-out (JSONL) を KIF ファイル (1 局 1 ファイル) に変換する",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("input", type=Path, help="--kifu-out で出力した JSONL ファイル")
    p.add_argument("-o", "--out-dir", type=Path, required=True, help="KIF の出力先ディレクトリ")
    p.add_argument("--game", type=int, action="append", default=None, metavar="N",
                   help="変換する局番号 (複数指定可。省略時は全局)")
    p.add_argument("--engine-name", default="YaneuraOu", help="対局者名・解析エンジン名に使う名前")
    p.add_argument("--black-name", default=None,
                   help="先手の名前 (省略時は kifu-out に記録された先手用エンジン名、なければ --engine-name)")
    p.add_argument("--white-name", default=None,
                   help="後手の名前 (省略時は kifu-out に記録された後手用エンジン名、なければ --engine-name)")
    p.add_argument("--encoding", choices=["utf-8", "cp932"], default="utf-8",
                   help="KIF の文字コード (参考の KIF は utf-8。古いソフト向けなら cp932)")
    p.add_argument("--force", action="store_true", help="同名の KIF があっても上書きする")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")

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
            path = args.out_dir / (f"game{g['game']:06d}.kif" if k == 1 else f"game{g['game']:06d}_{k}.kif")
            if path.exists() and not args.force:
                skipped += 1
                continue
            try:
                black = args.black_name or g.get("black_engine") or args.engine_name
                white = args.white_name or g.get("white_engine") or args.engine_name
                lines = game_to_kif(g, args.engine_name, black, white)
            except (KeyError, ValueError, IndexError) as e:
                log.warning("game %s を変換できないので飛ばします: %s", g.get("game"), e)
                continue
            with open(path, "w", encoding=args.encoding, errors="replace", newline="\r\n") as w:
                w.write("\n".join(lines) + "\n\n")  # ShogiGUI と同じく最後に空行を入れる
            written += 1
    msg = f"完了: {written} 局を {args.out_dir} に書き出しました"
    if skipped:
        msg += f" (既にあるため飛ばした {skipped} 局。上書きするなら --force)"
    log.info(msg)
    if (n_dup := sum(c - 1 for c in seen.values() if c > 1)):
        log.info("同じ局番号の棋譜が %d 局あったので、2 局目以降は game000012_2.kif のような名前にしました", n_dup)
    return 0


if __name__ == "__main__":
    sys.exit(main())
