#!/usr/bin/env python3
"""テスト用の偽の USI エンジン。局面だけから決まる手と評価値を、すぐに返す (強さはない)。

環境変数で、わざと異常を起こせる:
  FAKE_DELAY=秒      go のたびに待つ
  FAKE_CRASH=N       N 回目の go で異常終了する (FAKE_ONCE のファイルがなければ作ってから 1 回だけ)
  FAKE_HANG=N        N 回目の go で返事をしなくなる (同上)
  FAKE_ONCE=ファイル
  FAKE_NO_EVAL=1     isready で、評価関数を読めずに終了する
"""
import os
import sys
import time
import zlib

import cshogi
import numpy as np

OPTIONS = ("USI_Hash", "Threads", "MultiPV", "EvalDir", "FV_SCALE", "BookFile", "USI_OwnBook", "MaxMovesToDraw",
           "SearchTreeSampleFile", "SearchTreeSampleRate", "SearchTreeSampleMode", "SearchTreeSamplePerSearch",
           "SearchTreeSampleRoot", "SearchTreeSampleSeed", "SearchTreeSampleMaxStatic", "SearchTreeSampleQuiet",
           "SearchTreeSampleWeight", "SearchTreeSampleBalanceScale")


def say(*lines: str) -> None:
    print("\n".join(lines), flush=True)


def trouble(name: str, n_go: int) -> bool:
    if os.environ.get(name) != str(n_go):
        return False
    once = os.environ.get("FAKE_ONCE")
    if once:
        try:
            os.close(os.open(once, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            return False
    return True


def score(h: int, k: int) -> str:
    """順位 k の手の評価値。まれに詰み・bound 付きの詰み・優等局面の値を混ぜる。"""
    r = h % 97
    if r == 0:
        return "score mate 5"
    if r == 1:
        return "score mate -4"
    if r == 2:
        return "score mate 7 upperbound"
    if r == 3:
        return "score cp 35281"
    return f"score cp {h % 1600 - 800 - 30 * k}"


def main() -> None:
    board = cshogi.Board()
    opts: dict[str, str] = {}
    n_go = 0
    salt = 0
    for line in sys.stdin:
        toks = line.split()
        cmd = toks[0] if toks else ""
        if cmd == "usi":
            say("id name fake", *(f"option name {o} type string default" for o in OPTIONS), "usiok")
        elif cmd == "setoption":
            if toks[2] not in OPTIONS:
                say(f"No such option: {toks[2]}")
            opts[toks[2]] = " ".join(toks[4:])
            salt = zlib.crc32(opts.get("EvalDir", "").encode())
        elif cmd == "isready":
            if os.environ.get("FAKE_NO_EVAL"):
                say("info string Error! : failed to read nn.bin")
                return
            say("readyok")
        elif cmd == "position":
            board.set_position(line.strip()[len("position "):])
        elif cmd == "go":
            n_go += 1
            time.sleep(float(os.environ.get("FAKE_DELAY", "0")))
            if trouble("FAKE_CRASH", n_go):
                os._exit(3)
            if trouble("FAKE_HANG", n_go):
                time.sleep(3600)
            moves = sorted(cshogi.move_to_usi(m) for m in board.legal_moves)
            if "searchmoves" in toks:
                moves = [m for m in moves if m in toks[toks.index("searchmoves") + 1:]]
            h = zlib.crc32(f"{board.sfen()} {' '.join(toks[1:3])} {salt}".encode())
            if not moves or (board.move_number > 30 + h % 50 and "searchmoves" not in toks and opts.get("MultiPV", "1") == "1"):
                say("info depth 1 score mate -2", "bestmove resign")
                continue
            lines = [f"info depth 1 multipv {k + 1} {score(h, k)} pv {moves[(h + k) % len(moves)]}"
                     for k in range(min(int(opts.get("MultiPV", "1")), len(moves)))]
            if opts.get("SearchTreeSampleFile") and float(opts.get("SearchTreeSampleRate", "0")) > 0:
                buf = np.zeros(32, np.uint8)
                board.to_psfen(buf)
                with open(opts["SearchTreeSampleFile"], "ab") as f:
                    f.write(buf.tobytes() + (h % 500).to_bytes(2, "little") + bytes(2)
                            + board.move_number.to_bytes(2, "little") + bytes(2))
            say(*lines, f"bestmove {moves[h % len(moves)]}")
        elif cmd == "quit":
            return


if __name__ == "__main__":
    main()
