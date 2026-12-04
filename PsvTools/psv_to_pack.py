#!/usr/bin/env python3
"""yo_selfplay_psv.py が書いた (シャッフルしていない) PSV から、対局単位の棋譜 .pack を作る。

.pack は BulletOu の progress-train (進行度の分類器 progress.bin の学習) の --teacher に使う。
進行度の教師は「その局面が対局の何割目か」なので、対局の区切りが要る。PSV は局面単位なので、
シャッフルする前の、対局の順に並んだ PSV (teacher.psv や psv_drop_maxmoves の出力) を使う。
棋譜の JSONL (--kifu-out) は要らない (PSV に局面・指し手・評価値・勝敗がすべて入っている)。

対局の区切り
    psv_check.py と同じく、gamePly が前の局面以下になった所を新しい対局の始まりとする。

1 局ごとに調べること (どれかに当てはまる対局は書かない)
    - gamePly が 1 ずつ増えていない (局面が抜けている)
    - 指し手が 0 (resign / win / 時間切れの局面) が最後以外にある
    - 勝敗 (手番側から見た game_result) が局の途中で変わる
    - 玉の升が壊れている
    - (--no-check を付けなければ) 指し手が合法手でない / 指した後の局面が次の局面と違う (cshogi で調べる)
    最後の局面の指し手が 0 (resign / win / 時間切れ) なら、その局面は .pack に入れない
    (.pack の局面は「指し手を指した局面」だけ)。

.pack の形式は yo_selfplay_psv.py の「.pack」の節を参照 (BulletOu の shogipack.rs が読む形式)。
eval には PSV の score をそのまま入れる。終局理由 (reason) は PSV からはわからないので 0 にする。
開始局面は平手でも HuffmanCodedPos で書く (本家の BulletOu の start_flag 1 (平手) は角と飛車が入れ替わっているため。
BulletOu パッチでは直してあるが、どちらの BulletOu でも正しく読めるように HCP で書く)。

例 (最大手数の対局を除いた PSV から作る。進行度の学習では、終局していない対局は入れない方がよい):
    psv_to_pack.py teacher_nomax.psv -o teacher_nomax.pack
    psv_to_pack.py a.psv b.psv -o games.pack --jobs 8

必要なもの: Python 3.15 (3.10 以降なら動く), numpy, cshogi (AVX2 のない CPU では cshogi パッチ版)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("psv_to_pack")

PSV_DTYPE = np.dtype([("psfen", "u1", 32), ("score", "<i2"), ("move", "<u2"), ("ply", "<u2"),
                      ("result", "i1"), ("pad", "u1")])
assert PSV_DTYPE.itemsize == 40

PROBLEMS = {
    "ply": "gamePly が 1 ずつ増えていない (局面が抜けている)",
    "move0": "指し手が 0 の局面が最後以外にある",
    "result": "勝敗の向きが局の途中で変わる",
    "king": "玉の升が壊れている",
    "illegal": "合法手でない指し手がある",
    "chain": "指した後の局面が次の局面と違う",
    "empty": "指し手のある局面がない",
}


def game_starts(ply: np.ndarray) -> np.ndarray:
    """対局の始まりの添字 (先頭の 0 を含む)。gamePly が前の局面以下になった所で区切る。"""
    if len(ply) == 0:
        return np.zeros(0, dtype=np.int64)
    p = ply.astype(np.int64)
    return np.concatenate(([0], np.flatnonzero(p[1:] <= p[:-1]) + 1))


def yo_to_cshogi_moves(m: np.ndarray) -> np.ndarray:
    """やねうら王の Move16 の配列を cshogi の move16 にする (yo_selfplay_psv.move16_to_cshogi と同じ)。"""
    m = m.astype(np.int64)
    to = m & 0x7F
    frm = (m >> 7) & 0x7F
    drop = (m & 0x4000) != 0
    normal = to | (frm << 7) | np.where((m & 0x8000) != 0, 0x4000, 0)
    return np.where(drop, to | ((80 + frm) << 7), normal).astype("<u2")


def convert_range(path: str, start: int, stop: int, check: bool) -> tuple[bytes, dict]:
    """PSV の [start, stop) (対局の始まりで区切った範囲) を .pack のバイト列にする (並列に呼ばれる)。"""
    import cshogi

    mm = np.memmap(path, dtype=PSV_DTYPE, mode="r")
    rec = np.array(mm[start:stop])
    del mm
    psf = rec["psfen"]
    moves = rec["move"]
    ply = rec["ply"].astype(np.int64)
    score = rec["score"]
    result = rec["result"].astype(np.int64)
    stm = (psf[:, 0] & 1).astype(np.int64)  # PackedSfen の先頭 bit が手番 (0 = 先手)
    bk = (psf[:, 0] >> 1) & 0x7F
    wk = psf[:, 1] & 0x7F
    result_black = np.where(stm == 0, result, -result)  # 先手から見た勝敗
    cmove = yo_to_cshogi_moves(moves)

    stats = {"games": 0, "written": 0, "positions": 0, "tail_dropped": 0, "hirate": 0, "hcp": 0,
             "draws": 0, "problems": {k: 0 for k in PROBLEMS}, "examples": {}}
    board = cshogi.Board()
    buf = np.zeros(32, dtype=np.uint8)
    hcp = np.zeros(1, dtype=cshogi.HuffmanCodedPos)
    board.to_psfen(buf)
    hirate = buf.tobytes()
    out = bytearray()

    starts = game_starts(ply)
    ends = np.append(starts[1:], len(rec))

    def bad(kind: str, a: int) -> None:
        stats["problems"][kind] += 1
        stats["examples"].setdefault(kind, start + a)

    for a, b in zip(starts.tolist(), ends.tolist()):
        stats["games"] += 1
        if moves[b - 1] == 0:  # resign / win / 時間切れ の局面 (指し手がない)
            b -= 1
            stats["tail_dropped"] += 1
        if b <= a:
            bad("empty", a)
            continue
        if np.any(moves[a:b] == 0):
            bad("move0", a)
            continue
        if b - a > 1 and np.any(np.diff(ply[a:b]) != 1):
            bad("ply", a)
            continue
        rb = result_black[a:b]
        if np.any(rb != rb[0]):
            bad("result", a)
            continue
        if bk[a] >= 81 or wk[a] >= 81:
            bad("king", a)
            continue
        board.set_psfen(psf[a])
        if check:
            ok = True
            for i in range(a, b):
                m = board.move_from_psv(int(moves[i]))
                if not board.is_legal(m):
                    bad("illegal", i)
                    ok = False
                    break
                if i + 1 < b:
                    if bk[i + 1] >= 81 or wk[i + 1] >= 81:
                        bad("king", i + 1)
                        ok = False
                        break
                    board.push(m)
                    board.to_psfen(buf)
                    if buf.tobytes() != psf[i + 1].tobytes():
                        bad("chain", i)
                        ok = False
                        break
            if not ok:
                continue
            board.set_psfen(psf[a])
        # 平手からでも start_flag 1 は使わない (モジュールの説明を参照)
        if ply[a] == 1 and psf[a].tobytes() == hirate:
            stats["hirate"] += 1
        else:
            stats["hcp"] += 1
        board.to_hcp(hcp)
        out.append(0)
        out += hcp.tobytes()
        out += int(min(ply[a], 0xFFFF)).to_bytes(2, "little")
        body = np.empty((b - a, 2), dtype="<u2")
        body[:, 0] = cmove[a:b]
        body[:, 1] = score[a:b].view("<u2")
        out += body.tobytes()
        r = 0 if rb[0] == 0 else (1 if rb[0] > 0 else 2)
        if r == 0:
            stats["draws"] += 1
        out += (r | (r << 7)).to_bytes(2, "little") + b"\x00"
        stats["written"] += 1
        stats["positions"] += b - a
    return bytes(out), stats


def plan_ranges(path: Path, target: int) -> list[tuple[int, int]]:
    """PSV を対局の始まりで区切り、だいたい target 局面ずつの範囲にする。"""
    mm = np.memmap(path, dtype=PSV_DTYPE, mode="r")
    total = len(mm)
    ranges = []
    begin = 0
    step = 16 * 1024 * 1024
    prev_ply = None
    t0 = time.monotonic()
    for s in range(0, total, step):
        e = min(total, s + step)
        ply = np.array(mm["ply"][s:e]).astype(np.int64)
        st = game_starts(ply) + s
        if s > 0 and prev_ply is not None and ply[0] > prev_ply:
            st = st[1:]  # 前の範囲から続いている対局
        prev_ply = int(ply[-1])
        for g in st.tolist():
            if g - begin >= target:
                ranges.append((begin, g))
                begin = g
        print(f"\r  対局の切れ目を探しています {100 * e / total:.1f}% ({time.monotonic() - t0:.0f}s)",
              end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    if begin < total:
        ranges.append((begin, total))
    return ranges


def merge(total: dict, s: dict) -> None:
    for k, v in s.items():
        if k == "problems":
            for kk, vv in v.items():
                total[k][kk] += vv
        elif k == "examples":
            for kk, vv in v.items():
                total[k].setdefault(kk, vv)
        else:
            total[k] += v


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", type=Path, nargs="+", help="シャッフルしていない PSV (対局の順に並んだもの)")
    p.add_argument("-o", "--output", type=Path, required=True, help="出力する .pack")
    p.add_argument("--force", action="store_true", help="出力ファイルがあれば上書きする")
    p.add_argument("--no-check", action="store_true",
                   help="指し手の合法性と局面のつながりを cshogi で調べない (速いが、壊れた対局を見落とす)")
    p.add_argument("--jobs", type=int, default=0, help="並列に処理するプロセスの数 (0 = CPU の数)")
    p.add_argument("--chunk", type=int, default=2_000_000, help="1 回にまとめて処理するおよその局面数")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    try:
        import cshogi  # noqa: F401
    except ImportError:
        log.error("cshogi がありません (pip install cshogi。AVX2 のない CPU では cshogi パッチ版をビルドしてください)")
        return 2
    if args.output.exists() and not args.force:
        log.error("%s があります。上書きするときは --force を付けてください", args.output)
        return 2
    for path in args.inputs:
        if path.stat().st_size % PSV_DTYPE.itemsize:
            log.error("%s の大きさが 40 bytes の倍数ではありません (PSV ではないか、途中で切れています)", path)
            return 2
    jobs = args.jobs or os.cpu_count() or 1
    tmp = args.output.with_name(args.output.name + ".tmp")
    total = {"games": 0, "written": 0, "positions": 0, "tail_dropped": 0, "hirate": 0, "hcp": 0, "draws": 0,
             "problems": {k: 0 for k in PROBLEMS}, "examples": {}}
    t0 = time.monotonic()
    with open(tmp, "wb") as out, concurrent.futures.ProcessPoolExecutor(max_workers=jobs) as ex:
        for path in args.inputs:
            n = path.stat().st_size // PSV_DTYPE.itemsize
            log.info("入力 %s: %s 局面", path, f"{n:,}")
            ranges = plan_ranges(path, args.chunk)
            done = 0
            # 順に書き出すので、先に終わった結果がたまりすぎないよう、投入する数を jobs の 2 倍までにする
            pending: list[tuple[int, int, concurrent.futures.Future]] = []
            todo = iter(ranges)
            while True:
                while len(pending) < 2 * jobs:
                    r = next(todo, None)
                    if r is None:
                        break
                    pending.append((r[0], r[1], ex.submit(convert_range, str(path), r[0], r[1], not args.no_check)))
                if not pending:
                    break
                a, b, fut = pending.pop(0)
                data, s = fut.result()
                out.write(data)
                merge(total, s)
                done += b - a
                print(f"\r  書き出しています {100 * done / max(1, n):.1f}% ({time.monotonic() - t0:.0f}s)",
                      end="", file=sys.stderr, flush=True)
            print(file=sys.stderr)
    tmp.replace(args.output)

    log.info("対局 %s 局のうち %s 局を書き出しました → %s (%s bytes)", f"{total['games']:,}",
             f"{total['written']:,}", args.output, f"{args.output.stat().st_size:,}")
    log.info("  局面 %s (1 局あたり %.1f)、引き分け %s 局、開始局面: 平手 %s 局 / それ以外 %s 局",
             f"{total['positions']:,}", total["positions"] / max(1, total["written"]), f"{total['draws']:,}",
             f"{total['hirate']:,}", f"{total['hcp']:,}")
    if total["tail_dropped"]:
        log.info("  最後の局面の指し手が 0 (resign / win / 時間切れ) だったので .pack に入れなかった局面 %s",
                 f"{total['tail_dropped']:,}")
    skipped = sum(total["problems"].values())
    if skipped:
        log.warning("  書かなかった対局 %s 局:", f"{skipped:,}")
        for k, v in total["problems"].items():
            if v:
                log.warning("    %s: %s 局 (例: 局面 %s)", PROBLEMS[k], f"{v:,}", f"{total['examples'][k]:,}")
    if total["written"] and total["positions"] / total["written"] < 10:
        log.warning("1 局あたりの局面数がとても少ないです。シャッフルした PSV を指定していませんか")
    log.info("完了 (%.0f 秒)", time.monotonic() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
