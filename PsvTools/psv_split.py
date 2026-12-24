#!/usr/bin/env python3
"""シャッフル前の PSV を、対局の切れ目で分ける (学習用と検証用、または K 分割)。

yo_selfplay_psv.py は 1 局分の局面をまとめて書き出すので、シャッフル前のファイルでは
同じ対局の局面が連続している。gamePly が前の局面以下になった所を新しい対局の始まりとみなし、
そこで切ることで、同じ対局の局面が学習用と検証用の両方に入らないようにする。

使い方
  末尾を検証用に切り出す:  psv_split.py teacher.psv --tail 1048576 --train train_raw.psv --test test.psv
  K 個に分ける:            psv_split.py teacher.psv --parts 7 --prefix part      (part1.psv 〜 part7.psv)

--tail N は「N 局面以上」になる最初の対局の切れ目で切る (検証用は N より少し多くなる)。
--parts K は、ほぼ同じ局面数になるよう K 個に分ける (切れ目の位置は対局の切れ目に合わせる)。
生成中のファイルで末尾のレコードが書きかけ (サイズが 40 の倍数でない) のときは、その書きかけ分を無視する。

必要なもの: Python 3.15 (3.10 以降なら動く), ``pip install numpy``、同じフォルダの psvlib
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

from psvlib.psv_common import COPY_CHUNK, check_outputs, is_game_start, open_records, plies_of, record_count, replacing

log = logging.getLogger("psv_split")

WINDOW = 65536  # 切れ目を探すときに 1 回に読む局面数 (見つからなければさらに先まで読む)


def game_starts(mm: np.memmap, lo: int, hi: int) -> np.ndarray:
    """局面 lo〜hi - 1 (lo >= 1) のうち、新しい対局の始まりの局面番号 (昇順)。"""
    ply = plies_of(mm[lo - 1:hi])
    return np.flatnonzero(is_game_start(ply[1:], int(ply[0]))) + lo


def game_start_at_or_before(mm: np.memmap, idx: int) -> int:
    """局面 idx (ファイルの中) 以前で、いちばん近い対局の始まりの局面番号を返す (ファイルの先頭 0 も対局の始まり)。

    切れ目を見落としても安全側にずれるだけで、同じ対局が 2 つに分かれることはない (is_game_start を参照)。
    """
    hi = idx + 1
    while hi > 1:
        lo = max(1, hi - WINDOW)
        starts = game_starts(mm, lo, hi)
        if len(starts):
            return int(starts[-1])
        hi = lo
    return 0


def game_start_at_or_after(mm: np.memmap, idx: int, total: int) -> int:
    """局面 idx 以降で、いちばん近い対局の始まりの局面番号を返す (なければ total = ファイルの末尾)。"""
    lo = max(idx, 1)
    while lo < total:
        hi = min(total, lo + WINDOW)
        starts = game_starts(mm, lo, hi)
        if len(starts):
            return int(starts[0])
        lo = hi
    return total


def copy_range(mm: np.memmap, dst: Path, start: int, end: int) -> None:
    with replacing(dst) as tmp, open(tmp, "wb") as out:
        for lo in range(start, end, COPY_CHUNK):
            out.write(mm[lo:min(end, lo + COPY_CHUNK)])


def count_games(mm: np.memmap, start: int, end: int) -> int:
    """局面 start〜end - 1 の対局の数 (start は対局の始まり)。"""
    n = 1 if end > start else 0
    for lo in range(start + 1, end, COPY_CHUNK):
        n += len(game_starts(mm, lo, min(end, lo + COPY_CHUNK)))
    return n


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="シャッフル前の PSV を対局の切れ目で分ける (学習用と検証用、または K 分割)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("input", type=Path, help="シャッフル前の PSV (yo_selfplay_psv.py の出力)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--tail", type=int, metavar="N", help="末尾の N 局面以上を検証用に切り出す")
    g.add_argument("--parts", type=int, metavar="K", help="K 個に分ける")
    p.add_argument("--train", type=Path, default=None, help="--tail のときの学習用の出力")
    p.add_argument("--test", type=Path, default=None, help="--tail のときの検証用の出力")
    p.add_argument("--prefix", type=str, default="part", help="--parts のときの出力名 (PREFIX1.psv, PREFIX2.psv, ...)")
    p.add_argument("--force", action="store_true", help="出力ファイルが既にあっても上書きする")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    src = args.input
    if not src.is_file():
        raise SystemExit(f"入力が見つかりません: {src}")
    total = record_count(src)
    if total == 0:
        raise SystemExit("局面が 1 つもありません")
    mm = open_records(src, total)

    if args.tail is not None:
        if args.train is None or args.test is None:
            raise SystemExit("--tail には --train と --test の両方を指定してください")
        if not 0 < args.tail < total:
            raise SystemExit(f"--tail は 1 以上、全局面数 {total:,} 未満で指定してください")
        cut = game_start_at_or_before(mm, total - args.tail)
        if cut == 0:
            raise SystemExit(f"末尾の {args.tail:,} 局面を切り出すと、対局の切れ目の関係で学習用が空になります "
                             f"(全 {total:,} 局面)。--tail を小さくしてください")
        outs = [(args.train, 0, cut), (args.test, cut, total)]
    else:
        k = args.parts
        if not 2 <= k <= total:
            raise SystemExit(f"--parts は 2 以上、全局面数 {total:,} 以下で指定してください")
        cuts = [0]
        for i in range(1, k):
            c = game_start_at_or_after(mm, total * i // k, total)
            if c >= total:  # 最後の対局の途中に当たったときは、その対局の前で切る
                c = game_start_at_or_before(mm, total * i // k)
            cuts.append(c)
        cuts.append(total)
        cuts = sorted(set(cuts))
        if len(cuts) - 1 < k:
            log.warning("対局が少ないため %d 個にしか分けられませんでした", len(cuts) - 1)
        outs = [(Path(f"{args.prefix}{i}.psv"), a, b) for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:]), 1)]

    check_outputs([path for path, _, _ in outs], [src], args.force)
    for path, a, b in outs:
        copy_range(mm, path, a, b)
        log.info("%s: %d 局面 (局面 %d〜%d, 約 %d 局)", path, b - a, a, b - 1, count_games(mm, a, b))
    return 0


if __name__ == "__main__":
    sys.exit(main())
