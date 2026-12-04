#!/usr/bin/env python3
"""シャッフル前の PSV を、対局の切れ目で分ける (学習用と検証用、または K 分割)。

yo_selfplay_psv.py は 1 局分の局面をまとめて書き出すので、シャッフル前のファイルでは
同じ対局の局面が連続している。gamePly が前の局面より小さくなった所を新しい対局の始まりとみなし、
そこで切ることで、同じ対局の局面が学習用と検証用の両方に入らないようにする。

使い方
  末尾を検証用に切り出す:  psv_split.py teacher.psv --tail 1048576 --train train_raw.psv --test test.psv
  K 個に分ける:            psv_split.py teacher.psv --parts 7 --prefix part      (part1.psv 〜 part7.psv)

--tail N は「N 局面以上」になる最初の対局の切れ目で切る (検証用は N より少し多くなる)。
--parts K は、ほぼ同じ局面数になるよう K 個に分ける (切れ目の位置は対局の切れ目に合わせる)。
生成中のファイルで末尾のレコードが書きかけ (サイズが 40 の倍数でない) のときは、その書きかけ分を無視する。

必要なもの: Python 3.15 (3.10 以降なら動く), ``pip install numpy``
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

log = logging.getLogger("psv_split")

RECORD = 40
PLY_OFS = 36
WINDOW = 65536  # 切れ目を探すときに 1 回に読む局面数 (見つからなければさらに先まで読む)
COPY_CHUNK = 1 << 20  # コピーするときに 1 回に読む局面数


def record_count(path: Path) -> int:
    """レコード数。末尾が書きかけ (生成中のファイルなど) なら、その分は数えない。"""
    size = path.stat().st_size
    if size % RECORD:
        log.warning("%s: 末尾の %d バイトは書きかけのレコードなので無視します (生成中のファイルなら正常です。"
                    "生成中でなければ PSV ではないか壊れている可能性があります)", path, size % RECORD)
    return size // RECORD


def game_start_at_or_before(mm: np.memmap, idx: int) -> int:
    """局面 idx 以前で、いちばん近い対局の始まりの局面番号を返す (ファイルの先頭 0 も対局の始まり)。

    対局の始まりは gamePly が前の局面より小さくなった所。対局の途中では gamePly は増える一方なので、
    ここで切れば同じ対局が 2 つに分かれることはない (逆に、切れ目を見落としても安全側にずれるだけ)。
    """
    hi = idx
    while hi > 0:
        lo = max(0, hi - WINDOW)
        ply = np.ascontiguousarray(mm[lo:hi + 1, PLY_OFS:PLY_OFS + 2]).view("<u2").ravel()
        starts = np.nonzero(ply[1:] < ply[:-1])[0] + 1 + lo  # gamePly が下がった所 = 新しい対局の先頭
        if len(starts):
            return int(starts[-1])
        hi = lo
    return 0


def game_start_at_or_after(mm: np.memmap, idx: int, total: int) -> int:
    """局面 idx 以降で、いちばん近い対局の始まりの局面番号を返す (なければ total = ファイルの末尾)。"""
    lo = max(idx, 1)
    while lo < total:
        hi = min(total, lo + WINDOW)
        ply = np.ascontiguousarray(mm[lo - 1:hi, PLY_OFS:PLY_OFS + 2]).view("<u2").ravel()
        starts = np.nonzero(ply[1:] < ply[:-1])[0] + lo
        if len(starts):
            return int(starts[0])
        lo = hi
    return total


def copy_range(src: Path, dst: Path, start: int, end: int) -> None:
    with open(src, "rb") as f, open(dst, "wb") as out:
        f.seek(start * RECORD)
        left = end - start
        while left > 0:
            n = min(COPY_CHUNK, left)
            out.write(f.read(n * RECORD))
            left -= n


def count_games(mm: np.memmap, start: int, end: int) -> int:
    n = 0
    pos = start
    while pos < end:
        hi = min(end, pos + COPY_CHUNK)
        ply = np.ascontiguousarray(mm[max(start, pos - 1):hi, PLY_OFS:PLY_OFS + 2]).view("<u2").ravel()
        n += int(np.count_nonzero(ply[1:] < ply[:-1]))
        pos = hi
    return n + (1 if end > start else 0)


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
    # 形は数えたレコード数で決める (生成中でファイルが伸びていても、書きかけの末尾を読まない)
    mm = np.memmap(src, dtype=np.uint8, mode="r", shape=(total, RECORD))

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
            raise SystemExit("--parts は 2 以上を指定してください")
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

    for path, _, _ in outs:
        if path.resolve() == src.resolve():
            raise SystemExit(f"入力と出力が同じファイルです: {path}")
        if path.exists() and not args.force:
            raise SystemExit(f"出力ファイルが既にあります (上書きするなら --force): {path}")
    for path, a, b in outs:
        copy_range(src, path, a, b)
        log.info("%s: %d 局面 (局面 %d〜%d, 約 %d 局)", path, b - a, a, b - 1, count_games(mm, a, b))
    return 0


if __name__ == "__main__":
    sys.exit(main())
