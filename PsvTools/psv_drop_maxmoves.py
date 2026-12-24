#!/usr/bin/env python3
"""シャッフル前の PSV から、最大手数で引き分けになった対局を取り除く。

yo_selfplay_psv.py は 1 局分の局面をまとめて書き出すので、シャッフル前のファイルでは
同じ対局の局面が連続している (gamePly が前の局面以下になった所を新しい対局の始まりとみなす)。

最大手数の引き分けの見分け方:
  - --kifu を指定したとき: 同じ生成の JSONL の終局理由 (reason が "max_moves") で決める。
    PSV と JSONL の局の並びと局ごとの局面数を (psv_check.py と同じ方法で) 位置合わせし、食い違ったら
    何も書かずに止まる (psv_check.py --kifu --fix で直してから使う)。JSONL が PSV の後ろの方だけに
    対応している (前半を --kifu-out なしで生成した) ときは、JSONL のない前半を下の PSV だけの方法で決める。
  - --kifu がないとき: PSV だけで決める。対局の全局面の勝敗が引き分け (0) で、
    最後の局面の gamePly が --max-moves - --ply-margin 以上なら最大手数の引き分けとみなす。
    千日手で 320 手近くまで続いた対局をまれに取り違えるが、量は無視できる。

次の対局が前の対局の終わりより大きい手数から始まって、gamePly だけでは 1 局に見える所も、--kifu があれば JSONL を見て分ける。

大きな入力 (数十億局面): 対局ごとの値は 1 局 40 バイトほどの配列で持つ。対局の切れ目が多すぎる
(シャッフル後のファイル) ときは止める。

千日手 (repetition) の引き分けは残す。シャッフル (psv_shuffle.py) や psv_split.py の前にかける。

例:
  python psv_drop_maxmoves.py teacher.psv -o teacher_nomax.psv --kifu teacher.jsonl --kifu-out teacher_nomax.jsonl
  python psv_drop_maxmoves.py teacher.psv -o teacher_nomax.psv             (PSV だけで判定)

必要なもの: Python 3.15 (3.10 以降なら動く), ``pip install numpy``、同じフォルダの psvlib
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

from psvlib.psv_common import (RESULT_OFS, Alignment, Progress, align_games, check_outputs, copy_games, copy_kifu,
                               is_game_start, looks_shuffled, open_records, plies_of, read_kifu, record_count,
                               replacing)

log = logging.getLogger("psv_drop_maxmoves")

CHUNK = 1 << 22      # 一度に読む局面数 (4M 局面 = 160MB)


def find_games(mm: np.memmap, total: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(各対局の始まりの局面番号に末尾 (total) を足した配列, 対局ごとに全局面が引き分けか, 対局ごとの最後の gamePly)。"""
    starts, drawn, last_ply = [], [], []
    n_games = 0
    prev = None
    carry = True  # 前の塊から続いている対局が、ここまで全局面引き分けか
    prog = Progress("対局の切れ目を探しています")
    for lo in range(0, total, CHUNK):
        block = np.asarray(mm[lo:lo + CHUNK])
        hi = lo + len(block)
        ply = plies_of(block)
        is_start = is_game_start(ply, prev)
        local = np.flatnonzero(is_start)
        # 塊の中の局に番号を付ける (0 は前の塊から続いている局、1 からはこの塊で始まった局)
        d = np.ones(len(local) + 1, dtype=bool)
        d[np.cumsum(is_start)[block[:, RESULT_OFS] != 0]] = False
        d[0] &= carry
        carry = bool(d[-1])
        ended = slice(1 if prev is None else 0, None)  # ファイルの先頭には、前から続いている局がない
        starts.append(local + lo)
        drawn.append(d[:-1][ended])
        last_ply.append(np.where(local > 0, ply[local - 1], 0 if prev is None else prev)[ended])
        prev = int(ply[-1])
        n_games += len(local)
        if looks_shuffled(n_games, hi):
            raise SystemExit(f"対局の切れ目が多すぎます ({hi:,} 局面で {n_games:,} 局)。シャッフル後のファイルではありませんか。"
                             "このスクリプトはシャッフル前の PSV (yo_selfplay_psv.py の出力) に使ってください")
        prog.update(hi / total)
    prog.close()
    return (np.concatenate([*starts, [total]]), np.concatenate([*drawn, [carry]]),
            np.concatenate([*last_ply, [prev]]))


def split_merged(mm: np.memmap, al: Alignment, drawn: np.ndarray, last_ply: np.ndarray,
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """JSONL を見て分けた対局に合わせて、find_games の結果を直す。"""
    starts = np.concatenate(([0], np.cumsum(al.lens, dtype=np.int64)))
    drawn, last_ply = np.repeat(drawn, al.parts), np.repeat(last_ply, al.parts)
    for g in np.flatnonzero(np.repeat(al.parts, al.parts) > 1).tolist():
        block = np.asarray(mm[starts[g]:starts[g + 1]])
        drawn[g] = not block[:, RESULT_OFS].any()
        last_ply[g] = plies_of(block)[-1]
    return starts, drawn, last_ply


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="シャッフル前の PSV から最大手数で引き分けになった対局を取り除く (千日手の引き分けは残す)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("input", type=Path, help="シャッフル前の PSV (yo_selfplay_psv.py の出力)")
    p.add_argument("-o", "--output", type=Path, required=True, help="取り除いた後の PSV")
    p.add_argument("--kifu", type=Path, default=None,
                   help="同じ生成の --kifu-out の JSONL。指定すると終局理由で正確に判定する")
    p.add_argument("--kifu-out", type=Path, default=None,
                   help="取り除いた対局を除いた JSONL を書く (--kifu が必要。psv_check.py --kifu で突き合わせるとき用)")
    p.add_argument("--max-moves", type=int, default=320, help="生成のときの --max-moves (--kifu がないときの判定用)")
    p.add_argument("--ply-margin", type=int, default=2,
                   help="--kifu がないとき、最後の gamePly が max-moves - この値 以上の引き分けを最大手数とみなす")
    p.add_argument("--force", action="store_true", help="出力ファイルが既にあっても上書きする")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    src = args.input
    if not src.is_file():
        raise SystemExit(f"入力が見つかりません: {src}")
    if args.kifu_out is not None and args.kifu is None:
        raise SystemExit("--kifu-out には --kifu が必要です")
    if args.kifu is not None and not args.kifu.is_file():
        raise SystemExit(f"見つかりません: {args.kifu}")
    check_outputs([args.output, args.kifu_out], [src, args.kifu], args.force)

    total = record_count(src)
    if total == 0:
        raise SystemExit("局面が 1 つもありません")
    mm = open_records(src, total)
    log.info("入力 %s: %s 局面", src, f"{total:,}")
    starts, all_draw, last_ply = find_games(mm, total)

    k = al = None
    if args.kifu is not None:
        k = read_kifu(args.kifu, game_numbers=False)
        if len(k.bad_rows):
            raise SystemExit(f"{args.kifu} の {k.bad_lines[0]:,} 行目が読めません (読めない行は全部で {len(k.bad_rows):,} 行)。"
                             f"psv_check.py {src} --kifu {args.kifu} --fix で直したファイルを使ってください")
        if k.partial:
            log.warning("JSONL の最後の行は書きかけなので読みません")
        js = np.flatnonzero(k.written > 0).astype(np.int32)  # 1 局面も書かなかった対局は PSV に現れないので除いて突き合わせる
        al = align_games(np.diff(starts).astype(np.int32), k.written[js])
        if not len(al.psv):
            raise SystemExit(f"PSV と JSONL が対応しません (PSV {len(starts) - 1:,} 局 / JSONL {len(js):,} 局)。"
                             "ファイルの組み合わせを確認するか、--kifu を付けずに PSV だけで判定してください")
        if al.n_merged:
            log.info("続けて書かれていて gamePly だけでは 1 局に見える所が %s か所あったので、JSONL を見て分けました",
                     f"{al.n_merged:,}")
            starts, all_draw, last_ply = split_merged(mm, al, all_draw, last_ply)

    n_games = len(starts) - 1
    log.info("対局 %s 局 (うち全局面が引き分けの対局 %s 局)", f"{n_games:,}", f"{int(all_draw.sum()):,}")
    # PSV だけで決めるときの判定。--kifu のときも、JSONL のない局 (先頭の分と、書きかけで止まった最後の 1 局) に使う
    drop = all_draw & (last_ply >= args.max_moves - args.ply_margin)

    drop_rows = np.zeros(0, dtype=np.int64)
    if k is not None and al is not None:
        head = int(al.psv[0])
        extra_psv = np.ones(n_games, dtype=bool)
        extra_psv[:head] = extra_psv[al.psv] = False
        extra_psv = np.flatnonzero(extra_psv)
        n_extra_js = len(js) - len(al.js)
        tail_only = len(extra_psv) == 1 and int(extra_psv[0]) == n_games - 1 and n_extra_js == 0
        if (len(extra_psv) and not tail_only) or n_extra_js:
            raise SystemExit(f"PSV と JSONL の局の並びが合いません (JSONL にない局 {len(extra_psv):,} / PSV にない局 "
                             f"{n_extra_js:,})。psv_check.py {src} --kifu {args.kifu} --fix で直したファイルを使うか、"
                             "--kifu を付けずに PSV だけで判定してください")
        if head:
            log.info("JSONL のない PSV の先頭 %s 局は PSV だけで判定します (うち最大手数 %s 局)",
                     f"{head:,}", f"{int(drop[:head].sum()):,}")
        if tail_only:
            log.warning("PSV の最後の 1 局が JSONL にありません (書き込みの途中で止めた局)。PSV だけで判定します")
        games = js[al.js]
        max_id = k.reason_names.index("max_moves") if "max_moves" in k.reason_names else -1
        by_kifu = k.reason[games] == max_id
        if np.any(by_kifu & ~all_draw[al.psv]):
            raise SystemExit("JSONL で max_moves なのに PSV で勝敗が付いている対局があります。ファイルの組み合わせを確認してください")
        drop[al.psv] = by_kifu
        drop_rows = k.rows(games[by_kifu])
        log.info("JSONL %s 局を PSV と突き合わせました (すべて一致)", f"{len(al.js):,}")

    keep = ~drop
    n_drop, pos_drop = int(drop.sum()), int((starts[1:][drop] - starts[:-1][drop]).sum())
    with replacing(args.output) as tmp:
        with open(tmp, "wb") as out:
            written = copy_games(mm, starts, keep, out, "書き出しています")
        if args.kifu_out is not None and k is not None:
            # PSV と JSONL の片方だけが新しくならないよう、JSONL を書き終えてから PSV を置き換える
            copy_kifu(args.kifu, args.kifu_out, drop_rows, k.complete_bytes)

    log.info("取り除いた対局 %s 局 (%.2f%%)、局面 %s (%.2f%%)", f"{n_drop:,}", 100 * n_drop / n_games,
             f"{pos_drop:,}", 100 * pos_drop / total)
    log.info("残した引き分け (千日手など) %s 局", f"{int((all_draw & keep).sum()):,}")
    log.info("出力 %s: %s 局 %s 局面", args.output, f"{n_games - n_drop:,}", f"{written:,}")
    if args.kifu_out is not None:
        log.info("棋譜 %s: %s 局を除いて書き出しました", args.kifu_out, f"{len(drop_rows):,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
