#!/usr/bin/env python3
"""テスト用の PSV から、学習用の PSV に出てくる局面 (PackedSfen が一致する局面) を取り除く。

学習データと同じ局面がテストに入っていると、テストの損失が「覚えた局面をどれだけ当てられるか」も含んでしまう。
学習に使う PSV (--exclude) に 1 回でも出てくる局面を、テストの PSV から (何回出ていても) 全部取り除き、
学習で見たことのない局面だけのテストにする。

  python psv_exclude.py test_nomax.psv --exclude teacher_nomax.psv branch.psv tree_rescored.psv -o test_excl.psv

- 局面の一致は PackedSfen (盤面・持ち駒・手番の 32 バイト) で見る。手数 (gamePly)・評価値・指し手・勝敗は見ない。
  違う手順で同じ局面になったもの (手順前後) も同じ局面として取り除く。
- テストの PSV をメモリに読み、学習用の PSV は順に読むだけなので、学習用が何 GB あってもメモリはテストの大きさ程度で済む
  (テスト 125 万局面なら 200MB ほど)。テストが --memory-mib (既定 4096) に収まらないほど大きいときは、
  局面のハッシュでテストをいくつかの組に分けて、組ごとに学習用の PSV を読み直して比べる (結果は同じ)。
- 出力の局面の並びは入力のまま (取り除いた局面を詰めるだけ)。シャッフル (psv_shuffle.py) の前にかける。
  局の途中の局面が抜けるので、出力を psv_check.py・psv_drop_maxmoves.py に通すと局の区切りがずれる。それらは先にかける。
- qsearch_psv をかけた PSV どうしで比べるときは、qsearch 後のファイルどうしで比べる (qsearch で局面が変わるため)。
- 取り除いた局面の数を、学習用のファイルごとと手数の帯ごとに表示する。--dry-run なら数えるだけで書き出さない。

必要なもの: Python 3.15 (3.10 以降なら動く), ``pip install numpy``、同じフォルダの psvlib
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from pathlib import Path
from typing import IO

import numpy as np

from psvlib.psv_common import (RECORD, SFEN_BYTES, Progress, check_memory_mib, check_outputs, collect_inputs, plies_of,
                               read_blocks, read_into, record_count, record_words, replacing, sfen_hash)

log = logging.getLogger("psv_exclude")

CHUNK = 1 << 22      # PSV を一度に読む局面数 (4M 局面 = 160MB)
PLY_BANDS = (1, 17, 41, 81, 161)  # 手数の帯の区切り (表示用)
TEST_BYTES_PER_RECORD = 200  # テストの局面 1 つを調べるのに使うメモリの見積もり (np.unique などの作業用を含む)


class TestKeys:
    """テストの局面 (重複をまとめたもの) を、ハッシュの順に並べて持つ。"""

    def __init__(self, test: np.ndarray) -> None:
        """test は (n, 40) のレコード。inverse[i] は、i 番目のレコードの局面の番号。"""
        keys = np.ascontiguousarray(test[:, :SFEN_BYTES]).view(f"V{SFEN_BYTES}").ravel()
        uniq, self.inverse = np.unique(keys, return_inverse=True)
        self.inverse = self.inverse.ravel()
        uw = np.ascontiguousarray(uniq).view("<u8").reshape(-1, 4)
        h = sfen_hash(uw)
        order = np.argsort(h, kind="stable")
        self.hash = h[order]
        self.words = uw[order]
        # 並べ替えたあとの番号 → np.unique の番号に戻すため、inverse も並べ替えた順に付け替える
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        self.inverse = rank[self.inverse]
        self.n = len(self.hash)
        # 違う局面どうしのハッシュの衝突 (64 bit なのでまず起きない)。起きたときは該当分だけ 1 つずつ比べる
        dup = np.nonzero(self.hash[1:] == self.hash[:-1])[0]
        self.collided = set(self.hash[dup].tolist())
        if self.collided:
            log.info("テストの局面にハッシュの衝突が %d 組あったので、その分は 32 バイトを 1 つずつ比べます",
                     len(self.collided))

    def match(self, words: np.ndarray) -> np.ndarray:
        """words (学習用の局面。record_words) のうち、テストにある局面の番号 (並べ替えた順) を返す (重複あり)。"""
        h = sfen_hash(words)
        idx = np.searchsorted(self.hash, h)
        idx[idx == self.n] = 0
        cand = np.nonzero(self.hash[idx] == h)[0]
        if not len(cand):
            return np.empty(0, dtype=np.int64)
        ti = idx[cand]
        ok = np.all(self.words[ti] == np.take(words, cand, axis=0)[:, :4], axis=1)
        found = ti[ok]
        if self.collided:
            extra = []
            for c in cand[~ok]:
                hv = int(h[c])
                if hv not in self.collided:
                    continue
                lo = int(np.searchsorted(self.hash, np.uint64(hv), side="left"))
                hi = int(np.searchsorted(self.hash, np.uint64(hv), side="right"))
                for j in range(lo, hi):
                    if np.array_equal(self.words[j], words[c, :4]):
                        extra.append(j)
                        break
            if extra:
                found = np.concatenate([found, np.array(extra, dtype=found.dtype)])
        return found


def in_group(words: np.ndarray, k: int, n_groups: int) -> np.ndarray:
    """局面が、ハッシュで n_groups 個に分けたうちの k 番目の組に入るレコードの番号。"""
    return np.flatnonzero((sfen_hash(words) % np.uint64(n_groups)) == k)


def load_group(path: Path, n_test: int, k: int, n_groups: int, buf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """テストのうち k 番目の組のレコードと、そのファイルの中の番号 (昇順)。"""
    if n_groups == 1:
        arr = np.empty((n_test, RECORD), dtype=np.uint8)
        for _ in read_into([path], [n_test], arr):
            pass
        return arr, np.arange(n_test, dtype=np.int64)
    parts, idxs = [], []
    lo = 0
    for block in read_blocks(path, n_test, buf):
        sel = in_group(record_words(block), k, n_groups)
        parts.append(np.take(block, sel, axis=0))
        idxs.append(sel + lo)
        lo += len(block)
    return np.concatenate(parts), np.concatenate(idxs)


def find_known(test_path: Path, n_test: int, excludes: list[Path], counts: list[int], n_groups: int,
               ) -> tuple[np.ndarray, int, int, list[int]]:
    """テストの局面のうち、学習用に出てくるものを探す。

    テストを局面のハッシュで n_groups 個に分け、1 つずつメモリに読んで学習用の PSV と比べる。同じ局面は必ず同じ組に
    入るので、結果は組の数によらない。学習用の PSV は組の数だけ読み直す。
    戻り値: (取り除く局面が 1 の bit 列 (1 局面 1 bit), 異なる局面の数, そのうち学習用にある数, 学習用のファイルごとの数)
    """
    drop_bits = np.zeros((n_test + 7) // 8, dtype=np.uint8)
    per_file = [0] * len(excludes)
    n_unique = n_found = done = 0
    todo = max(1, sum(counts) * n_groups)
    prog = Progress("学習用の PSV と比べています")
    t0 = time.monotonic()
    buf = np.empty((min(CHUNK, max(n_test, *counts)), RECORD), dtype=np.uint8)
    for k in range(n_groups):
        test, test_idx = load_group(test_path, n_test, k, n_groups, buf)
        if len(test) == 0:
            done += sum(counts)
            continue
        keys = TestKeys(test)
        del test
        found_any = np.zeros(keys.n, dtype=bool)
        for i, (path, n) in enumerate(zip(excludes, counts)):
            found_here = np.zeros(keys.n, dtype=bool)
            for block in read_blocks(path, n, buf):
                words = record_words(block)
                if n_groups > 1:
                    words = np.take(words, in_group(words, k, n_groups), axis=0)
                found_here[keys.match(words)] = True
                done += len(block)
                prog.update(done / todo)
            per_file[i] += int(np.count_nonzero(found_here))
            found_any |= found_here
        n_unique += keys.n
        n_found += int(np.count_nonzero(found_any))
        drop_idx = test_idx[found_any[keys.inverse]]
        np.bitwise_or.at(drop_bits, drop_idx >> 3, np.left_shift(np.uint8(1), (drop_idx & 7).astype(np.uint8)))
        del keys, found_any, found_here, test_idx, drop_idx
        if n_groups > 1:
            prog.close()
            log.info("  %d/%d 組目まで比べました (%.0fs)", k + 1, n_groups, time.monotonic() - t0)
    prog.close()
    return drop_bits, n_unique, n_found, per_file


class BandCount:
    """手数の帯ごとの、テストの局面の数と取り除く数。"""

    def __init__(self) -> None:
        self.total = np.zeros(len(PLY_BANDS), dtype=np.int64)
        self.dropped = np.zeros(len(PLY_BANDS), dtype=np.int64)

    def add(self, ply: np.ndarray, drop: np.ndarray) -> None:
        band = np.searchsorted(np.array(PLY_BANDS), ply, side="right") - 1  # 1 手未満は -1 (どの帯にも入れない)
        ok = band >= 0
        self.total += np.bincount(band[ok], minlength=len(PLY_BANDS))
        self.dropped += np.bincount(band[ok & drop], minlength=len(PLY_BANDS))

    def report(self) -> None:
        for lo, hi, n, d in zip(PLY_BANDS, [*PLY_BANDS[1:], None], self.total.tolist(), self.dropped.tolist()):
            if n:
                log.info("  %-10s テスト %10s 局面のうち %10s を取り除く (%5.1f%%)",
                         band_label(lo, hi), f"{n:,}", f"{d:,}", 100 * d / n)


def split_test(path: Path, n_test: int, drop_bits: np.ndarray, out: IO[bytes] | None) -> tuple[int, BandCount]:
    """テストを先頭から読み、取り除かない局面を out に書く (None なら数えるだけ)。取り除く数と帯ごとの数を返す。"""
    buf = np.empty((min(CHUNK, n_test), RECORD), dtype=np.uint8)
    bands = BandCount()
    n_drop = lo = 0
    for block in read_blocks(path, n_test, buf):  # CHUNK は 8 の倍数なので、lo はいつも byte の切れ目
        bits = drop_bits[lo >> 3:(lo + len(block) + 7) >> 3]
        drop = np.unpackbits(bits, count=len(block), bitorder="little").astype(bool)
        n_drop += int(np.count_nonzero(drop))
        bands.add(plies_of(block), drop)
        if out is not None:
            out.write(block[~drop])
        lo += len(block)
    return n_drop, bands


def band_label(lo: int, hi: int | None) -> str:
    return f"{lo}〜{hi - 1} 手" if hi is not None else f"{lo} 手〜"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="テスト用の PSV から、学習用の PSV に出てくる局面を取り除く",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("test", type=Path, help="テスト用の PSV (例: test_nomax.psv)")
    p.add_argument("--exclude", type=Path, nargs="+", default=[], metavar="PSV",
                   help="学習用の PSV (複数可、*.psv のようなワイルドカードも可)。ここに出てくる局面をテストから取り除く")
    p.add_argument("--exclude-list", type=Path, action="append", metavar="TXT",
                   help="学習用の PSV のパスを 1 行に 1 つ書いたテキストファイル (psv_dup_stats.py の --input-list と同じ書き方)")
    p.add_argument("-o", "--output", type=Path, default=None, help="出力の PSV (例: test_excl.psv)")
    p.add_argument("--dry-run", action="store_true", help="数えて表示するだけで、書き出さない")
    p.add_argument("--memory-mib", type=int, default=4096,
                   help="テストの局面を調べるのに使うメモリの目安 (MiB。1 局面 200 バイトほど)。テストがこれに収まらなければ、"
                        "局面のハッシュでいくつかの組に分けて比べる (学習用の PSV を組の数だけ読み直す)")
    p.add_argument("--force", action="store_true", help="出力ファイルが既にあっても上書きする")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    if args.output is None and not args.dry_run:
        raise SystemExit("出力先を -o で指定してください (数えるだけなら --dry-run)")
    if not args.test.is_file():
        raise SystemExit(f"テストの PSV が見つかりません: {args.test}")
    mem = check_memory_mib(args.memory_mib)
    excludes = collect_inputs(args.exclude, args.exclude_list, None, "--exclude-list",
                              "取り除く局面の PSV を --exclude (または --exclude-list) で指定してください")
    if args.test.resolve() in excludes:
        raise SystemExit(f"テストの PSV が --exclude にも入っています: {args.test}")
    if not args.dry_run:
        check_outputs([args.output], [args.test, *excludes, *(args.exclude_list or [])], args.force)

    n_test = record_count(args.test)
    if n_test == 0:
        raise SystemExit(f"テストの PSV に局面がありません: {args.test}")
    n_groups = math.ceil(n_test * TEST_BYTES_PER_RECORD / mem)
    counts = [record_count(x) for x in excludes]
    total = sum(counts)
    log.info("テスト %s: %s 局面", args.test.name, f"{n_test:,}")
    log.info("学習用 %d ファイル, %s 局面 (%.2f GiB)", len(excludes), f"{total:,}", total * RECORD / 2**30)
    if n_groups > 1:
        log.info("テストが --memory-mib %d に収まらないので、局面のハッシュで %d 組に分けて比べます (学習用の PSV を %d 回読みます)",
                 args.memory_mib, n_groups, n_groups)

    drop_bits, n_unique, n_found, per_file = find_known(args.test, n_test, excludes, counts, n_groups)
    if args.dry_run:
        n_drop, bands = split_test(args.test, n_test, drop_bits, None)
    else:
        with replacing(args.output) as tmp, open(tmp, "wb") as out:
            n_drop, bands = split_test(args.test, n_test, drop_bits, out)
    n_keep = n_test - n_drop
    for path, c in zip(excludes, per_file):
        log.info("  %s に出てくるテストの局面: %s (異なる局面の %.1f%%)", path.name, f"{c:,}", 100 * c / n_unique)
    log.info("取り除く: %s 局面 (%.1f%%)、異なる局面 %s のうち %s (%.1f%%)  → 残り %s 局面", f"{n_drop:,}",
             100 * n_drop / n_test, f"{n_unique:,}", f"{n_found:,}", 100 * n_found / n_unique, f"{n_keep:,}")
    bands.report()
    if args.dry_run:
        log.info("--dry-run なので書き出しません")
        return 0
    if n_keep == 0:
        log.warning("テストの局面がすべて学習用に含まれていたので、空のファイルを書き出しました")
    log.info("完了: %s 局面 → %s (%s bytes)", f"{n_keep:,}", args.output, f"{n_keep * RECORD:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
