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

必要なもの: Python 3.15 (3.10 以降なら動く), ``pip install numpy``
"""

from __future__ import annotations

import argparse
import glob
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

log = logging.getLogger("psv_exclude")

RECORD = 40          # PackedSfenValue 1 件のバイト数
SFEN_BYTES = 32      # 先頭の PackedSfen のバイト数
PLY_OFS = 36         # gamePly (uint16) の位置
CHUNK = 1 << 22      # 学習用の PSV を一度に読む局面数 (4M 局面 = 160MB)
PLY_BANDS = (1, 17, 41, 81, 161)  # 手数の帯の区切り (表示用)


def record_count(path: Path) -> int:
    """レコード数。末尾が書きかけ (生成中のファイルなど) なら、その分は数えない (読むときも読まない)。"""
    size = path.stat().st_size
    if size % RECORD:
        log.warning("%s: 末尾の %d バイトは書きかけのレコードなので無視します (生成中のファイルなら正常です。"
                    "生成中でなければ PSV ではないか壊れている可能性があります)", path, size % RECORD)
    return size // RECORD


def expand_inputs(paths: list[Path]) -> list[Path]:
    """Windows のコマンドプロンプトは *.psv を展開しないので、ワイルドカードはここで展開する。"""
    out: list[Path] = []
    for p in paths:
        if not p.exists() and any(ch in str(p) for ch in "*?["):
            matched = sorted(glob.glob(str(p)))
            if not matched:
                raise SystemExit(f"一致するファイルがありません: {p}")
            out += [Path(m) for m in matched]
        else:
            out.append(p)
    return out


def read_input_list(path: Path) -> list[Path]:
    """--exclude-list のテキストファイルから PSV のパスを読む (psv_dup_stats.py の --input-list と同じ書き方)。

    1 行に 1 つ。空行と # で始まる行は飛ばし、前後の空白と "…" の引用符は取る。ワイルドカードも書ける。
    相対パスはリストファイルのあるフォルダから見た位置。文字コードは UTF-8 (BOM 付きも可)、読めなければ cp932。
    """
    if not path.is_file():
        raise SystemExit(f"--exclude-list のファイルが見つかりません: {path}")
    data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = data.decode("cp932")
        except UnicodeDecodeError:
            raise SystemExit(f"{path}: UTF-8 でも cp932 でも読めません") from None
    out: list[Path] = []
    for line in text.splitlines():
        s = line.strip().strip('"').strip()
        if not s or s.startswith("#"):
            continue
        p = Path(s)
        out.append(p if p.is_absolute() else path.parent / p)
    if not out:
        raise SystemExit(f"{path} にパスが 1 つも書かれていません")
    return out


def collect_inputs(paths: list[Path], lists: list[Path] | None, warn: Callable[[str], None]) -> list[Path]:
    """コマンドラインのパスと --exclude-list のパスをまとめる (ワイルドカードの展開、重複の除去、存在の確認)。"""
    raw = list(paths or [])
    for lst in lists or []:
        raw += read_input_list(lst)
    if not raw:
        raise SystemExit("取り除く局面の PSV を --exclude (または --exclude-list) で指定してください")
    out: list[Path] = []
    seen: set[Path] = set()
    n_dup = 0
    for p in expand_inputs(raw):
        r = p.resolve()
        if r in seen:
            n_dup += 1
            continue
        seen.add(r)
        out.append(r)
    if n_dup:
        warn(f"同じファイルが {n_dup} 回重ねて指定されていたので、1 回だけ読みます")
    missing = [p for p in out if not p.is_file()]
    if missing:
        shown = "\n  ".join(str(p) for p in missing[:10])
        more = f"\n  ほか {len(missing) - 10} 個" if len(missing) > 10 else ""
        raise SystemExit(f"入力が見つかりません ({len(missing)} 個):\n  {shown}{more}")
    return out


def read_exact(f, out: np.ndarray) -> None:
    """f (バッファなしの FileIO) から out の大きさ分をそのまま out に読み込む (余分なコピーなし)。"""
    mv = memoryview(out).cast("B")
    got = 0
    while got < len(mv):
        k = f.readinto(mv[got:])
        if not k:
            raise SystemExit(f"{f.name}: 読み込みの途中でファイルが終わりました (実行中に短くなった可能性があります)")
        got += k


def sfen_words(arr: np.ndarray) -> np.ndarray:
    """(n, 40) uint8 のレコードの PackedSfen を (n, 4) の uint64 として返す (連続ならコピーなし)。"""
    return np.ascontiguousarray(arr).view("<u8")[:, :4]


def sfen_hash(words: np.ndarray) -> np.ndarray:
    """PackedSfen の 4 語から 64bit のハッシュを作る (psv_dup_stats.py の sfen_hash と同じ値)。"""
    with np.errstate(over="ignore"):
        h = np.full(len(words), np.uint64(0x9E3779B97F4A7C15))
        t = np.empty_like(h)
        for i in range(4):
            h ^= words[:, i]
            h *= np.uint64(0xBF58476D1CE4E5B9)
            np.right_shift(h, np.uint64(31), out=t)
            h ^= t
            h *= np.uint64(0x94D049BB133111EB)
            np.right_shift(h, np.uint64(29), out=t)
            h ^= t
    return h


class TestKeys:
    """テストの局面 (重複をまとめたもの) を、ハッシュの順に並べて持つ。"""

    def __init__(self, test: np.ndarray) -> None:
        words = sfen_words(test)
        keys = np.ascontiguousarray(words).view(f"V{SFEN_BYTES}").ravel()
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
        """words (学習用の局面) のうち、テストにある局面の番号 (並べ替えた順) を返す (重複あり)。"""
        h = sfen_hash(words)
        idx = np.searchsorted(self.hash, h)
        idx[idx == self.n] = 0
        cand = np.nonzero(self.hash[idx] == h)[0]
        if not len(cand):
            return np.empty(0, dtype=np.int64)
        ti = idx[cand]
        ok = np.all(self.words[ti] == words[cand], axis=1)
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
                    if np.array_equal(self.words[j], words[c]):
                        extra.append(j)
                        break
            if extra:
                found = np.concatenate([found, np.array(extra, dtype=found.dtype)])
        return found


TEST_BYTES_PER_RECORD = 200  # テストの局面 1 つを調べるのに使うメモリの見積もり (np.unique などの作業用を含む)


def exclude_multipass(test_path: Path, n_test: int, excludes: list[Path], counts: list[int], passes: int,
                      args: argparse.Namespace) -> int:
    """テストの PSV がメモリに入らないとき: 局面のハッシュでテストを passes 個に分け、1 つずつ学習用の PSV と比べる。

    同じ局面は必ず同じ組に入るので、結果は一度に比べたときと同じ。学習用の PSV は組の数だけ読み直す。
    取り除く局面は 1 局面 1 bit の表で覚え、最後にテストを先頭から読み直して書き出す。"""
    drop_bits = np.zeros((n_test + 7) // 8, dtype=np.uint8)
    per_file = [0] * len(excludes)
    n_unique = n_found = 0
    t0 = time.monotonic()
    buf = np.empty((CHUNK, RECORD), dtype=np.uint8)
    for k in range(passes):
        # この組に入るテストの局面を集める
        parts, idxs = [], []
        with open(test_path, "rb", buffering=0) as f:
            for lo in range(0, n_test, CHUNK):
                blk = buf[:min(CHUNK, n_test - lo)]
                read_exact(f, blk)
                m = (sfen_hash(sfen_words(blk)) % np.uint64(passes)) == k
                parts.append(blk[m].copy())
                idxs.append(np.flatnonzero(m) + lo)
        test = np.concatenate(parts)
        tidx = np.concatenate(idxs)
        del parts, idxs
        if len(test) == 0:
            continue
        keys = TestKeys(test)
        del test
        n_unique += keys.n
        found_any = np.zeros(keys.n, dtype=bool)
        for i, (path, n) in enumerate(zip(excludes, counts)):
            found_here = np.zeros(keys.n, dtype=bool)
            with open(path, "rb", buffering=0) as f:
                for lo in range(0, n, CHUNK):
                    block = buf[:min(CHUNK, n - lo)]
                    read_exact(f, block)
                    words = sfen_words(block)
                    sel = np.flatnonzero((sfen_hash(words) % np.uint64(passes)) == k)  # この組の局面だけ比べる
                    hit = keys.match(np.ascontiguousarray(words[sel]))
                    if len(hit):
                        found_here[hit] = True
            per_file[i] += int(found_here.sum())
            found_any |= found_here
        n_found += int(found_any.sum())
        drop_idx = np.sort(tidx[found_any[keys.inverse]])
        if len(drop_idx):
            byte = drop_idx >> 3
            bit = np.left_shift(np.uint8(1), (drop_idx & 7).astype(np.uint8))
            st = np.flatnonzero(np.concatenate(([True], byte[1:] != byte[:-1])))
            drop_bits[byte[st]] |= np.bitwise_or.reduceat(bit, st)
        del keys, found_any, tidx, drop_idx
        log.info("  %d/%d 組目まで比べました (%.0fs)", k + 1, passes, time.monotonic() - t0)

    edges = list(PLY_BANDS) + [None]
    band_n = np.zeros(len(edges) - 1, dtype=np.int64)
    band_d = np.zeros(len(edges) - 1, dtype=np.int64)
    n_drop = 0
    out = None
    tmp = None
    if not args.dry_run:
        tmp = args.output.with_name(args.output.name + ".tmp")
        out = open(tmp, "wb")
    try:
        with open(test_path, "rb", buffering=0) as f:
            for lo in range(0, n_test, CHUNK):
                blk = buf[:min(CHUNK, n_test - lo)]
                read_exact(f, blk)
                d = np.unpackbits(drop_bits[lo >> 3:(lo + len(blk) + 7) >> 3], bitorder="little")[:len(blk)].astype(bool)
                n_drop += int(d.sum())
                ply = np.ascontiguousarray(blk[:, PLY_OFS:PLY_OFS + 2]).view("<u2").ravel()
                band = np.searchsorted(np.array(PLY_BANDS), ply, side="right") - 1  # 1 手未満は -1 (どの帯にも入れない)
                ok = band >= 0
                band_n += np.bincount(band[ok], minlength=len(band_n))
                band_d += np.bincount(band[ok & d], minlength=len(band_d))
                if out is not None:
                    out.write(blk[~d].tobytes())
    finally:
        if out is not None:
            out.close()
    n_keep = n_test - n_drop
    for path, c in zip(excludes, per_file):
        log.info("  %s に出てくるテストの局面: %s (異なる局面の %.1f%%)", path.name, f"{c:,}", 100 * c / max(1, n_unique))
    log.info("取り除く: %s 局面 (%.1f%%)、異なる局面 %s (%.1f%%)  → 残り %s 局面",
             f"{n_drop:,}", 100 * n_drop / n_test, f"{n_found:,}", 100 * n_found / max(1, n_unique), f"{n_keep:,}")
    for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        if band_n[b]:
            log.info("  %-10s テスト %10s 局面のうち %10s を取り除く (%5.1f%%)",
                     band_label(lo, hi), f"{int(band_n[b]):,}", f"{int(band_d[b]):,}", 100 * band_d[b] / band_n[b])
    if args.dry_run:
        log.info("--dry-run なので書き出しません")
        return 0
    if n_keep == 0:
        log.warning("テストの局面がすべて学習用に含まれていたので、空のファイルを書き出します")
    os.replace(tmp, args.output)
    log.info("完了: %s 局面 → %s (%s bytes)", f"{n_keep:,}", args.output, f"{n_keep * RECORD:,}")
    return 0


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
    excludes = collect_inputs(args.exclude, args.exclude_list, log.warning)
    test_path = args.test.resolve()
    if test_path in excludes:
        raise SystemExit(f"テストの PSV が --exclude にも入っています: {args.test}")
    if args.output is not None and not args.dry_run:
        out_path = args.output.resolve()
        if out_path == test_path or out_path in excludes:
            raise SystemExit(f"出力先が入力と同じファイルです: {args.output}")
        if out_path.exists() and not args.force:
            raise SystemExit(f"出力ファイルが既にあります (上書きするなら --force): {args.output}")

    n_test = record_count(args.test)
    if n_test == 0:
        raise SystemExit(f"テストの PSV に局面がありません: {args.test}")
    passes = max(1, math.ceil(n_test * TEST_BYTES_PER_RECORD / (args.memory_mib * 2**20)))
    if passes > 1:
        counts = [record_count(x) for x in excludes]
        total = sum(counts)
        log.info("テスト %s: %s 局面 (--memory-mib %d に収まらないので、局面のハッシュで %d 組に分けて比べます。"
                 "学習用の PSV を %d 回読みます)", args.test.name, f"{n_test:,}", args.memory_mib, passes, passes)
        log.info("学習用 %d ファイル, %s 局面 (%.2f GiB)", len(excludes), f"{total:,}", total * RECORD / 2**30)
        return exclude_multipass(test_path, n_test, excludes, counts, passes, args)
    test = np.empty((n_test, RECORD), dtype=np.uint8)
    with open(args.test, "rb", buffering=0) as f:
        read_exact(f, test)
    keys = TestKeys(test)
    log.info("テスト %s: %s 局面 (異なる局面 %s)", args.test.name, f"{n_test:,}", f"{keys.n:,}")

    counts = [record_count(x) for x in excludes]
    total = sum(counts)
    log.info("学習用 %d ファイル, %s 局面 (%.2f GiB)", len(excludes), f"{total:,}", total * RECORD / 2**30)

    found_any = np.zeros(keys.n, dtype=bool)
    per_file: list[int] = []
    buf = np.empty((CHUNK, RECORD), dtype=np.uint8)
    t0, last, done = time.monotonic(), 0.0, 0
    for path, n in zip(excludes, counts):
        found_here = np.zeros(keys.n, dtype=bool)
        with open(path, "rb", buffering=0) as f:
            for lo in range(0, n, CHUNK):
                k = min(CHUNK, n - lo)
                block = buf[:k]
                read_exact(f, block)
                hit = keys.match(sfen_words(block))
                if len(hit):
                    found_here[hit] = True
                done += k
                now = time.monotonic()
                if now - last >= 1.0:
                    last = now
                    print(f"\r  読み込み {done / max(total, 1):.1%} ({now - t0:.0f}s)", end="",
                          file=sys.stderr, flush=True)
        per_file.append(int(found_here.sum()))
        found_any |= found_here
    if total:
        print(f"\r  読み込み 100.0% ({time.monotonic() - t0:.0f}s)", file=sys.stderr, flush=True)

    drop = found_any[keys.inverse]
    n_drop = int(drop.sum())
    n_keep = n_test - n_drop
    for path, c in zip(excludes, per_file):
        log.info("  %s に出てくるテストの局面: %s (異なる局面の %.1f%%)", path.name, f"{c:,}", 100 * c / keys.n)
    log.info("取り除く: %s 局面 (%.1f%%)、異なる局面 %s (%.1f%%)  → 残り %s 局面",
             f"{n_drop:,}", 100 * n_drop / n_test, f"{int(found_any.sum()):,}", 100 * found_any.mean(), f"{n_keep:,}")

    ply = np.ascontiguousarray(test[:, PLY_OFS:PLY_OFS + 2]).view("<u2").ravel()
    edges = list(PLY_BANDS) + [None]
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = ply >= lo if hi is None else (ply >= lo) & (ply < hi)
        n_band = int(sel.sum())
        if n_band:
            d = int((drop & sel).sum())
            log.info("  %-10s テスト %10s 局面のうち %10s を取り除く (%5.1f%%)",
                     band_label(lo, hi), f"{n_band:,}", f"{d:,}", 100 * d / n_band)

    if args.dry_run:
        log.info("--dry-run なので書き出しません")
        return 0
    if n_keep == 0:
        log.warning("テストの局面がすべて学習用に含まれていたので、空のファイルを書き出します")
    tmp = args.output.with_name(args.output.name + ".tmp")
    with open(tmp, "wb") as f:
        keep_idx = np.nonzero(~drop)[0]
        for lo in range(0, len(keep_idx), CHUNK):
            f.write(test[keep_idx[lo:lo + CHUNK]].tobytes())
    os.replace(tmp, args.output)
    log.info("完了: %s 局面 → %s (%s bytes)", f"{n_keep:,}", args.output, f"{n_keep * RECORD:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
