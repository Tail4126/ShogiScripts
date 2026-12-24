#!/usr/bin/env python3
"""ENABLE_SEARCH_TREE_SAMPLING のやねうら王が書いた PSV を調べ、局面を探索し直して評価値を入れ直す。

ENABLE_SEARCH_TREE_SAMPLING 付きでビルドしたやねうら王は、探索中に評価関数を呼んだ局面を
SearchTreeSampleRate の確率で SearchTreeSampleFile に書き出す。そのレコードは
  score       : その局面の静的評価 (探索なしの評価関数の値。手番側から見た やねうら王内部の値)
  move        : 0 (指し手なし)
  gamePly     : 局面の手数
  game_result : 0 (対局結果は不明なので引き分けの値)
で、探索木の局面なので同じ局面がたくさん重複し、駒の取り合いの途中のような局面も多い。
このスクリプトは、それを教師に使える形にする。

  1. 解析   : レコード数・重複・手数と静的評価の分布・王手の局面の割合などを表示する (--analyze-only ならここまで)
              重複は局面のハッシュで調べ、--memory-mib に収まらなければ --tmp-dir の一時ファイルに分けて調べる
              (数億レコードでも、メモリはレコード数 × 10〜20 バイトほど)
  2. 選別   : 重複を除き (最初に出てきたレコードを残す)、--min-ply / --max-static などで絞り、
              --max-positions / --sample-rate で減らす (選び方は --seed で決まる)
  3. 探索   : 選んだ局面を やねうら王で 1 局面ずつ探索し (--nodes / --depth / --movetime)、
              score に探索の評価値 (手番側視点。--score-rescale で換算できる)、move に最善手を入れて書き出す。
              gamePly は元のまま。game_result は、--result-scale を付ければ評価値の勝率で引いた勝ち/負け、
              付けなければ 0 (下の「注意」)。

詰みの局面 (指し手がない) や、エンジンが resign / win を返した局面は書き出さない。
詰みの評価値は yo_selfplay_psv.py と同じく やねうら王の内部表現 ±(32000 - 手数) で書く (--skip-mate-scores で除外)。

途中で止めても (Ctrl+C)、もう一度同じコマンドを実行すれば続きから再開する
(出力ファイルの横に <出力>.progress.json を置く。最後まで終わったら消す)。
エンジン・思考量・USI オプション・評価値の換算などが前回と違うときは、違う設定の値が 1 つのファイルに混ざらないように
止める (混ぜてよければ --allow-changed-settings)。
最初からやり直すときは --restart (--force でも同じ。出力ファイルがすでにあるときの上書きも、これを付ける)。

大きな入力 (数十億レコード)
  - 選ぶ局面は、入力を 100 万レコードずつのまとまりに分けて、まとまりごとに決める (選んだ局面の一覧を
    メモリに持たない)。使うメモリはレコード数によらず数百 MB (重複を除くときは、ほかに 1 レコード 1 bit)。
  - 最初の起動で入力を 1 回読んで、まとまりごとの使える局面の数を数え、<出力>.progress.json に保存する。
    再開するときは入力を読み直さずに、すぐ続きから探索する。
  - 重複を除くとき (既定) は、重複の確認の結果 (どのレコードを残すか、1 レコード 1 bit) を
    <出力>.dedup.bits に保存して、再開のときに使う (80 億レコードで 1 GB。終わったら消す)。
  - --no-dedup なら、重複の確認 (一時ファイルとハッシュの並べ替え) をまったくしない。
    psv_shuffle.py --dedup で重複を除いたファイルを入力にするときは、--no-dedup にする。

探索木の局面の書き出し (--option SearchTreeSampleFile=tree.psv)
  ENABLE_SEARCH_TREE_SAMPLING 付きのやねうら王なら、yo_selfplay_psv.py と同じく
      --option SearchTreeSampleFile=tree.psv --option SearchTreeSampleMode=DepthLeaf --option SearchTreeSampleRate=1
  のように指定すると、探索し直す探索の木の局面を tree.psv に書き出す (相対パスは本スクリプトを実行したフォルダから
  見た位置)。書いた tree.psv は、また psv_rescore.py の入力にできる。
  - エンジンはそれぞれ自分だけの一時ファイル (tree.psv.w00.tmp, tree.psv.w01.tmp, ...) に書き、ワーカーがチャンクの
    探索を終えるたびに読んで渡す。tree.psv には本スクリプトがチャンクの順に書くので、局面の並びは --workers の数や
    再開によらない (SearchTreeSampleMode=DepthLeaf で、SearchTreeSampleSeed を 1 以上にするか
    SearchTreeSamplePerSearch=0 にすると、中身も同じになる)。
  - 追加パッチ YaneuraOu-masterX-SearchTreeSample の tree_leaf_sampler.h がある版 (2026-12-24 に整理したもの) を
    当てたやねうら王が必要。集めた局面を bestmove を返す前に書くので、チャンクの探索が終わったらすぐに読める
    (それより前の版は返した後に書くので、最後の探索の分を取りこぼすことがある。USI オプション SearchTreeSampleSeed が
    なければエラーにする)。
  - 途中で止めて再開すると、tree.psv を前回書き終えた位置まで切り詰めてから続ける (同じチャンクの分が二重に入らない)。
  - 別の探索 (別の --output) が途中のまま残っている tree.psv には書かない (止める)。その探索を再開したときに、後から
    追記した分が消えないようにするため。使っている探索は <tree.psv>.writer.json に記録し、最後まで終わったら消す。
  - tree.psv がすでにあれば、その後ろに追記する。--restart (--force) で最初からやり直すと、前回この出力の探索で
    tree.psv に書いた分を消す (最後まで終わった探索の分も、<出力>.tree.json に記録した位置で消す。
    その後に別の実行が追記していれば、消さずに知らせる)。
  - SearchTreeSampleMode=DepthLeaf は --depth の探索でしか書き出さない。

注意
  - 探索木の局面には本当の勝敗がない。--result-scale S を付けると、yo_selfplay_psv.py の枝分かれ局面
    (--branch-result-scale) と同じく、勝率 1 / (1 + exp(-評価値 / S)) で勝ち (1) / 負け (-1) を引いて入れる
    (期待値が評価値の勝率と同じになるので、学習で勝敗を混ぜても、目標が勝率 50% の方に引っぱられない)。
    S は学習の wrm_target_scaling (自己対局の教師で測った S-teacher。--score-rescale を使うなら換算後の値) にする。
    引く乱数は局面と --seed で決まるので、--workers の数や再開によらず同じになる。
    付けないと game_result はすべて 0 (引き分け) になるので、学習では勝敗を混ぜない設定にするか、
    対局から作った教師と混ぜる割合に気をつけること。
  - 自己対局の教師を yo_selfplay_psv.py --score-rescale S:S2 で換算しているなら、ここでも同じ
    --score-rescale S:S2 を付けて尺度をそろえる (詰みと優等局面 / 劣等局面の値には掛けない)。
  - 64 局面ごとに isready を送り、エンジンの置換表と探索の履歴を消してから探索する (--isready-each-chunk、既定)。
    こうすると、--workers の数や途中で止めて再開したかどうかによらず、同じ入力と設定なら同じ結果になる。
    --no-isready-each-chunk にすると isready の分 (1 回数十ミリ秒) だけ速くなるが、置換表を局面のあいだで
    引き継ぐので、どの局面をどのエンジンが探索するかで値が少し変わる (同じ結果になるのは --workers 1 で
    止めずに最後まで流したときだけ)。
  - cshogi が必要 (PackedSfen を局面に戻すのと、指し手の変換に使う)。
  - 共通の部品のフォルダ psvlib を、同じフォルダに置いて使う。

使い方
  psv_rescore.py tree.w*.psv --analyze-only   (yo_selfplay_psv.py が書いたプロセスごとのファイルをまとめて)
  psv_rescore.py sample.psv --analyze-only
  psv_rescore.py sample.psv --output rescored.psv --engine YaneuraOu.exe --option EvalDir=eval --nodes 20000
  psv_rescore.py s1.psv s2.psv --output rescored.psv --engine YaneuraOu.exe --option EvalDir=eval ^
      --depth 8 --workers 4 --max-positions 2000000 --max-static 3000 --skip-in-check
  psv_rescore.py tree.w*.psv --output tree_rescored.psv --engine YaneuraOu.exe --option EvalDir=eval ^
      --depth 8 --score-rescale 499:524 --result-scale 524   (自己対局の教師と尺度・勝敗欄をそろえる)

必要なもの: Python 3.15 (3.10 以降なら動く), numpy, cshogi
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import multiprocessing
import multiprocessing.util as mp_util
import os
import random
import signal
import struct
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

import numpy as np

from psvlib import usi_engine as usi
from psvlib.psv_common import (RECORD, CtrlC, check_disk_space, expand_inputs, king_ok, sample_indices, save_json,
                               sfen_hash)

try:
    import cshogi
except ImportError:  # --analyze-only の王手の割合以外は cshogi なしでは動かない
    cshogi = None

log = logging.getLogger("psv_rescore")

PSV_DTYPE = np.dtype([("sfen", "V32"), ("score", "<i2"), ("move", "<u2"), ("ply", "<u2"),
                      ("result", "i1"), ("pad", "u1")])
assert PSV_DTYPE.itemsize == RECORD
PSV_STRUCT = struct.Struct("<32shHHbB")  # PSV_DTYPE と同じ並び

CHUNK = 64  # 1 回にエンジン 1 つへ渡す局面数 (隣り合う局面を同じエンジンで探索すると置換表が役に立つ)
PROGRESS_VERSION = 2
SKIP_REASONS = {
    "terminal": "指し手がない (詰み)",
    "in_check": "王手されている (--skip-in-check)",
    "resign": "エンジンが投了 (resign)",
    "win": "エンジンが宣言勝ち (win)",
    "mate": "詰みの評価値 (--skip-mate-scores)",
    "max_abs": "評価値が --max-abs-score を超える",
    "no_score": "評価値が出なかった",
    "illegal": "エンジンの最善手が非合法",
    "bad_sfen": "局面を読めない",
    "timeout": "探索が --go-timeout で終わらない",
    "error": "エンジンの異常終了",
}


# ---------------------------------------------------------------------------
# 入力
# ---------------------------------------------------------------------------


@dataclass
class Inputs:
    paths: list[Path]
    maps: list[np.ndarray]  # 各ファイルの memmap (PSV_DTYPE)
    offsets: np.ndarray  # 各ファイルの先頭レコードの通し番号 (len = ファイル数 + 1)
    tails: list[int]  # 各ファイルの末尾の 40 の倍数に足りないバイト数 (書きかけ)

    @property
    def total(self) -> int:
        return int(self.offsets[-1])

    def records(self, gidx: np.ndarray) -> np.ndarray:
        """通し番号 (昇順でなくてよい) のレコードを取り出す。"""
        out = np.empty(len(gidx), dtype=PSV_DTYPE)
        fi = np.searchsorted(self.offsets, gidx, side="right") - 1
        for f in np.unique(fi):
            m = fi == f
            out[m] = self.maps[f][gidx[m] - self.offsets[f]]
        return out

    def read(self, lo: int, hi: int) -> np.ndarray:
        """通し番号 lo 〜 hi - 1 のレコードを (ファイルをまたいでも) 続けて読む (コピー)。"""
        out = np.empty(hi - lo, dtype=PSV_DTYPE)
        f = int(np.searchsorted(self.offsets, lo, side="right")) - 1
        pos = lo
        while pos < hi:
            a = pos - int(self.offsets[f])
            b = min(hi, int(self.offsets[f + 1])) - int(self.offsets[f])
            if b > a:
                out[pos - lo:pos - lo + b - a] = self.maps[f][a:b]
                pos += b - a
            f += 1
        return out

    def signature(self) -> list:
        return [[str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns] for p in self.paths]


def open_inputs(paths: list[Path]) -> Inputs:
    maps, sizes, tails = [], [], []
    for p in paths:
        if not p.is_file():
            raise SystemExit(f"入力ファイルが見つかりません: {p}")
        size = p.stat().st_size
        n = size // RECORD
        tails.append(size - n * RECORD)
        maps.append(np.memmap(p, dtype=PSV_DTYPE, mode="r", shape=(n,)) if n else np.empty(0, PSV_DTYPE))
        sizes.append(n)
    offsets = np.zeros(len(paths) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(sizes)
    return Inputs(paths, maps, offsets, tails)


def as_bytes(recs: np.ndarray) -> np.ndarray:
    """PSV_DTYPE のレコードを (n, 40) uint8 として見る。"""
    return recs.view(np.uint8).reshape(len(recs), RECORD)


SCAN_CHUNK = 4_000_000  # 重複を調べるとき、1 回に読むレコード数 (160 MB)
H2_SEED = 0xE17D05ACE17D05AC  # 2 つ目のハッシュの種 (1 つ目と違う値ならよい)
N_BUCKETS = 256  # 一時ファイルに分けるときの数 (ハッシュの上位 8 bit)
BLOCK = 1 << 20  # 選別の単位のレコード数 (このまとまりごとに、選ぶ局面が決まる)


def set_bits(bitmap: np.ndarray, idx: np.ndarray) -> None:
    """bitmap (1 レコード 1 bit、下位の bit から) の idx (昇順、重複なし) の bit を立てる。"""
    if len(idx) == 0:
        return
    byte = idx >> 3
    bit = np.left_shift(np.uint8(1), (idx & 7).astype(np.uint8))
    starts = np.flatnonzero(np.concatenate(([True], byte[1:] != byte[:-1])))
    bitmap[byte[starts]] |= np.bitwise_or.reduceat(bit, starts)


def get_bits(bitmap: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """bitmap の lo 〜 hi - 1 の bit (bool)。lo は 8 の倍数であること。"""
    return np.unpackbits(np.asarray(bitmap[lo >> 3:(hi + 7) >> 3]), bitorder="little")[:hi - lo].astype(bool)


@dataclass
class DedupScan:
    """局面の重複を調べた結果。"""
    bad_king: int = 0  # 玉の升が壊れたレコードの数 (重複は調べない)
    first: np.ndarray | None = None  # 局面ごとに最初に出てきたレコードの bit (1 レコード 1 bit)。want_first=False なら None
    n_unique: int = 0
    n_once: int = 0  # 1 回だけ出た局面の数
    n_ge10: int = 0  # 10 回以上出た局面の数
    max_count: int = 0


def dedup_scan(inp: Inputs, want_first: bool, tmp_dir: Path, memory_mib: int, skip_disk_check: bool = False,
               verbose: bool = True) -> DedupScan:
    """全レコードを少しずつ読んで、局面の重複を調べる。

    局面は PackedSfen の 2 つのハッシュ (64 bit + 32 bit) で見分ける (別の局面を同じとみなす確率は、
    4 億局面でも 1e-9 ほど)。ハッシュと通し番号 (1 レコード 16 バイト) が --memory-mib に収まればメモリの中で、
    収まらなければハッシュの上位 8 bit で 256 個の一時ファイル (--tmp-dir) に分けてから 1 つずつ調べる。
    同じ局面のうち、通し番号の一番小さい (最初に出てきた) レコードを残す。
    残すレコードは、1 レコード 1 bit の表 (80 億レコードで 1 GB) で返す。"""
    total = inp.total
    big = total >= 2**32
    rec_dt = np.dtype([("h1", "<u8"), ("h2", "<u4"), ("idx", "<u8" if big else "<u4")])
    external = total * rec_dt.itemsize > memory_mib * 2**20
    if external:
        check_disk_space([(tmp_dir, total * rec_dt.itemsize, "重複を調べる一時ファイル")], skip_disk_check)
    files: list = []
    paths: list[Path] = []
    mem_parts: list[np.ndarray] = []
    res = DedupScan(first=np.zeros((total + 7) // 8, dtype=np.uint8) if want_first else None)
    t0 = time.time()
    done = 0
    next_report = 0.1
    try:
        if external:
            tmp_dir.mkdir(parents=True, exist_ok=True)
            tag = f"psv_rescore_dedup_{os.getpid()}_{int(time.time())}"
            paths = [tmp_dir / f"{tag}_{b:03d}.bin" for b in range(N_BUCKETS)]
            files = [open(q, "wb") for q in paths]
            if verbose:
                print(f"  重複の確認: {total:,} レコードのハッシュが --memory-mib {memory_mib} に収まらないので、"
                      f"一時ファイル {N_BUCKETS} 個 (合わせて {total * rec_dt.itemsize / 2**30:.1f} GiB) を {tmp_dir} に作ります")
        for f_i, m in enumerate(inp.maps):
            base = int(inp.offsets[f_i])
            for s0 in range(0, len(m), SCAN_CHUNK):
                part = np.ascontiguousarray(m[s0:s0 + SCAN_CHUNK])
                n = len(part)
                raw = as_bytes(part)
                k_ok = king_ok(raw)
                res.bad_king += int(n - np.count_nonzero(k_ok))
                words = np.ascontiguousarray(raw[:, :32]).view("<u8")
                sel = np.flatnonzero(k_ok)
                words = words[sel]
                rec = np.empty(len(sel), dtype=rec_dt)
                rec["h1"] = sfen_hash(words)
                rec["h2"] = sfen_hash(words, H2_SEED, (3, 1, 2, 0)) >> np.uint64(32)
                rec["idx"] = sel + (base + s0)
                del words, sel, raw, part
                if external:
                    bucket = (rec["h1"] >> np.uint64(56)).astype(np.uint8)
                    order = np.argsort(bucket, kind="stable")  # 同じ箱の中では通し番号の順のまま
                    rec = rec[order]
                    cuts = np.searchsorted(bucket[order], np.arange(N_BUCKETS + 1))
                    for b in range(N_BUCKETS):
                        if cuts[b + 1] > cuts[b]:
                            rec[cuts[b]:cuts[b + 1]].tofile(files[b])
                else:
                    mem_parts.append(rec)
                done += n
                if verbose and total >= 50_000_000 and done >= next_report * total:
                    print(f"  重複の確認: 読み込み {done / total:.0%} ({time.time() - t0:.0f} 秒)", flush=True)
                    next_report += 0.1
        for fp in files:
            fp.close()
        files = []

        def group(rec: np.ndarray) -> None:
            if len(rec) == 0:
                return
            order = np.lexsort((rec["h2"], rec["h1"]))  # 安定なので、同じ局面の中では通し番号の順
            h1 = rec["h1"][order]
            h2 = rec["h2"][order]
            start = np.ones(len(rec), dtype=bool)
            start[1:] = (h1[1:] != h1[:-1]) | (h2[1:] != h2[:-1])
            del h1, h2
            starts = np.flatnonzero(start)
            del start
            counts = np.diff(np.append(starts, len(rec)))
            res.n_unique += len(starts)
            res.n_once += int(np.count_nonzero(counts == 1))
            res.n_ge10 += int(np.count_nonzero(counts >= 10))
            res.max_count = max(res.max_count, int(counts.max()))
            if res.first is not None:
                firsts = rec["idx"][order[starts]].astype(np.int64)
                firsts.sort()
                set_bits(res.first, firsts)

        if external:
            for b, q in enumerate(paths):
                group(np.fromfile(q, dtype=rec_dt))
                q.unlink()
            if verbose:
                print(f"  重複の確認: 終わり ({time.time() - t0:.0f} 秒)", flush=True)
        else:
            group(np.concatenate(mem_parts) if mem_parts else np.empty(0, dtype=rec_dt))
            mem_parts = []
        return res
    finally:
        for fp in files:
            fp.close()
        for q in paths:
            try:
                q.unlink()
            except FileNotFoundError:
                pass


# ---------------------------------------------------------------------------
# 解析
# ---------------------------------------------------------------------------


PCT_QS = (0, 1, 10, 50, 90, 99, 100)


def pct_hist(hist: np.ndarray, offset: int, qs=PCT_QS) -> str:
    """値ごとの度数 (hist[v + offset]) から、np.percentile(method="lower") と同じ値を求めて並べる。"""
    n = int(hist.sum())
    if n == 0:
        return "-"
    cum = np.cumsum(hist)
    out = []
    for q in qs:
        qf = np.float64(q) / 100.0
        k = int(np.floor(n * qf + (1.0 + qf * -1.0) - 1.0))  # numpy の "lower" と同じ計算 (q × (n − 1) の切り捨て)
        k = min(max(k, 0), n - 1)
        v = int(np.searchsorted(cum, k, side="right")) - offset
        out.append(f"{q}%:{v}")
    return "  ".join(out)


@dataclass
class ScanStats:
    """全レコードの手数と静的評価の分布など (少しずつ読んで数える。メモリは数 MB)。"""
    total: int = 0
    bad_king: int = 0
    ply_hist: np.ndarray = field(default_factory=lambda: np.zeros(65536, dtype=np.int64))
    score_hist: np.ndarray = field(default_factory=lambda: np.zeros(65536, dtype=np.int64))
    n_move: int = 0
    n_result: int = 0

    def add(self, recs: np.ndarray, k_ok: np.ndarray) -> None:
        self.total += len(recs)
        self.bad_king += int(len(recs) - np.count_nonzero(k_ok))
        self.ply_hist += np.bincount(recs["ply"], minlength=65536)
        self.score_hist += np.bincount(recs["score"].astype(np.int32) + 32768, minlength=65536)
        self.n_move += int(np.count_nonzero(recs["move"]))
        self.n_result += int(np.count_nonzero(recs["result"]))


def print_analysis(inp: Inputs, st: ScanStats, dd: DedupScan | None, dedup_note: str = "",
                   expect_games: bool = False) -> None:
    total = inp.total
    print(f"入力 {len(inp.paths)} ファイル / {total:,} レコード ({total * RECORD / 2**30:.2f} GiB)")
    for p, t in zip(inp.paths, inp.tails):
        if t:
            print(f"  注意: {p} の末尾 {t} バイトは書きかけなので無視します")
    if total == 0:
        return
    n_ok = total - st.bad_king
    if dd is not None:
        n_uni = dd.n_unique
        print(f"異なる局面 {n_uni:,} ({n_uni / total:.1%})  重複 {n_ok - n_uni:,}")
        if n_uni:
            print(f"  同じ局面の出現回数: 平均 {n_ok / n_uni:.2f}  最大 {dd.max_count:,}  "
                  f"1 回だけ {dd.n_once / n_uni:.1%}  10 回以上 {dd.n_ge10 / n_uni:.1%}")
    elif dedup_note:
        print(dedup_note)
    if n_ok < total:
        print(f"  玉の升が壊れたレコード {total - n_ok:,} 個 (読み飛ばします)")
    print(f"gamePly    : {pct_hist(st.ply_hist, 0)}")
    print(f"静的評価   : {pct_hist(st.score_hist, 32768)}")
    vals = np.abs(np.arange(65536, dtype=np.int32) - 32768)
    print("  |静的評価| : " + "  ".join(f">={t}:{int(st.score_hist[vals >= t].sum()) / total:.1%}"
                                       for t in (500, 1000, 2000, 3000, 10000)))
    if (st.n_move or st.n_result) and not expect_games:
        print(f"注意: 指し手 ({st.n_move / total:.1%}) や勝敗 ({st.n_result / total:.1%}) が入ったレコードがあります。"
              "サンプリングの PSV ではなく、普通の教師の PSV が混ざっていませんか")


def check_positions(inp: Inputs, check_sample: int, seed: int) -> None:
    """抜き出した局面を cshogi で調べ、王手などの割合を表示する。"""
    if cshogi is None:
        print("(cshogi がないので王手の局面の割合は調べません)")
        return
    total = inp.total
    idx = sample_indices(total, check_sample if check_sample else total, np.random.default_rng(seed))
    board = cshogi.Board()
    buf = np.empty(32, dtype=np.uint8)
    n_check = n_term = n_decl = n = 0
    for a in range(0, len(idx), 1 << 16):
        recs = inp.records(idx[a:a + (1 << 16)])
        recs = recs[king_ok(as_bytes(recs))]
        for r in recs:
            buf[:] = np.frombuffer(r["sfen"].tobytes(), dtype=np.uint8)
            board.set_psfen(buf)
            n += 1
            n_check += board.is_check()
            if board.is_game_over():
                n_term += 1
            elif board.is_nyugyoku():
                n_decl += 1
    if n == 0:
        return
    print(f"局面の検査 ({n:,} 局面{'。抜き出し' if n < total else ''}): 王手されている {n_check / n:.1%}  "
          f"指し手なし {n_term / n:.2%}  宣言勝ちできる {n_decl / n:.2%}")


def scan_stats(inp: Inputs, verbose: bool = True) -> ScanStats:
    """手数・静的評価の分布を数える (--analyze-only 用。選別のときは count_blocks が同時に数える)。"""
    st = ScanStats()
    t0 = time.time()
    for lo in range(0, inp.total, SCAN_CHUNK):
        recs = inp.read(lo, min(inp.total, lo + SCAN_CHUNK))
        st.add(recs, king_ok(as_bytes(recs)))
        if verbose and inp.total >= 50_000_000 and (lo // SCAN_CHUNK) % 25 == 24:
            print(f"  分布の集計: {(lo + len(recs)) / inp.total:.0%} ({time.time() - t0:.0f} 秒)", flush=True)
    return st


def analyze(inp: Inputs, cfg: argparse.Namespace) -> None:
    if inp.total == 0:
        print_analysis(inp, ScanStats(), None)
        return
    dd = dedup_scan(inp, False, cfg.tmp_dir, cfg.memory_mib, cfg.no_disk_check) if cfg.dedup else None
    st = scan_stats(inp)
    print_analysis(inp, st, dd, "重複は調べていません (--no-dedup)")
    check_positions(inp, cfg.check_sample, cfg.seed)


# ---------------------------------------------------------------------------
# 選別
#
# 入力を BLOCK レコードずつのまとまりに分け、まとまりごとに「使える局面」(玉の升が正しい・重複の最初・手数・
# 静的評価・--sample-rate) を決める。--sample-rate の乱数は (--seed, まとまりの番号) で決まる。
# --max-positions は、まとまりごとの使える局面の数から、各まとまりで選ぶ数を (全体から一様に選んだのと同じ分布で)
# 決め、まとまりの中で一様に選ぶ。どれも (--seed, まとまりの番号) だけで決まるので、選んだ局面の一覧を
# メモリやファイルに持たなくても、何番目の局面かからいつでも同じ局面を求め直せる (80 億局面でも落ちず、
# 再開も速い)。まとまりごとの使える局面の数は最初に 1 回だけ数えて、<出力>.progress.json に保存する。
# ---------------------------------------------------------------------------


def eligible_mask(inp: Inputs, b: int, cfg: argparse.Namespace, first_bits: np.ndarray | None,
                  stats: ScanStats | None = None, funnel: dict | None = None) -> np.ndarray:
    """まとまり b の使える局面 (bool)。stats を渡すと手数などの分布を、funnel を渡すと絞り込みの段階ごとの数を数える。"""
    lo = b * BLOCK
    hi = min(inp.total, lo + BLOCK)
    recs = inp.read(lo, hi)
    m = king_ok(as_bytes(recs))
    if stats is not None:
        stats.add(recs, m)

    def count(name: str) -> None:
        if funnel is not None:
            funnel[name] = funnel.get(name, 0) + int(np.count_nonzero(m))

    if first_bits is not None:
        m &= get_bits(first_bits, lo, hi)
        count("after_dedup")
    if cfg.min_ply > 1 or cfg.max_ply is not None:
        ply = recs["ply"]
        m &= ply >= cfg.min_ply
        if cfg.max_ply is not None:
            m &= ply <= cfg.max_ply
        count("after_ply")
    if cfg.max_static is not None:
        m &= np.abs(recs["score"].astype(np.int32)) <= cfg.max_static
        count("after_static")
    if cfg.sample_rate < 1.0:
        m &= np.random.default_rng([cfg.seed & 0xFFFFFFFFFFFFFFFF, 0x5A3E, b]).random(hi - lo) < cfg.sample_rate
        count("after_rate")
    return m


def allocate(counts: np.ndarray, max_positions: int | None, seed: int) -> np.ndarray:
    """まとまりごとに選ぶ数。全体の使える局面から max_positions 個を一様に選ぶときの、各まとまりに入る数の分布
    (超幾何分布。10 億を超える数では二項分布で近似し、合計がちょうど max_positions になるように抑える)。"""
    counts = np.asarray(counts, dtype=np.int64)
    total = int(counts.sum())
    if max_positions is None or total <= max_positions:
        return counts.copy()
    rng = np.random.default_rng([seed & 0xFFFFFFFFFFFFFFFF, 0xA110C])
    k = np.zeros(len(counts), dtype=np.int64)
    rest_total, rest_pick = total, max_positions
    for b, c in enumerate(counts.tolist()):
        if rest_pick == 0:
            break
        if c == 0:
            continue
        other = rest_total - c
        if other == 0:
            x = rest_pick
        elif c < 10**9 and other < 10**9:
            x = int(rng.hypergeometric(c, other, rest_pick))
        else:
            x = int(rng.binomial(rest_pick, c / rest_total))
        x = min(c, rest_pick, max(x, rest_pick - other))
        k[b] = x
        rest_total -= c
        rest_pick -= x
    return k


def block_selection(inp: Inputs, b: int, cfg: argparse.Namespace, first_bits: np.ndarray | None,
                    count: int, take: int) -> np.ndarray:
    """まとまり b で選ぶ局面の通し番号 (昇順)。"""
    if take == 0:
        return np.empty(0, dtype=np.int64)
    pos = np.flatnonzero(eligible_mask(inp, b, cfg, first_bits)) + b * BLOCK
    if len(pos) != count:
        raise SystemExit(f"入力の {b * BLOCK:,} 番目からのレコードが、最初に数えたときと違います "
                         "(実行中に入力ファイルが変わりましたか)。最初からやり直すなら --force を付けてください")
    if take < count:
        pick = np.random.default_rng([cfg.seed & 0xFFFFFFFFFFFFFFFF, 0x5E1EC7, b]).choice(count, size=take, replace=False)
        pos = pos[np.sort(pick)]
    return pos.astype(np.int64)


class BlockSelection:
    """選んだ局面を、まとまりごとにその場で求め直す (一覧をメモリに持たない)。"""

    def __init__(self, inp: Inputs, cfg: argparse.Namespace, first_bits: np.ndarray | None,
                 counts: np.ndarray, take: np.ndarray) -> None:
        self.inp, self.cfg, self.first_bits = inp, cfg, first_bits
        self.counts = np.asarray(counts, dtype=np.int64)
        self.take = np.asarray(take, dtype=np.int64)
        self.cum = np.concatenate(([0], np.cumsum(self.take)))
        self.n = int(self.cum[-1])
        self.cache: dict[int, np.ndarray] = {}

    def block(self, b: int) -> np.ndarray:
        if b not in self.cache:
            if len(self.cache) >= 3:
                self.cache.pop(min(self.cache))
            self.cache[b] = block_selection(self.inp, b, self.cfg, self.first_bits,
                                            int(self.counts[b]), int(self.take[b]))
        return self.cache[b]

    def get(self, s: int, e: int) -> np.ndarray:
        """s 番目から e - 1 番目に選んだ局面の通し番号。"""
        out = []
        b = int(np.searchsorted(self.cum, s, side="right")) - 1
        while s < e:
            a = s - int(self.cum[b])
            n = min(e, int(self.cum[b + 1])) - s
            if n > 0:
                out.append(self.block(b)[a:a + n])
                s += n
            b += 1
        return np.concatenate(out) if out else np.empty(0, dtype=np.int64)


@dataclass
class CountResult:
    counts: np.ndarray  # まとまりごとの使える局面の数
    stats: ScanStats
    funnel: dict  # 絞り込みの段階ごとの数


def count_blocks(inp: Inputs, cfg: argparse.Namespace, first_bits: np.ndarray | None) -> CountResult:
    """全部のまとまりの使える局面を数える (入力を 1 回読む)。手数などの分布も一緒に数える。"""
    n_blocks = (inp.total + BLOCK - 1) // BLOCK
    counts = np.zeros(n_blocks, dtype=np.int64)
    st = ScanStats()
    funnel: dict = {}
    t0 = time.time()
    next_report = 0.1
    for b in range(n_blocks):
        m = eligible_mask(inp, b, cfg, first_bits, st, funnel)
        counts[b] = int(np.count_nonzero(m))
        done = min(inp.total, (b + 1) * BLOCK)
        if inp.total >= 50_000_000 and done >= next_report * inp.total:
            print(f"  選別: 使える局面を数えています {done / inp.total:.0%} ({time.time() - t0:.0f} 秒)", flush=True)
            next_report += 0.1
    return CountResult(counts, st, funnel)


def bitmap_path(output: Path) -> Path:
    return output.with_name(output.name + ".dedup.bits")


def save_bitmap(path: Path, bits: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp")
    bits.tofile(tmp)
    os.replace(tmp, path)


def load_bitmap(path: Path, total: int) -> np.ndarray | None:
    if not path.is_file() or path.stat().st_size != (total + 7) // 8:
        return None
    return np.fromfile(path, dtype=np.uint8)


# ---------------------------------------------------------------------------
# 探索
# ---------------------------------------------------------------------------


@dataclass
class ChunkResult:
    data: bytes = b""
    skips: dict[str, int] = field(default_factory=dict)
    written: int = 0
    mates: int = 0
    pairs: list[tuple[int, int]] = field(default_factory=list)  # (静的評価, 探索の評価値) 詰み以外
    tree: bytes = b""  # このチャンクの探索でエンジンが書いた探索木の局面 (SearchTreeSampleFile を指定したとき)


class Worker:
    """1 つのエンジンと cshogi の盤面を持つ (探索用の子プロセスに 1 つ)。"""

    def __init__(self, cfg: argparse.Namespace, wid: int, io_log: IO[str] | None) -> None:
        self.cfg = cfg
        self.wid = wid
        self.io_log = io_log
        self.engine: usi.UsiEngine | None = None
        self.board = cshogi.Board()
        self.consecutive_errors = 0
        self.send_error: usi.EngineError | None = None  # begin で送れなかったとき (finish でやり直す)
        # 探索木の局面: このエンジンだけが書く一時ファイル。チャンクごとに読んで親プロセスに渡し、空にする
        self.tree_tmp = tree_tmp_path(cfg.tree_out, wid) if cfg.tree_out else None
        if self.tree_tmp is not None:
            self.tree_tmp.write_bytes(b"")  # 前回の実行の残り (書き出していないチャンクの分) を消す

    def start(self) -> usi.UsiEngine:
        """エンジンを用意する (なければ起動して isready を済ませる)。"""
        if self.engine is None:
            cfg = self.cfg
            opts = list(cfg.engine_opts)
            if self.tree_tmp is not None:
                # 探索中に強制終了したときの書きかけのレコードを切り落としてから、続きを書かせる
                usi.repair_sample_tail(self.tree_tmp, f"w{self.wid}")
                opts = [(k, str(self.tree_tmp) if k == usi.SAMPLE_FILE_OPT else v) for k, v in opts]
            e = usi.UsiEngine(cfg.engine, cfg.engine_cwd, opts, f"w{self.wid}", self.io_log,
                              cfg.go_timeout, cfg.prefer_exact, cfg.priority_flags)
            try:
                e.new_game(isready_each_game=True)
            except usi.EngineError:
                e.quit(force=True)
                raise
            self.engine = e
        return self.engine

    def drop(self) -> None:
        if self.engine is not None:
            self.engine.quit(force=True)
            self.engine = None

    def quit(self) -> None:
        if self.engine is not None:
            self.engine.quit()
            self.engine = None

    def search(self, sfen: str, first_attempt: int = 0) -> usi.GoResult:
        """探索する。エンジンが落ちたら 1 回だけ起動し直してやり直す。"""
        for attempt in range(first_attempt, 2):
            try:
                res = self.start().go(f"position sfen {sfen}", self.cfg.go_args)
                self.consecutive_errors = 0
                return res
            except usi.EngineTimeout:
                self.drop()
                raise
            except usi.EngineError as e:
                self.drop()
                self.consecutive_errors += 1
                if attempt or self.consecutive_errors >= self.cfg.max_consecutive_errors:
                    raise
                log.warning("[w%d] %s (起動し直してやり直します)", self.wid, e)
        raise AssertionError

    # 局面を送る (begin) のと結果を受け取る (finish) を分けたもの。begin の後、finish までの間に
    # 前の局面の後始末をすると、その間もエンジンは探索を続けられる。失敗したときの扱いは search と同じ。
    def begin(self, sfen: str) -> None:
        try:
            self.start().go_send(f"position sfen {sfen}", self.cfg.go_args)
            self.send_error = None
        except usi.EngineError as e:
            self.send_error = e

    def finish(self, sfen: str) -> usi.GoResult:
        err = self.send_error
        self.send_error = None
        if err is None:
            assert self.engine is not None
            try:
                res = self.engine.go_recv()
                self.consecutive_errors = 0
                return res
            except usi.EngineError as e:
                err = e
        # search の 1 回目 (attempt 0) に失敗したときと同じ
        self.drop()
        if isinstance(err, usi.EngineTimeout):
            raise err
        self.consecutive_errors += 1
        if self.consecutive_errors >= self.cfg.max_consecutive_errors:
            raise err
        log.warning("[w%d] %s (起動し直してやり直します)", self.wid, err)
        return self.search(sfen, first_attempt=1)

    def collect_tree(self) -> bytes:
        """このチャンクの探索でエンジンが一時ファイルに書いた探索木の局面を読み、一時ファイルを空にする。

        やねうら王 (setup_tree で確かめた版) は bestmove を返す前に書き終えているので、すぐに読んでよい。
        """
        assert self.tree_tmp is not None
        data = self.tree_tmp.read_bytes() if self.tree_tmp.exists() else b""
        data = data[:len(data) - len(data) % RECORD]  # 強制終了したときの書きかけのレコード
        self.tree_tmp.write_bytes(b"")
        return data

    def fresh(self) -> None:
        """置換表と探索の履歴を消す (isready)。起動したばかりのエンジンは済んでいるので何もしない。"""
        if self.engine is not None:
            try:
                self.engine.new_game(isready_each_game=True)
            except usi.EngineError as e:
                log.warning("[w%d] %s (起動し直します)", self.wid, e)
                self.drop()

    def run_chunk(self, recs: np.ndarray, stop) -> ChunkResult | None:
        """チャンクの局面を順に探索する。stop が立ったら途中でやめて None を返す
        (途中で止めたチャンクは書かない。再開したときにやり直す)。"""
        cfg = self.cfg
        out = ChunkResult()
        if cfg.isready_each_chunk:
            self.fresh()
        b = self.board

        def skip(reason: str) -> None:
            out.skips[reason] = out.skips.get(reason, 0) + 1

        # 探索する局面の sfen を先に作っておく (探索の合間に作らなくてよいように)
        todo: list[tuple[int, str]] = []
        sf8 = np.ascontiguousarray(recs["sfen"]).view(np.uint8).reshape(-1, 32)
        plies = recs["ply"].tolist()
        for i in range(len(recs)):
            try:
                b.set_psfen(sf8[i])
            except (RuntimeError, ValueError):
                skip("bad_sfen")
                continue
            if b.is_game_over():
                skip("terminal")
                continue
            if cfg.skip_in_check and b.is_check():
                skip("in_check")
                continue
            toks = b.sfen().split()
            toks[-1] = str(max(1, plies[i]))  # PackedSfen は手数を持たないので PSV の gamePly を使う
            todo.append((i, " ".join(toks)))

        parts: list[bytes] = []
        sent = False  # todo[k] をもう送ってあるか
        for k, (i, sfen) in enumerate(todo):
            if not sent:
                if stop.is_set():
                    return None
                self.begin(sfen)
            sent = False
            try:
                res = self.finish(sfen)
            except usi.EngineTimeout as e:
                log.warning("[w%d] %s", self.wid, e)
                skip("timeout")
                continue
            except usi.EngineError as e:
                if self.consecutive_errors >= cfg.max_consecutive_errors:
                    raise
                log.warning("[w%d] %s (この局面は飛ばします)", self.wid, e)
                skip("error")
                continue
            # 次の局面を先に送ってから、この局面の結果を書く
            if k + 1 < len(todo) and not stop.is_set():
                self.begin(todo[k + 1][1])
                sent = True
            self.record(recs[i], sf8[i], plies[i], res, out, parts, skip)
        out.data = b"".join(parts)
        if self.tree_tmp is not None:
            out.tree = self.collect_tree()
        return out

    def record(self, r: np.void, sfen8: np.ndarray, ply: int, res: usi.GoResult, out: ChunkResult, parts: list[bytes], skip) -> None:
        """探索の結果を PSV の 1 局面にする (書かない局面は skip に理由を数える)。"""
        cfg = self.cfg
        if res.bestmove in ("resign", "win"):
            skip(res.bestmove)
            return
        sfen_bytes = sfen8.tobytes()
        b = self.board
        b.set_psfen(sfen8)  # 盤面は次の局面の準備に使ったので、この局面に戻す
        m = b.move_from_usi(res.bestmove)
        if not m or not b.is_legal(m):
            skip("illegal")
            return
        if res.score is None:
            skip("no_score")
            return
        raw = res.score.to_value(cfg.score_unit)
        value = usi.score_value(res.score, cfg.score_unit, cfg.score_factor)  # --score-rescale で換算した値
        if res.score.kind == "mate":
            if cfg.skip_mate_scores:
                skip("mate")
                return
            out.mates += 1
        else:
            if cfg.max_abs_score is not None and abs(value) > cfg.max_abs_score:
                skip("max_abs")
                return
            out.pairs.append((int(r["score"]), raw))  # 静的評価との比較は換算前の値で
        result = 0
        if cfg.keep_result:
            result = int(r["result"])  # 入力の勝敗のまま (kifu_convert.py で変換した対局など)
        elif cfg.result_scale is not None:
            # 局面と --seed だけで決まる乱数 (--workers の数や再開によらず同じ勝敗になる)
            key = hashlib.blake2b(sfen_bytes + cfg.seed.to_bytes(8, "little", signed=True), digest_size=8)
            result = usi.sample_result(value, cfg.result_scale, random.Random(int.from_bytes(key.digest())))
        m16 = cshogi.move16_to_psv(cshogi.move16(m))
        parts.append(PSV_STRUCT.pack(sfen_bytes, value, m16, min(ply, 0xFFFF), result, 0))
        out.written += 1


# 探索の子プロセス (エンジン 1 つにつき 1 つ。Python の GIL を取り合わないように別プロセスにする)
_PROC_WORKER: Worker | None = None
_PROC_STOP = None


def engine_log_path(path: Path, wid: int) -> Path:
    """--engine-log のファイル名に子プロセスの番号を付ける (engine.log → engine.w0.log)。"""
    return path.with_name(f"{path.stem}.w{wid}{path.suffix}")


def _proc_init(cfg: argparse.Namespace, stop, counter, level: int) -> None:
    global _PROC_WORKER, _PROC_STOP
    # Ctrl+C は親プロセスだけが受けて stop を立てる (子はチャンクの区切りで止まる)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    with counter.get_lock():
        wid = counter.value
        counter.value += 1
    io_log = None
    if cfg.engine_log:
        io_log = open(engine_log_path(cfg.engine_log, wid), "w", encoding="utf-8")
    _PROC_WORKER = Worker(cfg, wid, io_log)
    _PROC_STOP = stop
    # 子プロセスが終わるときにエンジンも終了させる (atexit は子プロセスでは呼ばれない)
    mp_util.Finalize(_PROC_WORKER, _proc_exit, args=(_PROC_WORKER, io_log), exitpriority=10)
    # 親プロセスがタスクマネージャーなどで強制終了されたら、子プロセスも終わる (残り続けないように)
    threading.Thread(target=_watch_parent, args=(_PROC_WORKER,), name="parent-watch", daemon=True).start()


def _watch_parent(w: Worker) -> None:
    parent = multiprocessing.parent_process()
    if parent is None:
        return
    parent.join()
    e = w.engine
    if e is not None:
        try:
            e.proc.kill()
        except OSError:
            pass
    os._exit(1)


def _proc_exit(w: Worker, io_log: IO[str] | None) -> None:
    try:
        w.quit()
    finally:
        if io_log:
            io_log.close()
        if w.tree_tmp is not None:  # 残っているのは書き出さなかった (途中で止めた) チャンクの分
            try:
                w.tree_tmp.unlink(missing_ok=True)
            except OSError:
                pass


def _proc_run(recs: np.ndarray) -> ChunkResult | None:
    assert _PROC_WORKER is not None
    return _PROC_WORKER.run_chunk(recs, _PROC_STOP)


def kill_pool(pool: ProcessPoolExecutor) -> None:
    """2 回目の Ctrl+C: 子プロセスを止める (エンジンは標準入力が閉じて終了する)。"""
    for p in list(getattr(pool, "_processes", {}).values()):
        try:
            p.terminate()
        except (OSError, AttributeError):
            pass


# ---------------------------------------------------------------------------
# 探索木の局面 (--option SearchTreeSampleFile=tree.psv)
# ---------------------------------------------------------------------------
# エンジンはそれぞれ自分だけの一時ファイル (tree.psv.w00.tmp …) に書き、ワーカーがチャンクの探索を終えるたびに
# それを読んで親プロセスに渡す。親プロセスは探索結果と同じくチャンクの順に tree.psv へ書き、進み具合のファイルに
# tree.psv の大きさを記録する。再開するときは記録した大きさまで切り詰めるので、同じチャンクの分が二重に入らない。


def tree_tmp_path(tree: Path, wid: int) -> Path:
    """エンジン wid が探索木の局面を書く一時ファイル。"""
    return tree.with_name(f"{tree.name}.w{wid:02d}.tmp")


def tree_info_path(output: Path) -> Path:
    """最後まで終わった探索で書いた探索木の局面の位置 (--restart で前回の分を消すために残す)。"""
    return output.with_name(output.name + ".tree.json")


def setup_tree(cfg: argparse.Namespace, opts: list[tuple[str, str]], names: set[str]) -> None:
    """SearchTreeSampleFile の指定を確かめ、cfg.tree_out (書き出す PSV) を決める。names はエンジンの USI オプション。"""
    cfg.tree_out = None
    d = dict(opts)
    value = d.get(usi.SAMPLE_FILE_OPT, "")
    used = [k for k in (usi.SAMPLE_RATE_OPT, usi.SAMPLE_MODE_OPT, usi.SAMPLE_PER_SEARCH_OPT,
                        *(name for name, _ in usi.SAMPLE_LEAF_OPTS)) if k in d]
    if not value:
        if used:
            log.warning("%s がないので、%s は使われません (探索木の局面は書き出しません)",
                        usi.SAMPLE_FILE_OPT, " / ".join(used))
        return
    tree = Path(value).resolve()  # 相対パスは本スクリプトを実行したフォルダから見た位置 (エンジンのフォルダではない)
    if not tree.parent.is_dir():
        raise SystemExit(f"{usi.SAMPLE_FILE_OPT} のフォルダがありません: {tree.parent}")
    if tree == cfg.output.resolve() or tree in {p.resolve() for p in cfg.inputs}:
        raise SystemExit(f"{usi.SAMPLE_FILE_OPT} に --output や入力と同じファイルは指定できません: {tree}")
    rate = d.get(usi.SAMPLE_RATE_OPT, "0")
    try:
        rate_ok = 0.0 < float(rate) <= 1.0
    except ValueError:
        rate_ok = False
    if not rate_ok:
        log.warning("%s が %r なので、探索木の局面は集まりません (0 より大きく 1 以下を指定してください)",
                    usi.SAMPLE_RATE_OPT, rate)
    mode = usi.check_sample_values(d)
    if mode == "DepthLeaf" and cfg.depth is None:
        log.warning("%s=DepthLeaf は go depth の探索でしか局面を書き出さないので、--nodes / --movetime では "
                    "何も集まりません (--depth を使ってください)", usi.SAMPLE_MODE_OPT)
    elif mode != "DepthLeaf" and any(name in d for name, _ in usi.SAMPLE_LEAF_OPTS):
        log.warning("%s が Random なので、%s は使われません", usi.SAMPLE_MODE_OPT,
                    " / ".join(name for name, _ in usi.SAMPLE_LEAF_OPTS if name in d))
    if usi.SAMPLE_SEED_OPT not in names:
        raise SystemExit(f"{cfg.engine} は、集めた局面を bestmove を返した後に書く古い版なので使えません "
                         f"(USI オプション {usi.SAMPLE_SEED_OPT} がありません)。追加パッチ YaneuraOu-masterX-SearchTreeSample の "
                         "tree_leaf_sampler.h がある版 (と、使うなら同じ日の YaneuraOu-masterX-extra) を当てて ENABLE_SEARCH_TREE_SAMPLING 付きでビルドし直してください")
    cfg.tree_out = tree
    opts_desc = ", ".join(f"{k}={d[k]}" for k in used)
    log.info("探索木の局面: %s に書き出します (%s。エンジンごとの一時ファイル %s を使います)",
             tree, opts_desc or f"{usi.SAMPLE_RATE_OPT}=0", tree_tmp_path(tree, 0).name.replace(".w00.", ".w*."))


def tree_writer_path(tree: Path) -> Path:
    """tree.psv に書いている (まだ終わっていない) 探索の記録。"""
    return tree.with_name(tree.name + ".writer.json")


def claim_tree(cfg: argparse.Namespace) -> None:
    """tree.psv を、この探索が使うと記録する。途中のまま残っている別の探索が使っていれば止める。"""
    if cfg.tree_out is None:
        return
    path = tree_writer_path(cfg.tree_out)
    output = cfg.output.resolve()
    if path.exists():
        try:
            other = Path(json.loads(path.read_text(encoding="utf-8"))["output"])
        except (OSError, ValueError, KeyError, TypeError):
            other = None
        # 進み具合のファイルがなければ、その探索は取りやめたもの (残っている記録は使わない)
        if other is not None and other != output and progress_path(other).exists():
            raise SystemExit(f"{cfg.tree_out} は、途中のまま残っている別の探索 (--output {other}) が使っています。"
                             "その探索を最後まで終わらせるか、別の名前を指定してください "
                             f"(その探索をもう続けないなら、{progress_path(other)} を消してください)")
    save_json(path, {"output": str(output)})


def release_tree(tree: Path, output: Path) -> None:
    """tree.psv を使い終えた (この探索の記録なら消す)。"""
    path = tree_writer_path(tree)
    try:
        if Path(json.loads(path.read_text(encoding="utf-8"))["output"]) == output.resolve():
            path.unlink()
    except (OSError, ValueError, KeyError, TypeError):
        pass


def undo_tree(output: Path, prog_path: Path) -> None:
    """--restart: 前回この出力の探索で書いた探索木の局面を消す (前回始めたときの大きさまで tree.psv を切り詰める)。"""
    info = None
    from_progress = False
    try:
        if prog_path.exists():
            info = json.loads(prog_path.read_text(encoding="utf-8")).get("tree")
            from_progress = info is not None
        if info is None and tree_info_path(output).exists():
            info = json.loads(tree_info_path(output).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        log.warning("前回の探索木の局面の記録を読めないので、前回の分は消しません: %s", e)
        return
    tree_info_path(output).unlink(missing_ok=True)
    if not info:
        return
    path, base, end = Path(info["path"]), int(info["base"]), int(info["bytes"])
    release_tree(path, output)
    if not path.exists():
        return
    size = path.stat().st_size
    if size == base:
        return
    if size < base:
        log.warning("%s が前回の探索を始めたときより短くなっているので、そのままにします", path)
    elif from_progress or size == end:
        # 途中で止めた探索なら、記録した位置より後ろも前回の探索の分 (記録する前に止まったチャンク)
        with open(path, "r+b") as f:
            f.truncate(base)
        print(f"--restart: 前回の探索で {path} に書いた探索木の局面 {(size - base) // RECORD:,} 局面を消しました")
    else:
        log.warning("%s は前回の探索の後に追記されているので、前回の分 (%d〜%d バイト) は消しません",
                    path, base, end)


# ---------------------------------------------------------------------------
# 進み具合 (再開用)
# ---------------------------------------------------------------------------


SETTING_NAMES = {"go": "思考量", "engine": "エンジン", "options": "USI オプション", "write": "書き出しの設定",
                 "isready_each_chunk": "--isready-each-chunk"}


def progress_path(output: Path) -> Path:
    return output.with_name(output.name + ".progress.json")


def merge_stats(stats: dict, res: ChunkResult) -> None:
    stats["written"] += res.written
    stats["mates"] += res.mates
    for k, v in res.skips.items():
        stats["skips"][k] = stats["skips"].get(k, 0) + v
    if res.pairs:
        a = np.array(res.pairs, dtype=np.float64)
        x, y = a[:, 0], a[:, 1]
        c = stats["corr"]
        c["n"] += len(a)
        for name, v in (("sx", x), ("sy", y), ("sxx", x * x), ("syy", y * y), ("sxy", x * y), ("sad", np.abs(y - x))):
            c[name] += float(v.sum())
        c["sign"] += int(np.sum(np.sign(x) == np.sign(y)))


def new_stats() -> dict:
    return {"written": 0, "mates": 0, "skips": {},
            "corr": {"n": 0, "sx": 0.0, "sy": 0.0, "sxx": 0.0, "syy": 0.0, "sxy": 0.0, "sad": 0.0, "sign": 0}}


def print_stats(stats: dict, searched: int, unit: str) -> None:
    print(f"探索した局面 {searched:,} / 書き出した局面 {stats['written']:,} (うち詰みの評価値 {stats['mates']:,})")
    for k, v in sorted(stats["skips"].items(), key=lambda kv: -kv[1]):
        print(f"  書き出さなかった: {SKIP_REASONS.get(k, k)} {v:,}")
    c = stats["corr"]
    n = c["n"]
    if n >= 2:
        mx, my = c["sx"] / n, c["sy"] / n
        vx, vy = c["sxx"] / n - mx * mx, c["syy"] / n - my * my
        r = (c["sxy"] / n - mx * my) / math.sqrt(vx * vy) if vx > 0 and vy > 0 else float("nan")
        note = " (探索の評価値は cp。静的評価は内部の値のまま比べています)" if unit == "cp" else ""
        print(f"静的評価と探索の評価値 (詰み以外 {n:,} 局面): 相関 {r:.3f}  平均の差の絶対値 {c['sad'] / n:.1f}  "
              f"符号の一致 {c['sign'] / n:.1%}{note}")


# ---------------------------------------------------------------------------
# 本体
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="ENABLE_SEARCH_TREE_SAMPLING の PSV を解析し、探索し直した評価値と最善手を入れて書き出す",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("inputs", type=Path, nargs="+",
                   help="SearchTreeSampleFile の PSV (いくつでも。tree.w*.psv のようなワイルドカードも使える)")
    p.add_argument("--output", type=Path, help="出力 PSV")
    p.add_argument("--analyze-only", action="store_true", help="解析だけして終わる")
    p.add_argument("--check-sample", type=int, default=20000, metavar="N",
                   help="解析で王手などを調べる局面数 (0 で全局面)")
    p.add_argument("--memory-mib", type=int, default=1024, metavar="MIB",
                   help="重複を調べるとき、メモリの中でまとめて扱うハッシュの上限 (1 レコード 16 バイト。並べ替えに"
                        "この 2〜3 倍のメモリを使う)。超えたら一時ファイル (合わせて 16 バイト × レコード数) に分けて調べる")
    p.add_argument("--tmp-dir", type=Path, default=None,
                   help="重複を調べる一時ファイルの置き場 (既定: --output のフォルダ。なければ 1 つ目の入力のフォルダ)")
    p.add_argument("--no-disk-check", action="store_true",
                   help="重複を調べる一時ファイルの分のディスクの空きを確かめない (圧縮したドライブなど、足りると分かっているとき)")
    eng = p.add_argument_group("エンジン")
    eng.add_argument("--engine", type=Path, help="やねうら王の実行ファイル")
    eng.add_argument("--engine-cwd", type=Path, default=None, help="エンジンの作業フォルダ (既定: 実行ファイルのフォルダ)")
    eng.add_argument("--option", action="append", default=[], metavar="NAME=VALUE",
                     help="USI オプション (何回でも)。例 --option EvalDir=eval --option USI_Hash=256。"
                          "--option SearchTreeSampleFile=tree.psv で、探索し直す探索の木の局面を tree.psv に書き出す "
                          "(ENABLE_SEARCH_TREE_SAMPLING 付きのやねうら王。「探索木の局面の書き出し」の節を参照)")
    eng.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                     help="エンジンの数 (それぞれ Threads=1 で探索する。エンジン 1 つにつき Python の子プロセスを 1 つ使う)")
    g = eng.add_mutually_exclusive_group()
    g.add_argument("--nodes", type=int, metavar="N", help="1 局面あたりの探索ノード数 (go nodes N)")
    g.add_argument("--depth", type=int, metavar="D", help="1 局面あたりの探索深さ (go depth D)")
    g.add_argument("--movetime", type=int, metavar="MS", help="1 局面あたりの思考時間 ミリ秒 (go movetime MS)")
    eng.add_argument("--go-timeout", type=float, default=None, metavar="SEC",
                     help="1 局面の探索がこの秒数で終わらなければエンジンを止めて飛ばす")
    eng.add_argument("--max-consecutive-errors", type=int, default=10, metavar="N",
                     help="1 つのエンジンが続けてこの回数異常終了したら全体を止める")
    eng.add_argument("--isready-each-chunk", action=argparse.BooleanOptionalAction, default=True,
                     help=f"{CHUNK} 局面ごとに isready で置換表と探索の履歴を消す (エンジンの数や再開によらず同じ結果になる)")
    eng.add_argument("--prefer-exact", action=argparse.BooleanOptionalAction, default=True,
                     help="評価値は bound の付かない最後の info を優先する (yo_selfplay_psv.py と同じ)")
    eng.add_argument("--priority", choices=["normal", "below-normal", "idle"], default="normal",
                     help="CPU の優先度 (below-normal にすると、実行中に PC で他の作業をしても重くなりにくい)")
    eng.add_argument("--engine-log", type=Path, default=None, help="USI 通信ログ (デバッグ用)。エンジンごとに別のファイルになる (engine.log → engine.w0.log, engine.w1.log, …)")
    s = p.add_argument_group("選別")
    s.add_argument("--dedup", action=argparse.BooleanOptionalAction, default=True,
                   help="同じ局面は 1 回だけ探索する (最初に出てきたレコードを残す)")
    s.add_argument("--min-ply", type=int, default=1, help="gamePly がこれ未満の局面は使わない")
    s.add_argument("--max-ply", type=int, default=None, help="gamePly がこれを超える局面は使わない")
    s.add_argument("--max-static", type=int, default=None, metavar="V",
                   help="静的評価の絶対値がこれを超える局面は使わない (勝負のついた局面を探索しないため)")
    s.add_argument("--sample-rate", type=float, default=1.0, metavar="R", help="この割合だけ使う (0〜1)")
    s.add_argument("--max-positions", type=int, default=None, metavar="N", help="多すぎたら N 局面をランダムに選ぶ")
    s.add_argument("--seed", type=int, default=1, help="--sample-rate / --max-positions / 解析の抜き出しの乱数の種")
    s.add_argument("--skip-in-check", action="store_true", help="王手されている局面を書き出さない")
    o = p.add_argument_group("書き出し")
    o.add_argument("--score-unit", choices=["internal", "cp"], default="internal",
                   help="評価値の単位 (yo_selfplay_psv.py と同じ。internal: やねうら王内部の値)")
    o.add_argument("--skip-mate-scores", action="store_true", help="詰みの評価値の局面を書き出さない")
    o.add_argument("--max-abs-score", type=int, default=None, metavar="V",
                   help="探索の評価値の絶対値がこれを超える局面は書き出さない (詰みの評価値は --skip-mate-scores で)。"
                        "--score-rescale を使うときは換算後の値で比べる")
    o.add_argument("--score-rescale", type=usi.parse_rescale, default=None, metavar="S:S2",
                   help="探索の評価値を、勝率の係数 S の尺度から S2 の尺度に換算して書き出す (評価値 × S2 / S。"
                        "詰みと優等局面 / 劣等局面の値はそのまま)。yo_selfplay_psv.py の --score-rescale と同じ値にする")
    o.add_argument("--keep-result", action="store_true",
                   help="game_result を入力のまま書く (kifu_convert.py で変換した対局の PSV など、本当の勝敗が入った入力用。"
                        "同じ局面の勝敗を全部残すには --no-dedup も付ける)")
    o.add_argument("--result-scale", type=float, default=None, metavar="S",
                   help="game_result を、勝率 1 / (1 + exp(-評価値 / S)) で引いた勝ち (1) / 負け (-1) にする "
                        "(詰みは符号で決める)。S は学習の wrm_target_scaling (--score-rescale 後の単位)。"
                        "省略時は 0 (引き分け)")
    o.add_argument("--restart", "--force", dest="restart", action="store_true",
                   help="途中までの結果を捨てて最初からやり直す / 出力ファイルがすでにあれば上書きする")
    o.add_argument("--allow-changed-settings", action="store_true",
                   help="再開するときに、エンジン・思考量・USI オプション・書き出しの設定が前回と違っても続ける "
                        "(1 つのファイルに、違う設定の評価値が混ざる)")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def check_args(cfg: argparse.Namespace) -> None:
    """引数を確かめ、エンジンの設定 (engine_opts・go_args など) を決める。"""
    if cfg.output is None or cfg.engine is None:
        raise SystemExit("--output と --engine を指定してください (解析だけなら --analyze-only)")
    if cshogi is None:
        raise SystemExit("cshogi が見つかりません (局面の読み込みと指し手の変換に使います)")
    if cfg.nodes is None and cfg.depth is None and cfg.movetime is None:
        raise SystemExit("探索の量を --nodes / --depth / --movetime のどれかで指定してください")
    if cfg.depth is not None and cfg.depth < 1:
        # やねうら王の "go depth 0" は「深さの指定なし」なので、--go-timeout まで読み続けてしまう
        raise SystemExit("--depth は 1 以上を指定してください (やねうら王では depth 0 は深さの指定なしになります)")
    if cfg.nodes is not None and cfg.nodes < 1:
        raise SystemExit("--nodes は 1 以上を指定してください")
    if cfg.workers < 1:
        raise SystemExit("--workers は 1 以上を指定してください")
    if not 0.0 < cfg.sample_rate <= 1.0:
        raise SystemExit("--sample-rate は 0 より大きく 1 以下を指定してください")
    if cfg.output.resolve() in {p.resolve() for p in cfg.inputs}:
        raise SystemExit("--output に入力ファイルは指定できません")
    cfg.engine = cfg.engine.resolve()
    if not cfg.engine.exists():
        raise SystemExit(f"エンジンが見つかりません: {cfg.engine}")
    cfg.engine_cwd = (cfg.engine_cwd or cfg.engine.parent).resolve()
    if any(o.split("=", 1)[0].strip() == "Threads" for o in cfg.option):
        raise SystemExit("Threads は 1 に固定です (並列にするなら --workers でエンジンの数を増やしてください)")
    cfg.go_args = usi.go_args(cfg.nodes, cfg.movetime, cfg.depth)
    cfg.score_factor = cfg.score_rescale[1] / cfg.score_rescale[0] if cfg.score_rescale else 1.0
    if cfg.result_scale is not None and not (cfg.result_scale > 0 and math.isfinite(cfg.result_scale)):
        raise SystemExit("--result-scale は正の値を指定してください")
    if cfg.keep_result and cfg.result_scale is not None:
        raise SystemExit("--keep-result と --result-scale は一緒には使えません")
    if cfg.result_scale is None and not cfg.keep_result:
        log.warning("--result-scale がないので、game_result はすべて 0 (引き分け) になります。学習で勝敗を混ぜるなら、"
                    "学習の wrm_target_scaling と同じ値を --result-scale に指定してください")
    # yo_selfplay_psv.py と同じ USI オプションの組み立て (MultiPV=1、定跡なし、など)。
    # Threads は 1。サンプリングの局面は手数が多いこともあるので、引き分けにする手数は既定で無制限 (0)。
    opts = usi.engine_options(cfg.option, threads=1, max_moves=0)
    if not any(k == "USI_Hash" for k, _ in opts):
        opts.append(("USI_Hash", "64"))
    cfg.engine_opts = tuple(opts)
    cfg.priority_flags = usi.set_priority(cfg.priority)
    names = usi.check_engine(cfg.engine, cfg.engine_cwd, usi.parse_options(cfg.option), cfg.priority_flags)
    setup_tree(cfg, opts, names)


def new_state(inp: Inputs, cfg: argparse.Namespace) -> dict:
    """始めたばかりの進み具合。再開のときの照合にも使う。"""
    sel_cfg = {"dedup": cfg.dedup, "min_ply": cfg.min_ply, "max_ply": cfg.max_ply,
               "max_static": cfg.max_static, "sample_rate": cfg.sample_rate,
               "max_positions": cfg.max_positions, "seed": cfg.seed}
    return {
        "version": PROGRESS_VERSION,
        "inputs": inp.signature(),
        "selection": sel_cfg,
        "mode": "block", "block": BLOCK, "counts": None,
        "n_selected": 0, "chunk": CHUNK,
        "go": cfg.go_args, "engine": str(cfg.engine), "options": [list(x) for x in cfg.engine_opts],
        "isready_each_chunk": cfg.isready_each_chunk,
        "write": {"score_unit": cfg.score_unit, "skip_mate_scores": cfg.skip_mate_scores,
                  "max_abs_score": cfg.max_abs_score, "skip_in_check": cfg.skip_in_check,
                  "score_rescale": list(cfg.score_rescale) if cfg.score_rescale else None,
                  "result_scale": cfg.result_scale, "keep_result": cfg.keep_result},
        "done_chunks": 0, "output_bytes": 0, "stats": new_stats(),
        "tree": None,  # 探索木の局面: {"path", "base": 始めたときの大きさ, "bytes": 書き終えた位置, "written": 局面数}
    }


def resume(inp: Inputs, cfg: argparse.Namespace, state: dict, old: dict) -> BlockSelection:
    """前回の進み具合 old と条件が同じか確かめ、続きから始められるように state を直す。"""
    prog_path = progress_path(cfg.output)
    if any(old.get(k) != state[k] for k in ("version", "inputs", "selection", "chunk", "mode", "block")):
        raise SystemExit(f"{prog_path} は別の入力か選別の条件で作られたものです。最初からやり直すなら --force を付けてください")
    changed = [k for k in ("go", "engine", "options", "write", "isready_each_chunk") if old.get(k) != state[k]]
    if changed:
        desc = "\n".join(f"  {SETTING_NAMES[k]}: 前回 {old.get(k)}\n  {' ' * 2 * len(SETTING_NAMES[k])}  今回 {state[k]}" for k in changed)
        if not cfg.allow_changed_settings:
            raise SystemExit(f"前回と設定が違うので止めます (続けると、違う設定の評価値が 1 つのファイルに混ざります)。\n{desc}\n"
                             "前回と同じ設定で実行するか、混ぜてよければ --allow-changed-settings、最初からやり直すなら --force を付けてください")
        log.warning("前回と設定が違いますが、--allow-changed-settings なので続けます\n%s", desc)
    if not cfg.output.exists() or cfg.output.stat().st_size < old["output_bytes"]:
        raise SystemExit(f"{cfg.output} が前回より短くなっています。最初からやり直すなら --force を付けてください")
    first_bits = None
    if cfg.dedup:  # 重複の最初のレコードの表 (前回保存したもの。なければ作り直す)
        path = bitmap_path(cfg.output)
        first_bits = load_bitmap(path, inp.total)
        if first_bits is None:
            print(f"重複の表 ({path.name}) がないので作り直します")
            first_bits = dedup_scan(inp, True, cfg.tmp_dir, cfg.memory_mib, cfg.no_disk_check).first
            assert first_bits is not None
            save_bitmap(path, first_bits)
    counts = np.asarray(old["counts"], dtype=np.int64)
    selection = BlockSelection(inp, cfg, first_bits, counts, allocate(counts, cfg.max_positions, cfg.seed))
    if old["n_selected"] != selection.n:
        raise SystemExit(f"{prog_path} が壊れています。最初からやり直すなら --force を付けてください")
    for k in ("counts", "n_selected", "done_chunks", "output_bytes", "stats"):
        state[k] = old[k]
    print(f"再開: {min(state['done_chunks'] * CHUNK, selection.n):,} / {selection.n:,} 局面まで済み")
    return selection


def select_positions(inp: Inputs, cfg: argparse.Namespace, state: dict) -> BlockSelection:
    """入力を 1 回読んで、重複と分布を表示し、探索する局面を選ぶ。"""
    dd = dedup_scan(inp, True, cfg.tmp_dir, cfg.memory_mib, cfg.no_disk_check) if cfg.dedup else None
    first_bits = dd.first if dd is not None else None
    cr = count_blocks(inp, cfg, first_bits)
    print_analysis(inp, cr.stats, dd, "重複は調べていません (--no-dedup)", cfg.keep_result)
    check_positions(inp, cfg.check_sample, cfg.seed)
    take = allocate(cr.counts, cfg.max_positions, cfg.seed)
    selection = BlockSelection(inp, cfg, first_bits, cr.counts, take)
    info = dict(cr.funnel)
    if selection.n < int(cr.counts.sum()):
        info["after_max"] = selection.n
    names = {"after_dedup": "重複を除いて", "after_ply": "手数で絞って", "after_static": "静的評価で絞って",
             "after_rate": "--sample-rate で", "after_max": "--max-positions で"}
    print("選別: " + "  →  ".join([f"{inp.total:,}"] + [f"{names[k]} {info[k]:,}" for k in names if k in info]))
    if selection.n == 0:
        raise SystemExit("探索する局面がありません")
    state["counts"] = cr.counts.tolist()
    state["n_selected"] = selection.n
    if first_bits is not None:
        save_bitmap(bitmap_path(cfg.output), first_bits)
    return selection


class Search:
    """選んだ局面をチャンクに分けて子プロセスに渡し、結果をチャンクの順に書く。"""

    SAVE_SEC = 10.0
    REPORT_SEC = 60.0

    def __init__(self, inp: Inputs, cfg: argparse.Namespace, selection: BlockSelection, state: dict, old: dict | None) -> None:
        self.inp, self.cfg, self.selection, self.state = inp, cfg, selection, state
        self.prog_path = progress_path(cfg.output)
        self.n_chunks = (selection.n + CHUNK - 1) // CHUNK
        self.out_f = open(cfg.output, "r+b" if state["output_bytes"] else "wb")
        self.out_f.truncate(state["output_bytes"])
        self.out_f.seek(state["output_bytes"])
        self.tree_f = open_tree(cfg, state, old)
        save_json(self.prog_path, state)
        self.start_chunk = state["done_chunks"]
        self.t0 = self.last_save = self.last_report = time.monotonic()

    def write(self, res: ChunkResult) -> None:
        """次のチャンクの結果を書き、数える。途中で失敗したら、書いた分は数えない (再開するときに切り詰める)。"""
        state = self.state
        self.out_f.write(res.data)
        if self.tree_f is not None:
            self.tree_f.write(res.tree)
            state["tree"]["written"] += len(res.tree) // RECORD
            state["tree"]["bytes"] = self.tree_f.tell()
        merge_stats(state["stats"], res)
        state["output_bytes"] = self.out_f.tell()
        state["done_chunks"] += 1

    def save(self) -> None:
        """書いた分をディスクに書き込んでから、進み具合を保存する。"""
        for f in (self.tree_f, self.out_f):
            if f is not None:
                f.flush()
                os.fsync(f.fileno())
        save_json(self.prog_path, self.state)
        self.last_save = time.monotonic()

    def report(self) -> None:
        self.last_report = now = time.monotonic()
        n = self.selection.n
        fin = min(self.state["done_chunks"] * CHUNK, n)
        rate = (fin - self.start_chunk * CHUNK) / max(now - self.t0, 1e-9)
        eta = (n - fin) / rate if rate > 0 else float("inf")
        log.info("%s / %s 局面 (%.1f%%)  %.1f 局面/秒  残り %s  書き出し %s", f"{fin:,}", f"{n:,}",
                 100 * fin / n, rate, fmt_eta(eta), f"{self.state['stats']['written']:,}")

    def run(self) -> BaseException | None:
        """最後まで (か、Ctrl+C かエラーまで) 探索する。エラーで止めたら、その例外を返す。"""
        cfg, state = self.cfg, self.state
        ctx = multiprocessing.get_context("spawn")
        stop = ctx.Event()
        pool = ProcessPoolExecutor(max_workers=cfg.workers, mp_context=ctx, initializer=_proc_init,
                                   initargs=(cfg, stop, ctx.Value("i", 0), logging.getLogger().level))
        pending: dict[int, Future] = {}
        done: dict[int, ChunkResult] = {}
        next_submit = self.start_chunk
        error: BaseException | None = None
        with CtrlC() as ctrl_c:
            try:
                while state["done_chunks"] < self.n_chunks and ctrl_c.count < 2:
                    if ctrl_c.count and not stop.is_set():
                        print("\n中断します (探索中の局面が終わるのを待っています。もう一度 Ctrl+C で強制終了)", flush=True)
                        stop.set()
                    while not stop.is_set() and next_submit < self.n_chunks and len(pending) + len(done) < cfg.workers * 4:
                        gidx = self.selection.get(next_submit * CHUNK, min(self.selection.n, (next_submit + 1) * CHUNK))
                        pending[next_submit] = pool.submit(_proc_run, self.inp.records(gidx))
                        next_submit += 1
                    if not pending:
                        break
                    finished, _ = wait(list(pending.values()), timeout=0.5, return_when=FIRST_COMPLETED)
                    for ci in [ci for ci, f in pending.items() if f in finished]:
                        res = pending.pop(ci).result()  # エンジンの異常終了が続いたときはここで例外になる
                        if res is not None:
                            done[ci] = res
                    while state["done_chunks"] in done:
                        self.write(done.pop(state["done_chunks"]))
                    now = time.monotonic()
                    if now - self.last_save >= self.SAVE_SEC:
                        self.save()
                    if now - self.last_report >= self.REPORT_SEC:
                        self.report()
            except (Exception, SystemExit) as e:  # エンジンの異常終了が続いた、ディスクがいっぱいなど
                error = e
            finally:
                stop.set()
                for f in pending.values():
                    f.cancel()
                # 探索中のチャンクは、次の局面の区切りで終わる (Windows では shutdown の間は Ctrl+C が効かないので、先に待つ)
                while ctrl_c.count < 2 and not all(f.done() for f in pending.values()):
                    wait(list(pending.values()), timeout=0.5)
                if ctrl_c.count >= 2:
                    kill_pool(pool)
                pool.shutdown(wait=ctrl_c.count < 2, cancel_futures=True)
        try:
            self.save()
        except OSError as e:
            error = error or e
        for f in (self.tree_f, self.out_f):
            if f is not None:
                try:
                    f.close()
                except OSError as e:
                    error = error or e
        return error


def main(argv: list[str] | None = None) -> int:
    cfg = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if cfg.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    cfg.inputs = expand_inputs(cfg.inputs)
    inp = open_inputs(cfg.inputs)
    if cfg.memory_mib < 64:
        raise SystemExit("--memory-mib は 64 以上を指定してください")
    if cfg.tmp_dir is None:
        cfg.tmp_dir = (cfg.output.resolve().parent if cfg.output else cfg.inputs[0].resolve().parent)
    if cfg.analyze_only:
        analyze(inp, cfg)
        return 0

    check_args(cfg)
    prog_path = progress_path(cfg.output)
    claim_tree(cfg)
    if cfg.restart:
        undo_tree(cfg.output, prog_path)
        claim_tree(cfg)
        prog_path.unlink(missing_ok=True)
        bitmap_path(cfg.output).unlink(missing_ok=True)
    old = json.loads(prog_path.read_text(encoding="utf-8")) if prog_path.exists() else None
    if old is None and cfg.output.exists() and cfg.output.stat().st_size and not cfg.restart:
        raise SystemExit(f"{cfg.output} がすでにあります。上書きするなら --force を付けてください")
    state = new_state(inp, cfg)
    selection = resume(inp, cfg, state, old) if old is not None else select_positions(inp, cfg, state)
    n_sel = selection.n
    claim_tree(cfg)  # 選んでいる間 (長いことがある) に、別の探索が同じファイルを使い始めていないか
    search = Search(inp, cfg, selection, state, old)
    print(f"探索: {n_sel - state['done_chunks'] * CHUNK:,} 局面 / エンジン {cfg.workers} 個 / go {cfg.go_args}")
    error = search.run()

    searched = min(state["done_chunks"] * CHUNK, n_sel)
    print_stats(state["stats"], searched, cfg.score_unit)
    if search.tree_f is not None:
        t = state["tree"]
        print(f"探索木の局面: {t['written']:,} 局面 → {t['path']} (ファイル全体 {t['bytes'] // RECORD:,} 局面)")
    if error is not None or state["done_chunks"] < search.n_chunks:
        if error is not None:
            log.error("止めました: %s", error if str(error) else repr(error))
        print(f"続きから再開するには同じコマンドをもう一度実行してください ({searched:,} / {n_sel:,} 局面まで済み)")
        return 1
    if state["tree"] is not None:  # --restart で、この探索で書いた探索木の局面を消せるように残す
        save_json(tree_info_path(cfg.output), state["tree"])
        release_tree(Path(state["tree"]["path"]), cfg.output)
    prog_path.unlink()
    bitmap_path(cfg.output).unlink(missing_ok=True)
    print(f"完了: {cfg.output} ({state['output_bytes'] // RECORD:,} 局面, {time.monotonic() - search.t0:.0f} 秒)")
    return 0


def open_tree(cfg: argparse.Namespace, state: dict, old: dict | None) -> IO[bytes] | None:
    """探索木の局面の出力 (tree.psv) を開き、再開なら前回書き終えた位置まで切り詰める (state["tree"] を決める)。"""
    old_tree = old.get("tree") if old else None
    if cfg.tree_out is None:
        if old_tree:
            log.warning("前回は探索木の局面を %s に書き出していましたが、今回は %s の指定がないので書き出しません",
                        old_tree["path"], usi.SAMPLE_FILE_OPT)
            state["tree"] = old_tree  # --restart で前回の分を消せるように残す
        return None
    path = cfg.tree_out
    size = path.stat().st_size if path.exists() else 0
    if old_tree and Path(old_tree["path"]) == path:
        if size < old_tree["bytes"]:
            raise SystemExit(f"{path} が前回より短くなっています。最初からやり直すなら --force を付けてください")
        if size > old_tree["bytes"]:
            print(f"{path} の末尾 {(size - old_tree['bytes']) // RECORD:,} 局面は、前回書き出す前に止まったチャンクの分なので消します")
        state["tree"] = dict(old_tree)
    else:
        if old_tree:
            log.warning("前回の探索木の局面の出力 (%s) と違うファイルに書き出します。前回の分はそのまま残ります",
                        old_tree["path"])
            release_tree(Path(old_tree["path"]), cfg.output)
        if size % RECORD:
            log.warning("%s の末尾 %d バイトが途中で切れたレコードなので切り詰めます", path, size % RECORD)
            size -= size % RECORD
        if size:
            print(f"{path} にはすでに {size // RECORD:,} 局面あります。その後ろに追記します")
        state["tree"] = {"path": str(path), "base": size, "bytes": size, "written": 0}
    f = open(path, "r+b" if path.exists() else "wb")
    f.truncate(state["tree"]["bytes"])
    f.seek(state["tree"]["bytes"])
    return f


def fmt_eta(sec: float) -> str:
    if not math.isfinite(sec):
        return "?"
    h, rem = divmod(int(sec), 3600)
    return f"{h}時間{rem // 60:02d}分" if h else f"{rem // 60}分{rem % 60:02d}秒"


if __name__ == "__main__":
    sys.exit(main())
