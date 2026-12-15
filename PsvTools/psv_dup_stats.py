#!/usr/bin/env python3
"""PSV の同一局面 (PackedSfen 一致) を数え、重複の多い局面の一覧を出す。

出力
  --out FILE.tsv        回数の多い順の一覧 (タブ区切り。Excel などで開ける)
                        count / 勝ち・引き分け・負け (手番側から見た数) / 勝率 / 平均評価値 /
                        勝率から求めた評価値 (SCALE × log(p / (1 − p))) / 勝率の 95% 区間 / 最小手数 / sfen
  --startpos-out FILE   yo_selfplay_psv.py の --startpos-file にそのまま渡せる局面ファイル ("sfen ..." の行)

  --estimate-prior      psv_shuffle.py の --dedup-result-prior K に向いた値を推定して表示する
                        (交差検証とモーメント法。重複除去する前の PSV にかける。--scale は --dedup-scale と同じ値)

どの局面を出すかは --min-count (この回数以上) と --top (多い順に何局面まで) で決める。
勝ち・負けは PSV の game_result (手番側視点) をそのまま数えるので、yo_selfplay_psv.py で
これらの局面から対局させた PSV にもう一度かければ、その局面からの実際の勝率が分かる。

メモリに収まらない大きさでも扱えるよう、psv_shuffle.py と同じく局面のハッシュで
一時ファイル (バケット) に振り分けてからバケットごとに数える (同じ局面は必ず同じバケットに入る)。
入力は *.psv のようなワイルドカードでも指定できる。生成中のファイルの書きかけの末尾は無視する。

大きな入力 (数十億局面): 一時ファイルは同時に 900 個まで。それより多く要るときや、同じ局面がとても多くて
予定の 1.5 倍を超えたバケットは、別のハッシュでさらに小分けにしてから数える (psv_shuffle.py と同じ)。
--top 0 のときは、一覧に残す局面を --max-rows (既定 1,000 万) までにする (超えたら回数の多い順に残す)。
(小分けにしたときは --estimate-prior の「記録を半分に分ける乱数」の引き方が変わるので、推定値が誤差の範囲で変わる)

速さ: 同一局面のまとめは psv_shuffle.py と同じく 64 bit のハッシュで 1 回並べ替える方法にした
(以前は np.unique で 32 バイトのキーを並べ替えていた。1,000 万局面で全体が約 2 倍速く、メモリは約半分。結果は同じ)。

必要なもの: Python 3.15 (3.10 以降なら動く), ``pip install numpy cshogi`` (cshogi は sfen への変換に使う)
"""

from __future__ import annotations

import argparse
import glob
import heapq
import logging
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

import numpy as np

log = logging.getLogger("psv_dup_stats")

RECORD = 40
SFEN_BYTES = 32
VALUE_MATE_IN_MAX_PLY = 32000 - 246
MEM_FACTOR = 6  # 1 回に数える局面の大きさに対するピークメモリの倍率 (psv_shuffle.py の重複除去と同じ見積もり)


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
    """--input-list のテキストファイルから PSV のパスを読む。

    1 行に 1 つ。空行と # で始まる行は飛ばし、前後の空白と "…" の引用符は取る。ワイルドカードも書ける。
    相対パスはリストファイルのあるフォルダから見た位置。文字コードは UTF-8 (BOM 付きも可) で読み、
    読めなければ cp932 (Windows のコマンドプロンプトで dir /b /s *.psv > list.txt としたときの文字コード)。
    """
    if not path.is_file():
        raise SystemExit(f"--input-list のファイルが見つかりません: {path}")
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
    """コマンドラインのパスと --input-list のパスをまとめる。

    ワイルドカードを展開し、同じファイルが 2 回以上あれば 1 回にし (2 回読むと同じ局面が重複するため)、
    見つからないファイルはまとめて報告する。
    """
    raw = list(paths)
    for lst in lists or []:
        raw += read_input_list(lst)
    if not raw:
        raise SystemExit("入力の PSV ファイルを指定してください (ファイル名を並べるか --input-list でリストを渡す)")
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


def record_words(arr: np.ndarray) -> np.ndarray:
    """(n, 40) uint8 のレコードを (n, 5) の uint64 として見る (連続ならコピーなし)。先頭 4 列が PackedSfen。"""
    return np.ascontiguousarray(arr).view("<u8")


def sfen_hash(chunk: np.ndarray, seed: int = 0) -> np.ndarray:
    """PackedSfen 32 bytes から 64bit ハッシュを作る (バケット振り分け用。seed が 0 なら値は以前の版と同じ)。"""
    words = record_words(chunk)
    with np.errstate(over="ignore"):
        h = np.full(len(chunk), np.uint64(0x9E3779B97F4A7C15) ^ np.uint64(seed & 0xFFFFFFFFFFFFFFFF))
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


_GROUP_K = (np.uint64(0x9E3779B97F4A7C15), np.uint64(0xC2B2AE3D27D4EB4F),
            np.uint64(0x165667B19E3779F9), np.uint64(0xD6E8FEB86659FD93))
VERIFY_CHUNK = 1 << 18  # ハッシュの衝突を確かめるときに 1 回に比べる局面数 (一時配列は 2 × 10 MiB)


def group_hash(words: np.ndarray) -> np.ndarray:
    """同一局面をまとめるときに並べ替えに使うハッシュ (PackedSfen の 4 語の積和。psv_shuffle.py と同じ)。"""
    with np.errstate(over="ignore"):
        h = words[:, 0] * _GROUP_K[0]
        t = np.empty_like(h)
        for j in range(1, 4):
            np.multiply(words[:, j], _GROUP_K[j], out=t)
            h += t
    return h


def group_records(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """PackedSfen が同じレコードをまとめる (psv_shuffle.py と同じ方法)。

    戻り値 (first, inv): first は局面ごとの最初のレコードの番号 (最初に現れた順)、inv はレコードごとの局面の番号。
    以前は np.unique で 32 バイトのキーを並べ替えていた (キーを何度もコピーするので遅く、メモリも多く使う)。
    64 bit のハッシュで 1 回だけ並べ替え、同じハッシュのレコードが 32 バイトとも一致するかを確かめる
    (一致しなければ、ハッシュの衝突なので 32 バイトのキーで並べ替え直す)。
    """
    n = len(arr)
    words = record_words(arr)
    h = group_hash(words)
    order = np.argsort(h, kind="stable")
    hs = h[order]
    del h
    new = np.empty(n, dtype=bool)
    new[0] = True
    np.not_equal(hs[1:], hs[:-1], out=new[1:])
    del hs
    collided = False
    starts = np.flatnonzero(new)
    gid = np.cumsum(new, dtype=np.int32)
    gid -= 1
    first_sorted = order[starts]
    for a in range(0, n, VERIFY_CHUNK):
        b = min(n, a + VERIFY_CHUNK)
        if not np.array_equal(np.take(words, order[a:b], axis=0)[:, :4],
                              np.take(words, first_sorted[gid[a:b]], axis=0)[:, :4]):
            collided = True
            break
    if collided:
        log.info("ハッシュの衝突があったので、この %d 局面は 32 バイトのキーで並べ替えます", n)
        order = np.lexsort((words[:, 3], words[:, 2], words[:, 1], words[:, 0]))
        new[:] = False
        new[0] = True
        for j in range(4):
            col = words[order, j]
            new[1:] |= col[1:] != col[:-1]
            del col
        first_sorted = order[new]
        gid = np.cumsum(new, dtype=np.int32)
        gid -= 1
    del new, starts
    by_first = np.argsort(first_sorted)  # 値はすべて異なる
    renum = np.empty(len(first_sorted), dtype=np.int32)
    renum[by_first] = np.arange(len(first_sorted), dtype=np.int32)
    first = first_sorted[by_first]
    del by_first, first_sorted
    inv = np.empty(n, dtype=np.int32)
    inv[order] = renum[gid]
    return first, inv


K_GRID = (0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, math.inf)
PRIOR_BANDS = ((2, 9), (10, 99), (100, 999), (1000, None))  # 重複回数の帯


class PriorEstimator:
    """psv_shuffle.py の --dedup-result-prior K に向いた値を、重複局面の勝敗から推定する。

    psv_shuffle は重複局面の勝率を p = (勝ち + 0.5 × 引き分け + K × e) / (回数 + K) とする
    (e は評価値から求めた勝率)。これは「評価値を K 局分の対局結果とみなす」ベイズの縮小推定で、
    K が大きすぎると評価値の誤りが残り、小さすぎると少ない対局の偶然に振り回される。

    推定方法は 2 つ:
      交差検証  重複したレコードを無作為に半分ずつ A / B に分け、A の勝敗と評価値から K ごとに p を作り、
                B の実際の勝敗をどれだけ当てられるか (交差エントロピー) で比べる。いちばん当たる K が最適
      モーメント法  局面ごとの (実際の勝率 − e)² から、対局数が有限なための揺らぎを引いて
                「評価値の誤差の分散 τ²」を求め、K ≈ (1 局の勝敗の分散) / τ² とする
    詰みスコアを含む局面は psv_shuffle が詰みを優先して K を使わないので、推定から外す。
    e は評価値を勝率に直して平均したもの (psv_shuffle の trimmed の上下除外はしない近似)。
    """

    def __init__(self, scale: float, seed: int) -> None:
        self.scale = scale
        self.rng = np.random.default_rng(seed)
        nb = len(PRIOR_BANDS)
        self.loss = np.zeros((nb, len(K_GRID)))
        self.games = np.zeros(nb)
        self.groups = np.zeros(nb, dtype=np.int64)
        self.dev = np.zeros(nb)
        self.noise = np.zeros(nb)
        self.var = np.zeros(nb)
        self.skipped_mate = 0

    def add(self, arr: np.ndarray, inv: np.ndarray, counts: np.ndarray) -> None:
        dup = counts >= 2
        if not dup.any():
            return
        n_groups = len(counts)
        scores = np.ascontiguousarray(arr[:, 32:34]).view("<i2").ravel().astype(np.float64)
        normal = np.abs(scores) < VALUE_MATE_IN_MAX_PLY
        x = (arr[:, 38].view(np.int8).astype(np.float64) + 1.0) / 2.0  # 勝ち 1 / 引き分け 0.5 / 負け 0
        has_mate = np.bincount(inv, weights=~normal, minlength=n_groups) > 0
        n_normal = np.bincount(inv, weights=normal, minlength=n_groups)
        wr = np.where(normal, 1.0 / (1.0 + np.exp(-np.clip(scores, -32000, 32000) / self.scale)), 0.0)
        e = np.bincount(inv, weights=wr, minlength=n_groups) / np.maximum(n_normal, 1)
        use = dup & ~has_mate & (n_normal > 0)
        self.skipped_mate += int(np.count_nonzero(dup & has_mate))

        n = counts.astype(np.float64)
        sx = np.bincount(inv, weights=x, minlength=n_groups)
        sx2 = np.bincount(inv, weights=x * x, minlength=n_groups)
        half = self.rng.random(len(arr)) < 0.5
        n_a = np.bincount(inv, weights=half, minlength=n_groups)
        s_a = np.bincount(inv, weights=x * half, minlength=n_groups)
        n_b, s_b = n - n_a, sx - s_a
        with np.errstate(invalid="ignore", divide="ignore"):
            p_hat = sx / n
            s2 = np.maximum(sx2 - n * p_hat * p_hat, 0.0) / (n - 1)  # 1 局の勝敗の分散 (不偏)
        band = np.searchsorted(np.array([10, 100, 1000]), counts, side="right")
        cv = use & (n_a > 0) & (n_b > 0)
        for b in range(len(PRIOR_BANDS)):
            m = use & (band == b)
            if m.any():
                self.groups[b] += int(np.count_nonzero(m))
                self.dev[b] += float(np.sum((p_hat[m] - e[m]) ** 2))
                self.noise[b] += float(np.sum(s2[m] / n[m]))
                self.var[b] += float(np.sum(s2[m]))
            m = cv & (band == b)
            if not m.any():
                continue
            ea, na, sa, nb_, sb = e[m], n_a[m], s_a[m], n_b[m], s_b[m]
            self.games[b] += float(nb_.sum())
            for k, kk in enumerate(K_GRID):
                p = ea if math.isinf(kk) else (sa + kk * ea) / (na + kk)
                p = np.clip(p, 1e-4, 1 - 1e-4)
                self.loss[b, k] += float(-np.sum(sb * np.log(p) + (nb_ - sb) * np.log(1 - p)))

    def report(self) -> None:
        names = ["2〜9 回", "10〜99 回", "100〜999 回", "1000 回以上"]
        k_label = ["結果のみ" if k == 0 else ("評価値のみ" if math.isinf(k) else f"{k:g}") for k in K_GRID]
        if self.games.sum() == 0:
            log.info("--estimate-prior: 推定に使える重複局面がありません")
            return
        print("\n=== --dedup-result-prior K の推定 (scale=%g) ===" % self.scale)
        print("交差検証: 評価値だけ (K=∞) と比べた、検証側 1 局あたりの交差エントロピーの差 (×1000, 小さいほど良い)")
        print(f"{'重複回数':>12} {'局面':>9} {'検証局数':>11} " + " ".join(f"{s:>8}" for s in k_label) + "   最適K")
        inf_idx = len(K_GRID) - 1
        for b, nm in enumerate(names):
            if self.games[b] == 0:
                continue
            d = (self.loss[b] - self.loss[b, inf_idx]) / self.games[b] * 1000
            best = int(np.argmin(self.loss[b]))
            print(f"{nm:>12} {self.groups[b]:>9,} {int(self.games[b]):>11,} "
                  + " ".join(f"{v:>8.2f}" for v in d) + f"   {k_label[best]}")
        tot = self.loss.sum(axis=0)
        g = self.games.sum()
        d = (tot - tot[inf_idx]) / g * 1000
        best = int(np.argmin(tot))
        print(f"{'全体':>12} {int(self.groups.sum()):>9,} {int(g):>11,} "
              + " ".join(f"{v:>8.2f}" for v in d) + f"   {k_label[best]}")
        print("\nモーメント法: τ² = 評価値の勝率と実際の勝率の差の分散 (対局数による揺らぎを除いたもの), K ≈ 1局の分散 / τ²")
        for b, nm in enumerate(names):
            if self.groups[b] == 0:
                continue
            tau2 = (self.dev[b] - self.noise[b]) / self.groups[b]
            var1 = self.var[b] / self.groups[b]
            k = var1 / tau2 if tau2 > 0 else math.inf
            print(f"{nm:>12}: τ = {math.sqrt(max(tau2, 0.0)):.4f} (勝率の差の標準偏差)  K ≈ "
                  + ("∞ (評価値の誤差が揺らぎに埋もれている)" if math.isinf(k) else f"{k:.0f}"))
        if self.skipped_mate:
            print(f"詰みスコアを含むため除外した重複局面: {self.skipped_mate:,} (psv_shuffle でも K は使われない)")
        print("交差検証の最適 K を --dedup-result-prior に使う。重複の多い帯 (序盤) ほど K の影響が大きい。"
              "--scale は psv_shuffle の --dedup-scale と同じ値にする")


class Stats:
    """局面ごとの集計結果 (上位候補だけを保持する)。"""

    def __init__(self, top: int, min_count: int, prior: PriorEstimator | None = None, max_rows: int = 0) -> None:
        self.top = top
        self.min_count = min_count
        self.prior = prior
        # --top 0 で一覧に残す局面が max_rows を超えたら、回数の多い順に max_rows 個だけ残す (メモリが尽きないように)
        self.max_rows = max_rows
        self.truncated = False
        # top > 0 のとき上位 top 件だけ残すヒープ。順位は「回数の多い順、同数なら局面のバイト列の小さい順」で、
        # (回数, 反転したバイト列) が大きいほど上位になる (ヒープの先頭がいちばん下位)
        self.heap: list[tuple] = []
        self.rows: dict[bytes, tuple] = {}
        self.records = 0
        self.unique = 0
        self.hist = np.zeros(6, dtype=np.int64)  # 回数 1 / 2-9 / 10-99 / 100-999 / 1000-9999 / 10000+
        self.dup_records = 0  # 2 回以上出た局面のレコード数

    def add_block(self, arr: np.ndarray) -> None:
        """同じ局面が必ずこのブロック内にそろっている前提で集計する。"""
        if len(arr) == 0:
            return
        first, inv = group_records(arr)
        n = len(first)
        counts = np.bincount(inv, minlength=n)
        self.records += len(arr)
        self.unique += n
        edges = np.array([2, 10, 100, 1000, 10000])
        self.hist += np.bincount(np.searchsorted(edges, counts, side="right"), minlength=6)
        self.dup_records += int(counts[counts >= 2].sum())
        if self.prior is not None:
            self.prior.add(arr, inv, counts)

        sel = np.nonzero(counts >= self.min_count)[0]
        if len(sel) == 0:
            return
        if self.top > 0 and len(sel) > self.top:  # このブロックの上位 top 件より下は全体でも上位に入らない
            # 回数の多い順、同数なら局面のバイト列の小さい順に top 件を選ぶ (以前の版と同じ選び方)。
            # top 番目の回数より多い局面は必ず入るので、並べ替えるのは top 番目と同じ回数の局面がある分だけ
            c = counts[sel]
            kth = np.partition(c, len(c) - self.top)[len(c) - self.top]
            sel = sel[c >= kth]
            if len(sel) > self.top:
                kb = np.ascontiguousarray(np.take(arr, first[sel], axis=0)[:, :SFEN_BYTES]).view(">u8")
                o = np.lexsort((kb[:, 3], kb[:, 2], kb[:, 1], kb[:, 0], -counts[sel]))  # big endian = バイト列の順
                sel = sel[o[:self.top]]

        scores = np.ascontiguousarray(arr[:, 32:34]).view("<i2").ravel().astype(np.int64)
        ply = np.ascontiguousarray(arr[:, 36:38]).view("<u2").ravel()
        result = arr[:, 38].view(np.int8)
        normal = np.abs(scores) < VALUE_MATE_IN_MAX_PLY
        win = np.bincount(inv, weights=result == 1, minlength=n)
        draw = np.bincount(inv, weights=result == 0, minlength=n)
        loss = np.bincount(inv, weights=result == -1, minlength=n)
        mates = np.bincount(inv, weights=~normal, minlength=n)
        ssum = np.bincount(inv, weights=np.where(normal, scores, 0), minlength=n)
        # 局面ごとの最小手数: (局面, 手数) を 1 つの整数にして並べ、各局面の先頭を取る
        key = inv.astype(np.int64)
        key <<= 16
        key |= ply
        key.sort()
        starts = np.cumsum(counts) - counts
        min_ply = key[starts] & 0xFFFF
        del key
        keys = np.take(arr, first[sel], axis=0)[:, :SFEN_BYTES].tobytes()

        for k, g in enumerate(sel.tolist()):
            c = int(counts[g])
            key = keys[k * SFEN_BYTES:(k + 1) * SFEN_BYTES]
            n_normal = c - int(mates[g])
            row = (c, int(win[g]), int(draw[g]), int(loss[g]), int(mates[g]),
                   ssum[g] / n_normal if n_normal else float("nan"), int(min_ply[g]))
            if self.top > 0:
                item = (c, bytes(255 - b for b in key))
                if len(self.heap) < self.top:
                    heapq.heappush(self.heap, item)
                    self.rows[key] = row
                elif item > self.heap[0]:
                    _, old = heapq.heapreplace(self.heap, item)
                    self.rows.pop(bytes(255 - b for b in old), None)
                    self.rows[key] = row
            else:
                self.rows[key] = row
        if self.top == 0 and self.max_rows and len(self.rows) > self.max_rows:
            self.limit_rows()

    def limit_rows(self) -> None:
        """一覧を回数の多い順に max_rows 個にして、以降は上位 max_rows 個だけを残す (--top max_rows と同じ)。"""
        self.truncated = True
        self.top = self.max_rows
        self.heap = [(row[0], bytes(255 - b for b in key)) for key, row in self.rows.items()]
        heapq.heapify(self.heap)
        while len(self.heap) > self.top:
            _, old = heapq.heappop(self.heap)
            self.rows.pop(bytes(255 - b for b in old), None)

    def sorted_rows(self) -> list[tuple[bytes, tuple]]:
        # 回数の多い順、同数なら局面のバイト列順 (実行ごとに同じ順番にする)
        return sorted(self.rows.items(), key=lambda kv: (-kv[1][0], kv[0]))


def read_exact(f, out: np.ndarray) -> None:
    """f (バッファなしの FileIO) から out の大きさ分をそのまま out に読み込む (余分なコピーなし)。"""
    mv = memoryview(out).cast("B")
    got = 0
    while got < len(mv):
        k = f.readinto(mv[got:])
        if not k:
            raise SystemExit(f"{f.name}: 読み込みの途中でファイルが終わりました (実行中に短くなった可能性があります)")
        got += k


def count_in_memory(inputs: list[Path], counts: list[int], stats: Stats) -> None:
    arr = np.empty((sum(counts), RECORD), dtype=np.uint8)
    pos = 0
    for p, n in zip(inputs, counts):
        with open(p, "rb", buffering=0) as f:
            read_exact(f, arr[pos:pos + n])
        pos += n
    stats.add_block(arr)


WRITE_CHUNK = 1 << 16  # バケットに書き出すときに 1 回に取り出す局面数


MAX_OPEN_BUCKETS = 900  # 同時に開く一時ファイルの数の上限 (OS のファイル数の上限に収める)
RESPLIT_SLACK = 1.5  # バケットが予定の大きさのこの倍を超えたら、さらに分けてから数える


def split_bucket(path: Path, size: int, k: int, level: int, buf_records: int) -> tuple[list[Path], np.ndarray]:
    """バケットの一時ファイルを、1 段目と違う seed のハッシュで k 個にさらに分ける (同じ局面は同じ小分けに入る)。"""
    sub_paths = [path.with_name(f"{path.stem}_{j:03d}.bin") for j in range(k)]
    sizes = np.zeros(k, dtype=np.int64)
    files = [open(q, "wb") for q in sub_paths]
    try:
        buf = np.empty((max(1, min(buf_records, size)), RECORD), dtype=np.uint8)
        wbuf = np.empty((WRITE_CHUNK, RECORD), dtype=np.uint8)
        with open(path, "rb", buffering=0) as f:
            done = 0
            while done < size:
                n = min(len(buf), size - done)
                chunk = buf[:n]
                read_exact(f, chunk)
                ids = (sfen_hash(chunk, 0x9E3779B97F4A7C15 * level) % np.uint64(k)).astype(np.uint16)
                order = np.argsort(ids, kind="stable")
                cnt = np.bincount(ids, minlength=k)
                bounds = np.zeros(k + 1, dtype=np.int64)
                np.cumsum(cnt, out=bounds[1:])
                sizes += cnt
                for j in np.flatnonzero(cnt).tolist():
                    idx = order[bounds[j]:bounds[j + 1]]
                    for a in range(0, len(idx), WRITE_CHUNK):
                        part = idx[a:a + WRITE_CHUNK]
                        out = wbuf[:len(part)]
                        np.take(chunk, part, axis=0, out=out)
                        files[j].write(out)
                done += n
    finally:
        for fp in files:
            fp.close()
    path.unlink()
    return sub_paths, sizes


def count_external(inputs: list[Path], counts: list[int], stats: Stats, n_buckets: int, chunk_records: int,
                   tmpdir: Path, budget_records: int | None = None) -> None:
    """budget_records: 1 回にメモリで数えてよいレコード数の目安。バケットがこの RESPLIT_SLACK 倍を超えたら
    (同じ局面がとても多いときや、バケットの数を上限で抑えたとき)、さらに小分けにしてから数える。"""
    sizes_all = np.zeros(n_buckets, dtype=np.int64)
    with tempfile.TemporaryDirectory(prefix="psv_dup_stats_", dir=tmpdir) as td:
        paths = [Path(td) / f"bucket_{i:05d}.bin" for i in range(n_buckets)]
        files = [open(bp, "wb") for bp in paths]
        try:
            t0 = time.monotonic()
            buf = np.empty((min(chunk_records, max(counts)), RECORD), dtype=np.uint8)
            wbuf = np.empty((WRITE_CHUNK, RECORD), dtype=np.uint8)
            for path, total in zip(inputs, counts):
                with open(path, "rb", buffering=0) as f:
                    done = 0
                    while done < total:
                        n = min(len(buf), total - done)
                        chunk = buf[:n]
                        read_exact(f, chunk)
                        ids = (sfen_hash(chunk) % np.uint64(n_buckets)).astype(np.uint16)
                        order = np.argsort(ids, kind="stable")  # 16 bit の安定ソートは基数ソートになる
                        sizes = np.bincount(ids, minlength=n_buckets)
                        del ids
                        sizes_all += sizes
                        bounds = np.zeros(n_buckets + 1, dtype=np.int64)
                        np.cumsum(sizes, out=bounds[1:])
                        for b in np.flatnonzero(sizes).tolist():
                            idx = order[bounds[b]:bounds[b + 1]]
                            for a in range(0, len(idx), WRITE_CHUNK):
                                part = idx[a:a + WRITE_CHUNK]
                                out = wbuf[:len(part)]
                                np.take(chunk, part, axis=0, out=out)
                                files[b].write(out)
                        del order
                        done += n
                log.info("振り分け: %s (%d 局面) 済 %.0fs", path, total, time.monotonic() - t0)
            # buf・wbuf・order の一部を指したままだと、del してもそのメモリが空かない
            chunk = idx = part = out = None
            del buf, wbuf, chunk, idx, part, out
        finally:
            for f in files:
                f.close()
        limit = int(budget_records * RESPLIT_SLACK) if budget_records else None
        cap = int(sizes_all.max()) if limit is None else min(int(sizes_all.max()), limit)
        state = {"bbuf": np.empty((max(1, cap), RECORD), dtype=np.uint8), "resplit": 0, "big": 0}

        def process(bp: Path, size: int, level: int) -> None:
            if limit is not None and size > limit and level < 4:
                k = min(MAX_OPEN_BUCKETS, max(2, math.ceil(size / budget_records)))
                subs, sub_sizes = split_bucket(bp, size, k, level + 1, chunk_records)
                state["resplit"] += 1
                next_level = level + 1 if int(sub_sizes.max()) < 0.9 * size else 4  # 同じ局面ばかりなら分けない
                for j in range(k):
                    process(subs[j], int(sub_sizes[j]), next_level)
                return
            if size > len(state["bbuf"]):
                state["big"] = max(state["big"], size)
                state["bbuf"] = None
                state["bbuf"] = np.empty((size, RECORD), dtype=np.uint8)
            arr = state["bbuf"][:size]
            with open(bp, "rb", buffering=0) as f:
                read_exact(f, arr)
            stats.add_block(arr)
            del arr
            bp.unlink()

        for k, bp in enumerate(paths, 1):
            process(bp, int(sizes_all[k - 1]), 0)
            if k % max(1, n_buckets // 10) == 0 or k == n_buckets:
                log.info("集計: %d/%d バケット", k, n_buckets)
        if state["resplit"]:
            log.info("大きすぎるバケット %d 個は、さらに小分けにして数えました", state["resplit"])
        if state["big"]:
            log.warning("同じ局面がとても多いバケットがあり、%d 局面 (%.1f GiB) を 1 度にメモリで数えました",
                        state["big"], state["big"] * RECORD / 2**30)


def wilson(w: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """勝率 w / n の 95% 区間 (Wilson score interval)。引き分けは 0.5 勝として w に含める。"""
    if n == 0:
        return float("nan"), float("nan")
    p = w / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def to_score(p: float, scale: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return scale * math.log(p / (1 - p))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="PSV の同一局面を数え、重複の多い局面の一覧と開始局面ファイルを出す",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("inputs", type=Path, nargs="*", help="入力 PSV ファイル (複数可、*.psv のようなワイルドカードも可)")
    p.add_argument("--input-list", type=Path, action="append", metavar="TXT",
                   help="入力 PSV のパスを 1 行に 1 つ書いたテキストファイル (何個でも可、複数回指定可)。"
                        "相対パスはこのファイルのあるフォルダから見た位置。例: dir /b /s *.psv > list.txt")
    p.add_argument("--out", type=Path, default=None, help="一覧 (TSV) の出力先")
    p.add_argument("--startpos-out", type=Path, default=None,
                   help="yo_selfplay_psv.py の --startpos-file 用の局面ファイルの出力先")
    p.add_argument("--min-count", type=int, default=2, help="この回数以上出た局面だけを出す")
    p.add_argument("--top", type=int, default=100, help="回数の多い順に何局面まで出すか (0 で --min-count を満たす全局面)")
    p.add_argument("--max-rows", type=int, default=10_000_000,
                   help="--top 0 のとき、一覧に残す局面の上限 (超えたら回数の多い順にこの数だけ残す。メモリが尽きないように。"
                        "0 で上限なし)。1 局面あたり数百バイト使う")
    p.add_argument("--scale", type=float, default=290.0,
                   help="勝率 ↔ 評価値の係数: 評価値 = SCALE × log(p / (1 − p))。学習の設定 "
                        "(BulletOu の wrm_target_scaling、psv_shuffle の --dedup-scale) に合わせる")
    p.add_argument("--memory-mib", type=int, default=4096,
                   help="使ってよいメモリの目安 (MiB)。入力合計がこの 1/6 以下ならメモリ上で一括で数える")
    p.add_argument("--tmpdir", type=Path, default=None, help="一時ファイルの置き場所 (省略時は最初の入力と同じディレクトリ)")
    p.add_argument("--estimate-prior", action="store_true",
                   help="psv_shuffle.py の --dedup-result-prior K に向いた値を、重複局面の勝敗から推定して表示する "
                        "(--scale は psv_shuffle の --dedup-scale と同じ値にする)")
    p.add_argument("--prior-seed", type=int, default=0, help="--estimate-prior で記録を半分に分ける乱数の seed")
    p.add_argument("--force", action="store_true", help="出力ファイルが既にあっても上書きする")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    if args.out is None and args.startpos_out is None:
        log.warning("--out も --startpos-out も指定がないので、集計の概要だけを表示します")
    if args.min_count < 1 or args.top < 0 or args.scale <= 0 or args.max_rows < 0:
        raise SystemExit("--min-count は 1 以上、--top と --max-rows は 0 以上、--scale は正の値を指定してください")
    inputs = collect_inputs(args.inputs, args.input_list, log.warning)
    for out in (args.out, args.startpos_out):
        if out is not None and out.exists() and not args.force:
            raise SystemExit(f"出力ファイルが既にあります (上書きするなら --force): {out}")
    try:
        import cshogi
    except ImportError:
        raise SystemExit("cshogi が見つかりません (pip install cshogi)。局面を sfen に直すのに使います") from None

    counts = [record_count(x) for x in inputs]
    total = sum(counts)
    total_bytes = total * RECORD
    mem = args.memory_mib * 1024 * 1024
    log.info("入力 %d ファイル, %d 局面 (%.2f GiB)", len(inputs), total, total_bytes / 2**30)
    prior = PriorEstimator(args.scale, args.prior_seed) if args.estimate_prior else None
    stats = Stats(args.top, args.min_count, prior, args.max_rows)
    # --estimate-prior は局面ごとに浮動小数の配列を何本か使うので、その分を見込む
    factor = MEM_FACTOR + (3 if prior is not None else 0)
    if total_bytes * factor <= mem:
        count_in_memory(inputs, counts, stats)
    else:
        n_buckets = max(2, math.ceil(total_bytes * factor / mem))
        budget_records = max(1, mem // factor // RECORD)
        if n_buckets > MAX_OPEN_BUCKETS:
            # 一時ファイルを同時に開くので、OS のファイル数の上限に収まる数にして、あとでさらに小分けにする
            log.info("バケットが %d 個要るので、%d 個に分けてから、それぞれをさらに小分けにします", n_buckets, MAX_OPEN_BUCKETS)
            n_buckets = MAX_OPEN_BUCKETS
        tmpdir = (args.tmpdir or inputs[0].parent).resolve()
        tmpdir.mkdir(parents=True, exist_ok=True)  # 無ければ作る
        log.info("バケットに分けて数えます: %d バケット, 一時ディレクトリ %s", n_buckets, tmpdir)
        count_external(inputs, counts, stats, n_buckets, max(1024, mem // 4 // RECORD), tmpdir, budget_records)

    labels = ["1 回", "2〜9 回", "10〜99 回", "100〜999 回", "1000〜9999 回", "10000 回以上"]
    log.info("局面 %d, 異なる局面 %d (2 回以上出た局面のレコードは全体の %.1f%%)",
             stats.records, stats.unique, 100.0 * stats.dup_records / max(1, stats.records))
    log.info("出現回数の分布: %s", " / ".join(f"{lab} {n:,}" for lab, n in zip(labels, stats.hist.tolist())))

    if prior is not None:
        prior.report()  # 局面の sfen への変換より前に出す (一覧が要らなければ --top 1 で速く終わる)

    if stats.truncated:
        log.warning("--min-count %d を満たす局面が --max-rows %d を超えたので、回数の多い順に %d 局面だけを一覧に出します "
                    "(全部出すなら --max-rows を増やすか 0 に。--min-count を上げると一覧が小さくなります)",
                    args.min_count, args.max_rows, args.max_rows)
    rows = stats.sorted_rows()
    board = cshogi.Board()
    buf = np.zeros(SFEN_BYTES, dtype=np.uint8)
    out_lines = []
    sfens = []
    n_bad = 0
    rank = 0
    for key, (c, w, d, l, mates, smean, min_ply) in rows:
        buf[:] = np.frombuffer(key, dtype=np.uint8)
        try:
            # 玉の升が 81 以上だと cshogi がプロセスごと落ちるので、先に調べて読めない局面にする
            if (key[0] >> 1) >= 81 or (key[1] & 0x7F) >= 81:
                raise ValueError("玉の升が範囲外")
            board.set_psfen(buf)
        except (RuntimeError, ValueError):  # 壊れたデータ・PSV でないファイル
            n_bad += 1
            continue
        rank += 1
        sfen = board.sfen().rsplit(" ", 1)[0] + f" {max(1, min_ply)}"
        sfens.append((c, sfen))
        n_res = w + d + l
        wr = (w + 0.5 * d) / n_res if n_res else float("nan")
        lo, hi = wilson(w + 0.5 * d, n_res)
        out_lines.append("\t".join([
            str(rank), str(c), str(w), str(d), str(l),
            f"{wr:.4f}", f"{smean:.1f}", f"{to_score(wr, args.scale):.0f}" if n_res else "",
            f"{lo:.4f}", f"{hi:.4f}",
            f"{to_score(lo, args.scale):.0f}" if n_res else "", f"{to_score(hi, args.scale):.0f}" if n_res else "",
            str(mates), str(min_ply), sfen,
        ]))
    if n_bad:
        log.warning("PackedSfen として読めない局面が %d あったので一覧から外しました "
                    "(入力が PSV でないか、壊れている可能性があります)", n_bad)
    header = ["順位", "回数", "勝ち", "引き分け", "負け", "勝率", "平均評価値", "勝率からの評価値",
              "勝率95%下限", "勝率95%上限", "評価値95%下限", "評価値95%上限", "詰みスコア数", "最小手数", "sfen"]
    if args.out:
        with open(args.out, "w", encoding="utf-8-sig", newline="\n") as f:  # BOM 付き: Excel で文字化けしない
            f.write("\t".join(header) + "\n")
            f.write("".join(line + "\n" for line in out_lines))
        log.info("一覧 %d 局面 → %s", len(out_lines), args.out)
    if args.startpos_out:
        with open(args.startpos_out, "w", encoding="utf-8", newline="\n") as f:
            f.write(f"# psv_dup_stats.py: {len(sfens)} 局面 (--min-count {args.min_count} --top {args.top})\n")
            f.write("".join(f"sfen {s}\n" for _, s in sfens))
        log.info("開始局面 %d 局面 → %s", len(sfens), args.startpos_out)
    for line in out_lines[:5]:
        cols = line.split("\t")
        log.info("  %s位 %s回 勝率 %s (勝率からの評価値 %s) %s", cols[0], cols[1], cols[5], cols[7], cols[14])
    return 0


if __name__ == "__main__":
    sys.exit(main())
