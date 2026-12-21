#!/usr/bin/env python3
"""yo_selfplay_psv.py が書いた PSV (と --kifu-out の JSONL) が正常かを調べ、何局分入っているかを数える。

生成を途中で止めたファイルや、生成中のファイルにも使える (書きかけの末尾は報告して無視する)。
シャッフル後のファイルにも使えるが、その場合は対局の切れ目が分からないので局数と勝敗の向きの検査は意味がない。

調べること
  1. 形式       : サイズが 40 の倍数か / score が ±32000 以内か / game_result が -1・0・1 か /
                  padding が 0 か / gamePly が 1 以上か / 40 バイトすべて 0 のレコードがないか
  2. 対局       : gamePly が前の局面より小さくなった所を新しい対局の始まりとして局数を数える。
                  1 局の中で、勝敗 (手番側から見た値) の向きが手番と食い違っていないか
                  (先手から見た勝敗が局の途中で変わったら、壊れているか対局の切れ目の見落とし)
  3. 局面       : 抜き出した局面 (--sample) について、PackedSfen を読み直して同じバイト列に戻るか、
                  記録された指し手がその局面で合法か、指し手を指した局面が次のレコードの局面と一致するか
                  (cshogi が必要。--sample 0 で全局面)
  4. 棋譜       : --kifu を渡すと、JSONL の各局の「書き出した局面数」と PSV の各局の局面数を位置合わせして突き合わせる
                  (yo_selfplay_psv.py は PSV と JSONL に同じ順で 1 局ずつ書く)。JSONL が PSV の後ろの方だけに
                  対応している (前半を --kifu-out なしで生成した) のは問題にしない

修復 (--fix)
  問題のある局を取り除いた PSV と JSONL を別のファイルに書き出す (元のファイルは書き換えない)。
    - PSV : 形式の誤りや勝敗の向きの食い違いがある局 / 検査で見つかった壊れた局面を含む局 /
            JSONL のある範囲の中で JSONL にない局 (書き込みの途中で止めた局など) / 末尾の書きかけのレコード
    - JSONL: 読めない行 / 書きかけの最後の行 / PSV にない局 / PSV から取り除いた局
  JSONL がない前半の局 (--kifu-out なしで生成した分) はそのまま残す。
  局面の検査は --sample の局面だけなので、壊れた局面を漏れなく取り除くなら --sample 0 にする (時間がかかる)。

対局の続きでない PSV (--positions-only)
  yo_selfplay_psv.py の --output-branch / --output-better の PSV は、1 局面ずつ別の局面なので、対局の検査
  (局数・勝敗の向き・次の局面とのつながり) は意味がない (以前は「問題があります」と出ていた)。
  --positions-only を付けると、形式と局面ごとの検査 (PackedSfen の読み直し・指し手の合法性) だけをする。

使い方
  psv_check.py teacher_gen2.psv
  psv_check.py branch.psv --positions-only
  psv_check.py teacher_gen2.psv --kifu games_gen2.jsonl
  psv_check.py teacher_gen2.psv --sample 0          (全局面を cshogi で検査。時間がかかる)
  psv_check.py teacher_gen2.psv --target-games 1700000   (目標まであと何局かも表示)
  psv_check.py teacher_gen2.psv --kifu games_gen2.jsonl --fix
      → teacher_gen2.fixed.psv と games_gen2.fixed.jsonl に修復したものを書く

元のファイルは読むだけで書き換えない。問題がなければ終了コード 0、問題があれば 1 (--fix で修復を書き出したときも 1)。

大きな入力 (数十億局面): 局数・1 局の局面数・勝敗は、対局ごとの配列を作らずに数える。対局ごとの配列は
--kifu / --fix のときだけ作る (1 局 5 バイト)。棋譜 (JSONL) の各局の値も配列で持つ (1 局 20 バイトほど。以前は
Python のリストで 1 局 100 バイトを超えていた)。壊れたレコードの番号は --fix のときだけ覚える (5,000 万個まで)。
--sample の抜き出しも、抜き出す数に比例するメモリしか使わない。

速さ: 局面の検査は、調べる局面が多いとき (--sample 0 など) は CPU の数だけのプロセスで並列に行う (--jobs)。
1 局面あたりの検査も、合法手の判定を cshogi の合法手の集合を作らずに行うので約 2.5 倍速い (結果は同じ)。
PackedSfen の玉の升が壊れている (81 以上) と cshogi がプロセスごと落ちていたので、先に調べて「読めない」と報告する。

必要なもの: Python 3.15 (3.10 以降なら動く), ``pip install numpy`` (局面の検査には cshogi)
"""

from __future__ import annotations

import argparse
import json
from array import array
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

RECORD = 40
VALUE_MATE = 32000
VALUE_MATE_IN_MAX_PLY = 31754
CHUNK = 1 << 22  # 1 回に調べるレコード数 (約 160 MiB)
MAX_SHOW = 10  # 問題の例を何件まで表示するか


MAX_BAD_RECORDS = 50_000_000  # 壊れたレコードの番号を覚えておく上限 (これを超えたら --fix はしない)


class Problems:
    def __init__(self, keep_records: bool = True) -> None:
        self.counts: dict[str, int] = {}
        self.examples: dict[str, list[str]] = {}
        self.bad_records: list[np.ndarray] = []  # 壊れたレコードの番号 (--fix でその局を取り除く)
        self.keep_records = keep_records  # 番号を覚えておくか (--fix のときだけ使う)
        self.n_bad_records = 0
        self.too_many = False  # 覚えておく上限を超えた
        self.any_bad = False  # 壊れたレコードが 1 つでもあったか

    def add_records(self, idx: np.ndarray) -> None:
        if len(idx):
            self.any_bad = True
        if len(idx) and self.keep_records and not self.too_many:
            self.n_bad_records += len(idx)
            if self.n_bad_records > MAX_BAD_RECORDS:
                self.too_many = True
                self.bad_records = []
            else:
                self.bad_records.append(np.asarray(idx, dtype=np.int64))

    def add(self, kind: str, n: int, examples: list[str]) -> None:
        if n <= 0:
            return
        self.counts[kind] = self.counts.get(kind, 0) + n
        ex = self.examples.setdefault(kind, [])
        ex.extend(examples[: MAX_SHOW - len(ex)])

    def __bool__(self) -> bool:
        return bool(self.counts)


def fmt_n(n: float) -> str:
    return f"{n:,.0f}"


def scan(path: Path, total: int, probs: Problems, games: bool = True, keep_games: bool = True) -> dict:
    """全レコードを numpy で調べ、対局ごとの局面数などを返す。games=False なら勝敗の向きの検査をしない。

    対局ごとの局面数と勝敗の配列 (game_len / game_res) は keep_games のときだけ作る (--kifu / --fix で使う)。
    作らないときも、局数・1 局の局面数の平均 / 最小 / 最大・勝敗の数は数える (メモリは入力の大きさによらない)。
    対局の切れ目が多すぎる (シャッフル後のファイルなど。1 局 4 局面未満) ときは、配列を作るのをやめる。"""
    mm = np.memmap(path, dtype=np.uint8, mode="r", shape=(total, RECORD))
    game_len: list[np.ndarray] = []
    gstat = {"n": 0, "sum": 0, "min": 1 << 62, "max": 0, "res": np.zeros(3, dtype=np.int64)}
    too_many_games = False

    def add_games(lens_: np.ndarray, res_: np.ndarray | None) -> None:
        nonlocal too_many_games
        if len(lens_):
            gstat["n"] += len(lens_)
            gstat["sum"] += int(lens_.sum())
            gstat["min"] = min(gstat["min"], int(lens_.min()))
            gstat["max"] = max(gstat["max"], int(lens_.max()))
        if res_ is not None and len(res_):
            gstat["res"] += [int(np.count_nonzero(res_ == v)) for v in (-1, 0, 1)]
        if keep_games and not too_many_games:
            if gstat["n"] > (1 << 20) and gstat["n"] * 4 > gstat["sum"]:
                too_many_games = True  # シャッフル後のファイルなど (配列が入力と同じくらい大きくなるので作らない)
                game_len.clear()
                game_results.clear()
                return
            if len(lens_):
                game_len.append(lens_.astype(np.int32))
            if res_ is not None and len(res_):
                game_results.append(res_.astype(np.int8))
    n_mate = n_limit = n_draw_rec = 0
    score_abs_sum = 0.0
    hist_edges = np.array([0, 100, 300, 600, 1000, 1500, 2000, 3000, VALUE_MATE_IN_MAX_PLY])
    hist = np.zeros(len(hist_edges), dtype=np.int64)
    ply_min, ply_max = 1 << 30, 0
    prev_ply = None  # 前のチャンクの最後の gamePly
    prev_bv = None  # 前のチャンクの最後の「先手から見た勝敗」
    run = 0  # 前のチャンクから続いている対局の局面数
    game_results: list[np.ndarray] = []  # 各局の先手から見た勝敗 (局の最初のレコードで決める)
    t0 = last_print = time.monotonic()
    for start in range(0, total, CHUNK):
        a = np.ascontiguousarray(mm[start:start + CHUNK])
        n = len(a)
        score = a[:, 32:34].copy().view("<i2").ravel().astype(np.int32)
        ply = a[:, 36:38].copy().view("<u2").ravel().astype(np.int64)
        res = a[:, 38].view(np.int8).astype(np.int32)
        pad = a[:, 39]
        turn = (a[:, 0] & 1).astype(np.int32)  # PackedSfen の先頭ビット = 手番 (0=先手, 1=後手)

        def where(mask: np.ndarray) -> list[str]:
            nz = np.nonzero(mask)[0]
            probs.add_records(start + nz)
            return [f"局面 {start + int(i):,}" for i in nz[:MAX_SHOW]]

        m = np.abs(score) > VALUE_MATE
        probs.add("score が ±32000 を超えている", int(m.sum()), where(m))
        m = (res < -1) | (res > 1)
        probs.add("game_result が -1・0・1 以外", int(m.sum()), where(m))
        m = pad != 0
        probs.add("padding (40 バイト目) が 0 でない", int(m.sum()), where(m))
        # 40 バイトすべて 0 のレコードは、書き出しの途中で止まったファイルなどにできる (BulletOu 5fc250e 以降は
        # 学習で無視して WARN を出す)。gamePly も 0 なので、下の「gamePly が 0」とは分けて数える
        zero = ~a.any(axis=1)
        probs.add("40 バイトすべて 0 のレコード", int(zero.sum()), where(zero))
        m = (ply == 0) & ~zero
        probs.add("gamePly が 0", int(m.sum()), where(m))

        absd = np.abs(score)
        n_mate += int((absd >= VALUE_MATE_IN_MAX_PLY).sum())
        n_limit += int((absd == VALUE_MATE_IN_MAX_PLY - 1).sum())
        n_draw_rec += int((res == 0).sum())
        normal = absd < VALUE_MATE_IN_MAX_PLY - 1
        score_abs_sum += float(absd[normal].sum())
        hist += np.bincount(np.searchsorted(hist_edges, absd, side="right") - 1, minlength=len(hist_edges))[: len(hist_edges)]
        ply_min = min(ply_min, int(ply.min()))
        ply_max = max(ply_max, int(ply.max()))

        # 対局の切れ目: gamePly が前の局面以下になった所
        prev = np.empty(n, dtype=np.int64)
        prev[0] = prev_ply if prev_ply is not None else -1
        prev[1:] = ply[:-1]
        is_start = ply <= prev
        if prev_ply is None:
            is_start[0] = True

        # 1 局の中では「先手から見た勝敗」が一定のはず
        bv = np.where(turn == 0, res, -res)
        pbv = np.empty(n, dtype=np.int32)
        pbv[0] = prev_bv if prev_bv is not None else bv[0]
        pbv[1:] = bv[:-1]
        m = (~is_start) & (bv != pbv) & games
        probs.add("1 局の中で勝敗の向きが変わっている (壊れているか、対局の切れ目の見落とし)", int(m.sum()), where(m))

        # 対局ごとの局面数
        # run は前のチャンクから続いている対局の (ここまでの) 局面数
        starts = np.nonzero(is_start)[0]
        if len(starts) == 0:
            run += n
        else:
            carried = run + int(starts[0])  # 続いていた対局は、このチャンクの最初の切れ目まで
            done_lens = np.diff(starts).astype(np.int64)  # このチャンクの中で終わった対局
            if carried:
                done_lens = np.concatenate(([carried], done_lens))
            run = n - int(starts[-1])  # 最後の切れ目から始まった対局は次のチャンクへ続く
            add_games(done_lens, bv[starts])
        prev_ply = int(ply[-1])
        prev_bv = int(bv[-1])
        done = start + n
        if total > CHUNK and time.monotonic() - last_print >= 1.0:
            last_print = time.monotonic()
            print(f"\r  形式の検査 {100 * done / total:5.1f}% ({last_print - t0:.0f}s)", end="", file=sys.stderr)
    if last_print > t0:
        print(file=sys.stderr)
    if run:
        add_games(np.array([run], dtype=np.int64), None)
    lens = np.concatenate(game_len) if game_len else np.zeros(0, dtype=np.int32)
    gres = np.concatenate(game_results) if game_results else np.zeros(0, dtype=np.int8)
    return {
        "game_len": lens if keep_games and not too_many_games else None,
        "game_res": gres if keep_games and not too_many_games else None,
        "games": gstat, "too_many_games": too_many_games, "n_mate": n_mate, "n_limit": n_limit, "n_draw_rec": n_draw_rec,
        "score_abs_mean": score_abs_sum / max(1, total - n_mate - n_limit), "hist": hist, "hist_edges": hist_edges,
        "ply_min": ply_min, "ply_max": ply_max,
    }


def legal_psv_move(board, m16: int) -> int:
    """PSV の指し手 (やねうら王の Move16) がこの局面の合法手なら cshogi の指し手、そうでなければ 0。

    以前は board.legal_moves (cshogi の LegalAll) から Python の集合を作って調べていたが、それと同じ判定を
    cshogi の is_legal と、is_legal が見ない条件 (行き所のない駒・成れない成り・駒打ちの駒種・升の範囲) の
    確認で行う (約 1/10 の時間)。全 65536 通りの Move16 × 4,500 局面 (王手の局面を含む) で、以前の判定と
    完全に一致することを確かめてある。範囲外の升を cshogi に渡さないので、壊れたレコードでも安全に調べられる。
    """
    to = m16 & 0x7F
    if to >= 81:
        return 0
    frm = (m16 >> 7) & 0x7F
    turn = board.turn
    rt = to % 9 if turn == 0 else 8 - to % 9  # 手番側から見た段 (0 = 敵陣の一番奥)
    if m16 & 0x4000:  # 駒打ち (from の位置に駒種 1..7)
        if m16 & 0x8000 or not 1 <= frm <= 7:
            return 0
        if (frm <= 2 and rt == 0) or (frm == 3 and rt <= 1):  # 歩・香の 1 段目、桂の 1・2 段目
            return 0
    else:
        if frm >= 81:
            return 0
        p = board.piece(frm)
        if p == 0 or (p >> 4) != turn:
            return 0
        pt = p & 15
        if m16 & 0x8000:  # 成り: 成れる駒 (歩〜飛) で、移動元か移動先が敵陣
            if pt > 6 or (rt > 2 and (frm % 9 if turn == 0 else 8 - frm % 9) > 2):
                return 0
        elif (pt <= 2 and rt == 0) or (pt == 3 and rt <= 1):  # 行き所のない駒の不成
            return 0
    move = board.move_from_psv(m16)
    return move if move and board.is_legal(move) else 0


def cpu_count() -> int | None:
    """このプロセスが使える CPU の数 (Python 3.13 以降は os.process_cpu_count で、CPU の割り当ても考える)。"""
    return getattr(os, "process_cpu_count", os.cpu_count)()


CHECK_BLOCK = 1 << 16  # 局面の検査で 1 回に (1 つのプロセスが) 調べる局面数
PARALLEL_MIN = 1 << 19  # この局面数以上を調べるときだけ複数のプロセスで並列に調べる


def check_block(path: str, total: int, start: int, stop: int, idx: np.ndarray | None, chain: bool = True) -> tuple:
    """局面 idx (None なら start..stop-1 の全部) を cshogi で調べる (並列に呼ばれる)。

    戻り値: (種類ごとの件数, 種類ごとの例 (MAX_SHOW 件まで), 壊れたレコードの番号)
    """
    import cshogi

    mm = np.memmap(path, dtype=np.uint8, mode="r", shape=(total, RECORD))
    if idx is None:
        recs = np.array(mm[start:stop])
        nxt = np.array(mm[start + 1:min(stop + 1, total)])  # 続くレコード (ファイルの末尾では 1 件少ない)
        idx_l = range(start, stop)
    else:
        recs = mm[idx]
        nxt = mm[np.minimum(idx + 1, total - 1)]
        idx_l = idx.tolist()
    del mm
    rb, nb = recs.tobytes(), nxt.tobytes()
    del recs, nxt
    board = cshogi.Board()
    set_psfen, to_psfen, push = board.set_psfen, board.to_psfen, board.push
    inb = np.empty(32, dtype=np.uint8)
    inmv = memoryview(inb)
    out = np.empty(32, dtype=np.uint8)
    cnt = {"bad": 0, "rt": 0, "ill": 0, "next": 0}
    ex: dict[str, list[str]] = {k: [] for k in cnt}
    bad: list[int] = []
    for k, i in enumerate(idx_l):
        o = 40 * k
        ps = rb[o:o + 32]
        inmv[:] = ps
        try:
            # 玉の升 (先頭から 2〜8 bit 目と 9〜15 bit 目) が 81 以上だと cshogi がプロセスごと落ちる
            # (以前の版は壊れたレコードがあると検査の途中で異常終了していた) ので、先に調べて読めない局面にする
            if (ps[0] >> 1) >= 81 or (ps[1] & 0x7F) >= 81:
                raise ValueError("玉の升が範囲外")
            set_psfen(inb)
        except (RuntimeError, ValueError):
            cnt["bad"] += 1
            bad.append(i)
            if len(ex["bad"]) < MAX_SHOW:
                ex["bad"].append(f"局面 {i:,}")
            continue
        to_psfen(out)
        if out.tobytes() != ps:
            cnt["rt"] += 1
            bad.append(i)
            if len(ex["rt"]) < MAX_SHOW:
                ex["rt"].append(f"局面 {i:,}")
            continue
        m16 = rb[o + 34] | (rb[o + 35] << 8)
        if m16 == 0:  # 投了・宣言勝ち・時間切れの局面
            continue
        move = legal_psv_move(board, m16)
        if not move:
            cnt["ill"] += 1
            bad.append(i)
            if len(ex["ill"]) < MAX_SHOW:
                ex["ill"].append(f"局面 {i:,} ({board.sfen()} の指し手 {m16})")
            continue
        # 同じ対局で次の手数のレコードがあれば、指し手を指した局面と一致するか
        if chain and i + 1 < total and nb[o + 36] | (nb[o + 37] << 8) == (rb[o + 36] | (rb[o + 37] << 8)) + 1:
            push(move)
            to_psfen(out)
            if out.tobytes() != nb[o:o + 32]:
                cnt["next"] += 1
                bad.append(i)
                if len(ex["next"]) < MAX_SHOW:
                    ex["next"].append(f"局面 {i:,} → {i + 1:,}")
    return cnt, ex, np.array(bad, dtype=np.int64)


def sample_indices(total: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """0 〜 total - 1 から k 個を重複なしで選ぶ (昇順)。メモリは k に比例する分だけ。

    レコードが少ないか k が total の 1/50 以下なら、以前の版と同じ選び方 (同じ seed なら同じ局面) になる。"""
    if k >= total:
        return np.arange(total, dtype=np.int64)
    if total <= (1 << 26) or k <= total // 50:
        return np.sort(rng.choice(total, size=k, replace=False))
    got = np.empty(0, dtype=np.int64)
    while len(got) < k:
        got = np.union1d(got, rng.integers(0, total, size=int((k - len(got)) * 1.1) + 16))
    return np.sort(rng.choice(got, size=k, replace=False))


def check_positions(path: Path, total: int, sample: int, probs: Problems, seed: int, jobs: int = 0,
                    chain: bool = True) -> int:
    """抜き出した局面を cshogi で調べる。調べた局面数を返す (cshogi がなければ -1)。

    調べる局面が多いとき (--sample 0 など) は、jobs 個 (0 なら CPU の数) のプロセスで並列に調べる。
    結果 (件数・例・修復で取り除く局) は 1 つのプロセスで調べたときと同じ。
    """
    try:
        import cshogi  # noqa: F401
    except ImportError:
        return -1
    if sample <= 0 or sample >= total:
        n = total
        tasks = [(a, min(total, a + CHECK_BLOCK), None) for a in range(0, total, CHECK_BLOCK)]
    else:
        sel = sample_indices(total, sample, np.random.default_rng(seed))
        n = len(sel)
        tasks = [(0, 0, sel[a:a + CHECK_BLOCK]) for a in range(0, n, CHECK_BLOCK)]
    n_jobs = jobs if jobs > 0 else (cpu_count() or 1)
    n_jobs = min(n_jobs, len(tasks), 61)  # Windows の ProcessPoolExecutor は 61 プロセスまで
    t0 = last_print = time.monotonic()
    results: list[tuple | None] = [None] * len(tasks)
    done = 0

    def show(force: bool = False) -> None:
        nonlocal last_print
        if force or time.monotonic() - last_print >= 1.0:
            last_print = time.monotonic()
            print(f"\r  局面の検査 {100 * done / max(1, n):5.1f}% ({last_print - t0:.0f}s)", end="", file=sys.stderr)

    if n_jobs > 1 and n >= PARALLEL_MIN:
        print(f"  局面の検査: {n_jobs} プロセスで並列に調べます", file=sys.stderr)
        with ProcessPoolExecutor(n_jobs) as ex:
            futs = {ex.submit(check_block, str(path), total, a, b, s, chain): k for k, (a, b, s) in enumerate(tasks)}
            for fut in as_completed(futs):
                k = futs[fut]
                results[k] = fut.result()
                a, b, s = tasks[k]
                done += (b - a) if s is None else len(s)
                show()
    else:
        for k, (a, b, s) in enumerate(tasks):
            results[k] = check_block(str(path), total, a, b, s, chain)
            done += (b - a) if s is None else len(s)
            show()
    if last_print > t0:
        show(force=True)
        print(file=sys.stderr)
    cnt = {"bad": 0, "rt": 0, "ill": 0, "next": 0}
    ex_all: dict[str, list[str]] = {k: [] for k in cnt}
    for c, e, bad in results:  # type: ignore[misc]
        for key in cnt:
            cnt[key] += c[key]
            ex_all[key].extend(e[key][: MAX_SHOW - len(ex_all[key])])
        probs.add_records(bad)
    probs.add("PackedSfen として読めない", cnt["bad"], ex_all["bad"])
    probs.add("PackedSfen を読み直すと別のバイト列になる", cnt["rt"], ex_all["rt"])
    probs.add("記録された指し手がその局面で合法でない", cnt["ill"], ex_all["ill"])
    probs.add("指し手を指した局面が次のレコードの局面と違う", cnt["next"], ex_all["next"])
    return n


_RE_GAME = re.compile(rb'^\{"game": (-?\d+), ')
_RE_REASON = re.compile(rb'"reason": "((?:[^"\\]|\\.)*)", "plies": \[')
_WRITTEN = b'"written": true'


def parse_kifu_line(line: bytes) -> tuple[int, str, int]:
    """JSONL の 1 行から (局番号, 終局理由, PSV に書いた局面数) を取り出す。

    yo_selfplay_psv.py の書き方 (json.dumps の既定の区切り) なら、行全体を JSON として読まずに
    正規表現と文字列の数え上げで取り出す (json.loads の 10 倍以上速い)。形が違う行だけ json.loads で読む。
    """
    line = line.rstrip(b"\r\n")
    mg = _RE_GAME.match(line)
    mr = _RE_REASON.search(line)
    if mg and mr and line.endswith(b"}"):
        reason = json.loads(b'"' + mr.group(1) + b'"')
        return int(mg.group(1)), reason, line.count(_WRITTEN)
    g = json.loads(line)
    w = sum(1 for d in g["plies"] if d.get("written"))
    return int(g.get("game", -1)), str(g.get("reason", "?")), w


def align_games(psv_len: np.ndarray, js_len: np.ndarray, window: int = 16, run: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """PSV の局ごとの局面数と JSONL の局ごとの書き出し局面数 (0 の局を除く) を位置合わせする。

    yo_selfplay_psv.py は PSV と JSONL に同じ順で 1 局ずつ書くので、両方に入っている局は同じ順に並ぶ。
    片方にしかない局 (--kifu-out なしで生成した分、書き込みの途中で止まった局など) を飛ばしながら、
    局面数の並びが一致する所を対応させる。戻り値は対応した (PSV の局番号, JSONL の局番号) の配列。

      1. JSONL の最初の局から run 局の並びが PSV のどこから始まるかを探す (見つからなければ JSONL の次の局から)
      2. そこから両方を順に進め、食い違ったら、両方を合わせて window 局まで飛ばして run 局の並びが
         再び一致する所を探す (飛ばす局数の合計が少ない方を優先)。JSONL の先頭の方は逆向きに同じことをする
    """
    n_p, n_j = len(psv_len), len(js_len)
    empty = np.zeros(0, dtype=np.int64)
    if n_p == 0 or n_j == 0:
        return empty, empty

    start = None
    for j0 in range(min(n_j, 256)):
        k = min(run, n_j - j0)
        cand = np.nonzero(psv_len == js_len[j0])[0]
        for t in range(1, k):
            cand = cand[cand + t < n_p]
            cand = cand[psv_len[cand + t] == js_len[j0 + t]]
            if len(cand) == 0:
                break
        if len(cand):
            start = (int(cand[0]), j0)
            break
    if start is None:
        return empty, empty

    def walk(pl: np.ndarray, jl: np.ndarray, i: int, j: int) -> list[tuple[int, int, int]]:
        """(i, j) から両方を進めて、一致した区間 (PSV の位置, JSONL の位置, 長さ) を返す。"""
        np_, nj_ = len(pl), len(jl)
        out: list[tuple[int, int, int]] = []
        while i < np_ and j < nj_:
            n = min(np_ - i, nj_ - j, 1 << 16)
            eq = pl[i:i + n] == jl[j:j + n]
            k = n if eq.all() else int(np.argmin(eq))
            if k:
                out.append((i, j, k))
                i += k
                j += k
                continue
            # 飛ばした先で一致が長く続く所にする (同じ長さなら飛ばす局数の合計が少ない方)。run 局一致すれば
            # そこで決める。3 局以上続く所がなければ (末尾まで一致して届く短い所を除いて) 位置合わせをやめる
            found = None
            best = (0, 0, None)  # (一致した局数, -飛ばした局数, (di, dj))
            for s_ in range(1, 2 * window + 1):
                for di in range(max(0, s_ - window), min(s_, window) + 1):
                    dj = s_ - di
                    r = min(run, np_ - i - di, nj_ - j - dj)
                    if r <= 0:
                        continue
                    eq2 = pl[i + di:i + di + r] == jl[j + dj:j + dj + r]
                    m = r if eq2.all() else int(np.argmin(eq2))
                    ok = m >= 3 or (m == r and m > 0)
                    if ok and (m, -s_) > best[:2]:
                        best = (m, -s_, (di, dj))
                if best[0] >= run:
                    break
            found = best[2]
            if found is None:
                break
            i += found[0]
            j += found[1]
        return out

    o, j0 = start
    ranges = walk(psv_len, js_len, o, j0)
    if j0 > 0 and o > 0:
        # JSONL の先頭の方は、見つけた所から逆向きに位置合わせする (先頭近くで局が抜けているとき)
        back = walk(psv_len[:o][::-1].copy(), js_len[:j0][::-1].copy(), 0, 0)
        ranges = sorted([(o - a - k, j0 - b - k, k) for a, b, k in back]) + ranges
    if not ranges:
        return empty, empty
    mp = np.concatenate([np.arange(a, a + k, dtype=np.int64) for a, _, k in ranges])
    mj = np.concatenate([np.arange(b, b + k, dtype=np.int64) for _, b, k in ranges])
    return mp, mj


def check_kifu(path: Path, game_len: np.ndarray, probs: Problems) -> dict:
    """kifu-out の JSONL を読み、PSV の各局の局面数と位置合わせして突き合わせる。

    JSONL は 1 局 20KB ほどあり、100 万局を超えると数十 GB になるので、1 行ずつ読む。
    """
    n_lines = 0
    # 1 局ごとの値は array (1 局 8 + 8 + 4 バイト) で持つ (Python の list だと 1 局 100 バイトを超え、数千万局で足りなくなる)
    written = array("i")
    reasons: dict[str, int] = {}
    games = array("q")
    bad_lines: list[str] = []
    n_bad = 0
    bad_rows: list[int] = []  # 読めない行 (空行を除いた行番号、0 から)
    row_of = array("q")  # written[k] の行番号
    row = -1
    complete_bytes = 0
    notes: list[str] = []
    size = path.stat().st_size
    t0 = last_print = time.monotonic()
    done = 0
    with path.open("rb", buffering=1 << 20) as f:
        for lineno, line in enumerate(f, 1):
            done += len(line)
            if size > (1 << 30) and time.monotonic() - last_print >= 1.0:
                last_print = time.monotonic()
                print(f"\r  棋譜の読み込み {done / size:.1%} ({last_print - t0:.0f}s)", end="", file=sys.stderr, flush=True)
            if not line.endswith(b"\n"):
                # 書き込みの途中で止まった最後の行。次に yo_selfplay_psv.py を起動すると自動で切り詰められる
                notes.append("JSONL の最後の行は書きかけなので数えていません (次に yo_selfplay_psv.py を同じ --kifu-out で"
                             "起動すると自動で切り詰めます)")
                break
            complete_bytes = done
            if not line.strip():
                continue
            row += 1
            try:
                game_no, r, w = parse_kifu_line(line)
            except (ValueError, KeyError, TypeError, AttributeError):
                n_bad += 1
                bad_rows.append(row)
                if len(bad_lines) < MAX_SHOW:
                    bad_lines.append(f"{lineno} 行目")
                continue
            n_lines += 1
            written.append(w)
            row_of.append(row)
            games.append(game_no)
            reasons[r] = reasons.get(r, 0) + 1
    if size > (1 << 30):
        print(f"\r  棋譜の読み込み 100.0% ({time.monotonic() - t0:.0f}s)", file=sys.stderr, flush=True)
    probs.add("JSONL に読めない行がある", n_bad, bad_lines)
    wa = np.frombuffer(written, dtype=np.int32).astype(np.int64) if len(written) else np.zeros(0, dtype=np.int64)
    rows = np.frombuffer(row_of, dtype=np.int64).copy() if len(row_of) else np.zeros(0, dtype=np.int64)
    del written, row_of
    ga = np.frombuffer(games, dtype=np.int64) if len(games) else np.zeros(0, dtype=np.int64)
    # 1 局も書き出さなかった対局 (全局面の評価値が取れなかったなど) は PSV に現れないので除いて比べる
    nz = wa > 0
    js_len, js_row = wa[nz], rows[nz]
    n_psv, n_js = len(game_len), len(js_len)
    mp, mj = align_games(game_len, js_len)
    extra_psv = np.zeros(0, dtype=np.int64)  # JSONL のある範囲の中 (と後ろ) で JSONL にない PSV の局
    extra_js = np.zeros(0, dtype=np.int64)  # PSV にない JSONL の局 (js_len の番号)
    head = 0  # JSONL がない PSV の先頭の局数
    if n_js and not len(mp):
        probs.add("PSV と JSONL が対応しません (別の生成のファイルではありませんか)", 1,
                  [f"PSV {n_psv:,} 局 / JSONL {n_js:,} 局"])
        extra_js = np.arange(n_js)
    elif n_js:
        head = int(mp[0])
        m_psv = np.zeros(n_psv, dtype=bool)
        m_psv[mp] = True
        extra_psv = np.nonzero(~m_psv)[0]
        extra_psv = extra_psv[extra_psv >= head]
        m_js = np.zeros(n_js, dtype=bool)
        m_js[mj] = True
        extra_js = np.nonzero(~m_js)[0]
        if head:
            notes.append(f"JSONL の {len(mj):,} 局は PSV の {head + 1:,} 局目以降と一致しました。PSV の先頭 {head:,} 局は"
                         " JSONL にありません (--kifu-out を付けずに生成した分か、別の JSONL に書いた分。"
                         "局面のデータとしては問題ありません)")
        tail_only = len(extra_psv) == 1 and int(extra_psv[0]) == n_psv - 1
        if tail_only:
            # PSV を書いた直後 (JSONL を書く前) や、PSV の書き込みの途中で止めたときに起こる
            notes.append("最後の 1 局が JSONL にありません (書き込みの途中で止めたときに起こります。"
                         f"それより前はすべて一致しています。--fix で取り除けます)")
        elif len(extra_psv):
            probs.add("JSONL のある範囲の中で、JSONL にない局が PSV にある (書き込みの途中で止めた局など)",
                      len(extra_psv), [f"PSV の {int(x) + 1:,} 局目 ({int(game_len[x])} 局面)" for x in extra_psv[:MAX_SHOW]])
        if len(extra_js):
            probs.add("PSV にない局が JSONL にある", len(extra_js),
                      [f"JSONL の {int(js_row[x]) + 1:,} 行目 ({int(js_len[x])} 局面)" for x in extra_js[:MAX_SHOW]])
    dup = len(ga) - len(np.unique(ga))
    return {"lines": n_lines, "written": int(wa.sum()), "reasons": reasons, "dup_games": dup,
            "last_game": int(ga.max()) if len(ga) else None, "notes": notes, "head": head,
            "matched": len(mp), "map_psv": mp, "map_row": js_row[mj] if len(mj) else mj,
            "extra_psv": extra_psv, "extra_rows": js_row[extra_js] if len(extra_js) else extra_js,
            "bad_rows": np.array(bad_rows, dtype=np.int64), "complete_bytes": complete_bytes}


def write_fixed(psv: Path, total: int, game_len: np.ndarray, drop_games: np.ndarray, out_psv: Path,
                kifu: Path | None, drop_rows: np.ndarray, complete_bytes: int, out_kifu: Path | None) -> tuple[int, int]:
    """drop_games の局を除いた PSV と、drop_rows の行を除いた JSONL を書く。書いた (局数, 局面数) を返す。"""
    starts = np.zeros(len(game_len) + 1, dtype=np.int64)
    np.cumsum(game_len, out=starts[1:], dtype=np.int64)
    keep = np.ones(len(game_len), dtype=bool)
    keep[drop_games] = False
    mm = np.memmap(psv, dtype=np.uint8, mode="r", shape=(total, RECORD))
    tmp = out_psv.with_name(out_psv.name + ".tmp")
    n_written = 0
    t0 = last_print = time.monotonic()
    with open(tmp, "wb") as f:
        g, n_g = 0, len(game_len)
        while g < n_g:
            if not keep[g]:
                g += 1
                continue
            h = g
            while h + 1 < n_g and keep[h + 1]:
                h += 1
            a, b = int(starts[g]), int(starts[h + 1])
            for lo in range(a, b, CHUNK):
                hi = min(b, lo + CHUNK)
                f.write(np.asarray(mm[lo:hi]).tobytes())
                n_written += hi - lo
                if time.monotonic() - last_print >= 1.0:
                    last_print = time.monotonic()
                    print(f"\r  PSV の書き出し {n_written / max(1, total):.1%} ({last_print - t0:.0f}s)",
                          end="", file=sys.stderr, flush=True)
            g = h + 1
    if last_print > t0:
        print(file=sys.stderr)
    del mm
    os.replace(tmp, out_psv)
    if kifu is not None and out_kifu is not None:
        drop = set(int(x) for x in drop_rows)
        tmpk = out_kifu.with_name(out_kifu.name + ".tmp")
        with kifu.open("rb", buffering=1 << 20) as fi, open(tmpk, "wb") as fo:
            row = -1
            read = 0
            for line in fi:
                read += len(line)
                if read > complete_bytes:
                    break
                if not line.strip():
                    continue
                row += 1
                if row not in drop:
                    fo.write(line)
        os.replace(tmpk, out_kifu)
    return int(keep.sum()), n_written


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="yo_selfplay_psv.py の PSV (と kifu-out の JSONL) が正常かを調べ、局数を数える",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("psv", type=Path, help="調べる PSV (シャッフル前のもの)")
    p.add_argument("--kifu", type=Path, default=None, help="同じ生成の --kifu-out の JSONL (あれば局ごとに突き合わせる)")
    p.add_argument("--sample", type=int, default=200_000,
                   help="cshogi で局面・指し手を調べる局面数 (無作為抽出)。0 で全局面、-1 で調べない")
    p.add_argument("--seed", type=int, default=0, help="抽出の乱数 seed")
    p.add_argument("--jobs", type=int, default=0, metavar="N",
                   help="局面の検査に使うプロセスの数 (0 なら CPU の数)。調べる局面が "
                        f"{PARALLEL_MIN:,} 以上のときだけ並列にする (結果は 1 プロセスのときと同じ)")
    p.add_argument("--target-games", type=int, default=None, metavar="N",
                   help="目標の局数。あと何局指せばよいかを表示する (yo_selfplay_psv.py の --games は"
                        "「その起動で指す局数」なので、再開するときは残りの局数を --games に渡す)")
    p.add_argument("--fix", action="store_true",
                   help="問題のある局を取り除いた PSV と JSONL を書き出す (元のファイルは変えない。詳しくは先頭の説明)")
    p.add_argument("--fix-psv", type=Path, default=None, metavar="PSV", help="--fix の PSV の出力 (省略時は 元の名前.fixed.psv)")
    p.add_argument("--fix-kifu", type=Path, default=None, metavar="JSONL",
                   help="--fix の JSONL の出力 (省略時は 元の名前.fixed.jsonl)")
    p.add_argument("--force", action="store_true", help="--fix の出力ファイルが既にあっても上書きする")
    p.add_argument("--positions-only", action="store_true",
                   help="対局の続きでない PSV (--output-branch / --output-better の出力など) 用。局数・勝敗の向き・"
                        "次の局面とのつながりを調べず、形式と局面ごとの検査だけをする")
    args = p.parse_args(argv)
    if args.positions_only and (args.kifu is not None or args.fix or args.target_games is not None):
        raise SystemExit("--positions-only は --kifu / --fix / --target-games と一緒には使えません")

    path = args.psv
    if not path.is_file():
        raise SystemExit(f"見つかりません: {path}")
    size = path.stat().st_size
    total = size // RECORD
    probs = Problems(keep_records=args.fix)
    print(f"ファイル: {path}  ({size:,} バイト)")
    if size % RECORD:
        print(f"  注意: 末尾の {size % RECORD} バイトは書きかけのレコードです (生成中なら正常。止めたファイルなら、"
              "次に yo_selfplay_psv.py を同じ --output で起動すると自動で切り詰めます。--fix でも取り除きます)")
    if total == 0:
        print("局面が 1 つもありません")
        return 1

    t0 = time.monotonic()
    need_games = not args.positions_only and (args.kifu is not None or args.fix)
    st = scan(path, total, probs, games=not args.positions_only, keep_games=need_games)
    lens = st["game_len"]
    gs = st["games"]
    n_games = 0 if args.positions_only else gs["n"]
    if need_games and lens is None:
        raise SystemExit("対局の切れ目が多すぎます (1 局の平均が 4 局面未満)。シャッフル後のファイルではありませんか。"
                         "--kifu / --fix はシャッフル前のファイルに使ってください (局面だけ調べるなら --positions-only)")
    print(f"\n局面数   {fmt_n(total)}")
    if args.positions_only:
        print("(--positions-only: 対局の検査はしません)")
    else:
        print(f"局数     {fmt_n(n_games)} (gamePly が前の局面より小さくなった所で区切って数えた)")
    if n_games:
        print(f"1 局の局面数  平均 {gs['sum'] / n_games:.1f} / 最小 {gs['min']} / 最大 {gs['max']}")
        ww, dr, bw = (int(x) for x in gs["res"])
        print(f"勝敗 (局数)   先手勝ち {fmt_n(bw)} ({100 * bw / n_games:.1f}%) / 後手勝ち {fmt_n(ww)} "
              f"({100 * ww / n_games:.1f}%) / 引き分け {fmt_n(dr)} ({100 * dr / n_games:.1f}%)")
    if args.target_games is not None and n_games:
        left = max(0, args.target_games - n_games)
        print(f"目標 {fmt_n(args.target_games)} 局まで あと {fmt_n(left)} 局 (約 {fmt_n(left * gs['sum'] / n_games)} 局面)"
              f" → 再開するときは --games {left}")
    print(f"gamePly       {st['ply_min']} 〜 {st['ply_max']}")
    print(f"評価値        詰みスコア {100 * st['n_mate'] / total:.2f}% / 確定しない詰みなどの上限値 "
          f"{100 * st['n_limit'] / total:.2f}% / それ以外の |score| の平均 {st['score_abs_mean']:.0f}")
    edges, hist = st["hist_edges"], st["hist"]
    labels = [f"{edges[i]}〜{edges[i + 1] - 1}" for i in range(len(edges) - 1)] + ["詰み"]
    print("|score| の分布 " + " / ".join(f"{lb}: {100 * h / total:.1f}%" for lb, h in zip(labels, hist)))

    if args.sample >= 0:
        n_checked = check_positions(path, total, args.sample, probs, args.seed, args.jobs,
                                    chain=not args.positions_only)
        if n_checked < 0:
            print("\n局面の検査: cshogi がないので飛ばしました (pip install cshogi)")
        else:
            print(f"\n局面の検査: {fmt_n(n_checked)} 局面を cshogi で調べました "
                  "(PackedSfen の読み直し / 指し手の合法性" + ("" if args.positions_only else " / 次の局面とのつながり") + ")")

    fix_psv = fix_kifu = None
    if args.fix:
        fix_psv = args.fix_psv or path.with_name(path.stem + ".fixed.psv")
        if args.kifu is not None:
            fix_kifu = args.fix_kifu or args.kifu.with_name(args.kifu.stem + ".fixed.jsonl")
        for o, src in ((fix_psv, path), (fix_kifu, args.kifu)):
            if o is None:
                continue
            if src is not None and o.resolve() == src.resolve():
                raise SystemExit(f"--fix の出力が入力と同じファイルです: {o}")
            if o.exists() and not args.force:
                raise SystemExit(f"--fix の出力ファイルが既にあります (上書きするなら --force): {o}")

    k = None
    if args.kifu is not None:
        if not args.kifu.is_file():
            raise SystemExit(f"見つかりません: {args.kifu}")
        k = check_kifu(args.kifu, lens, probs)
        print(f"\n棋譜 (JSONL): {fmt_n(k['lines'])} 局, 書き出した局面の合計 {fmt_n(k['written'])}, "
              f"最後の局番号 {k['last_game']}")
        print("  終局理由: " + ", ".join(f"{r} {fmt_n(c)}" for r, c in sorted(k["reasons"].items(), key=lambda x: -x[1])))
        if k["dup_games"]:
            print(f"  注意: 同じ局番号が {k['dup_games']} 局分重なっています (古い版で生成を再開した分。"
                  "kifu_convert.py は別名で書き出すので問題ありません)")
        for note in k["notes"]:
            print(f"  注意: {note}")
        if not len(k["extra_psv"]) and not len(k["extra_rows"]) and k["matched"]:
            print(f"  JSONL の {fmt_n(k['matched'])} 局は、PSV の局ごとの局面数とすべて一致しました")

    fixed = False
    if args.fix:
        fixed = run_fix(args, path, size, total, lens, probs, k, fix_psv, fix_kifu)

    print(f"\n({time.monotonic() - t0:.0f} 秒)")
    if not probs:
        print("結果: 問題は見つかりませんでした")
        return 1 if fixed else 0
    print("結果: 問題があります" + (" (修復したファイルを書き出しました)" if fixed else ""))
    for kind, n in probs.counts.items():
        print(f"  - {kind}: {fmt_n(n)} 件")
        for ex in probs.examples.get(kind, []):
            print(f"      {ex}")
    if not args.fix and (probs.any_bad or (k is not None and (len(k["extra_psv"]) or len(k["extra_rows"])))):
        print("  → --fix を付けると、問題のある局を取り除いたファイルを書き出せます")
    return 1


def run_fix(args: argparse.Namespace, path: Path, size: int, total: int, lens: np.ndarray, probs: Problems,
            k: dict | None, fix_psv: Path, fix_kifu: Path | None) -> bool:
    """--fix: 取り除く局と行を決めて書き出す。書き出したら True。"""
    starts = np.zeros(len(lens) + 1, dtype=np.int64)
    np.cumsum(lens, out=starts[1:], dtype=np.int64)
    if probs.too_many:
        print("\n修復 (--fix):")
        print(f"  壊れたレコードが {MAX_BAD_RECORDS:,} を超えたので修復しません。シャッフル後のファイルや、"
              "yo_selfplay_psv.py 以外が書いたファイルではありませんか")
        return False
    bad_rec = np.unique(np.concatenate(probs.bad_records)) if probs.bad_records else np.zeros(0, dtype=np.int64)
    bad_games = np.unique(np.searchsorted(starts, bad_rec, side="right") - 1) if len(bad_rec) else bad_rec
    print("\n修復 (--fix):")
    if len(lens) and len(bad_games) > max(10, len(lens) // 100):
        print(f"  壊れた局が {fmt_n(len(bad_games))} 局 (全体の {100 * len(bad_games) / len(lens):.1f}%) もあるので"
              "修復しません。シャッフル後のファイルや、yo_selfplay_psv.py 以外が書いたファイル (枝分かれの PSV など)"
              " ではありませんか")
        return False
    drop_games = bad_games
    drop_rows = np.zeros(0, dtype=np.int64)
    if k is not None:
        drop_games = np.union1d(drop_games, k["extra_psv"])
        # 取り除く局に対応する JSONL の行も除く
        sel = np.isin(k["map_psv"], bad_games)
        drop_rows = np.union1d(np.union1d(k["extra_rows"], k["bad_rows"]), k["map_row"][sel])
    partial = size % RECORD
    kifu_partial = k is not None and k["complete_bytes"] < args.kifu.stat().st_size
    if not len(drop_games) and not len(drop_rows) and not partial and not kifu_partial:
        print("  取り除くものはありません (ファイルは書き出していません)")
        return False
    print(f"  PSV  : 壊れた局 {fmt_n(len(bad_games))} / JSONL にない局 "
          f"{fmt_n(len(k['extra_psv']) if k is not None else 0)} → 合わせて {fmt_n(len(drop_games))} 局 "
          f"({fmt_n(int(lens[drop_games].sum()) if len(drop_games) else 0)} 局面) を取り除く"
          + (f" / 末尾の書きかけ {partial} バイトを除く" if partial else ""))
    if k is not None:
        print(f"  JSONL: 読めない行 {fmt_n(len(k['bad_rows']))} / PSV にない局 {fmt_n(len(k['extra_rows']))} / "
              f"PSV から取り除く局 {fmt_n(int(sel.sum()))} → {fmt_n(len(drop_rows))} 行を取り除く"
              + (" / 書きかけの最後の行を除く" if kifu_partial else ""))
        if k["head"]:
            print(f"         (JSONL のない PSV の先頭 {fmt_n(k['head'])} 局はそのまま残します)")
    if args.sample > 0 and args.sample < total:
        print(f"  注意: 局面の検査は {fmt_n(args.sample)} 局面だけなので、見つかっていない壊れた局面が残っている"
              "かもしれません (漏れなく調べるなら --sample 0)")
    n_g, n_pos = write_fixed(path, total, lens, drop_games, fix_psv, args.kifu if k is not None else None,
                             drop_rows, k["complete_bytes"] if k is not None else 0, fix_kifu)
    print(f"  書き出しました: {fix_psv} ({fmt_n(n_g)} 局, {fmt_n(n_pos)} 局面)"
          + (f" / {fix_kifu}" if fix_kifu is not None else ""))
    print("  確かめてから元のファイルと差し替えてください: psv_check.py " + str(fix_psv)
          + (f" --kifu {fix_kifu}" if fix_kifu is not None else ""))
    return True


if __name__ == "__main__":
    sys.exit(main())
