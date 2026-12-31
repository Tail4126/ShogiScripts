#!/usr/bin/env python3
"""yo_selfplay_psv.py が書いた PSV (と --kifu-out の JSONL) が正常かを調べ、何局分入っているかを数える。

生成を途中で止めたファイルや、生成中のファイルにも使える (書きかけの末尾は報告して無視する)。
シャッフル後のファイルにも使えるが、その場合は対局の切れ目が分からないので局数と勝敗の向きの検査は意味がない。

調べること
  1. 形式       : サイズが 40 の倍数か / score が ±32000 以内か / game_result が -1・0・1 か /
                  padding が 0 か / gamePly が 1 以上か / 40 バイトすべて 0 のレコードがないか
  2. 対局       : gamePly が前の局面以下になった所を新しい対局の始まりとして局数を数える。
                  1 局の中で、勝敗 (手番側から見た値) の向きが手番と食い違っていないか
                  (先手から見た勝敗が局の途中で変わったら、壊れているか対局の切れ目の見落とし。次の対局が前の対局の
                  終わりより大きい手数から始まると、gamePly だけでは見落とす。--kifu を渡せば見分けられる)
  3. 局面       : 抜き出した局面 (--sample) について、PackedSfen を読み直して同じバイト列に戻るか、
                  記録された指し手がその局面で合法か、指し手を指した局面が次のレコードの局面と一致するか
                  (cshogi が必要。--sample 0 で全局面)。あわせて、手番側の玉に王手がかかっている局面の割合も表示する
                  (BulletOu の skip_in_check で学習に使わない局面。異常ではない)
  4. 棋譜       : --kifu を渡すと、JSONL の各局の「書き出した局面数」と PSV の各局の局面数を位置合わせして突き合わせる
                  (yo_selfplay_psv.py は PSV と JSONL に同じ順で 1 局ずつ書く)。JSONL が PSV の後ろの方だけに
                  対応している (前半を --kifu-out なしで生成した) のは問題にしない。
                  gamePly だけでは 1 局に見えていた続きの局は、ここで分けて数え直す

修復 (--fix)
  問題のある局を取り除いた PSV と JSONL を別のファイルに書き出す (元のファイルは書き換えない)。
    - PSV : 形式の誤りや勝敗の向きの食い違いがある局 / 検査で見つかった壊れた局面を含む局 /
            JSONL のある範囲の中で JSONL にない局 (書き込みの途中で止めた局など) / 末尾の書きかけのレコード
    - JSONL: 読めない行 / 書きかけの最後の行 / PSV にない局 / PSV から取り除いた局
  JSONL がない前半の局 (--kifu-out なしで生成した分) はそのまま残す。
  PSV と JSONL が対応しない (別の生成のファイルを渡した) ときは、何も書き出さない。
  局面の検査は --sample の局面だけなので、壊れた局面を漏れなく取り除くなら --sample 0 にする (時間がかかる)。

対局の続きでない PSV (--positions-only)
  yo_selfplay_psv.py の --output-branch / --output-better の PSV は、1 局面ずつ別の局面なので、対局の検査
  (局数・勝敗の向き・次の局面とのつながり) は意味がない (付けないと「問題があります」と出る)。
  --positions-only を付けると、形式と局面ごとの検査 (PackedSfen の読み直し・指し手の合法性) だけをする。

局面数だけを数える (--count)
  検査はせずに、全局面を数える。シャッフル後の学習用の PSV にも使える。
    --skip-in-check : 手番側の玉に王手がかかっている局面を除く (BulletOu の skip_in_check。cshogi が必要)
    --max-abs V     : |score| が V 以上の局面を除く (BulletOu の score_drop_abs。psv_fit_scale.py の --max-abs と同じ)
  BulletOu は、skip_in_check の局面は読み飛ばして次の局面で埋めるが、score_drop_abs の局面は損失の重みを 0 にするだけで、
  バッチの中の 1 局面として数える。このため、両方を指定したときは「残り」(学習に効く局面) のほかに、王手の局面だけを除いた数
  (positions_per_superbatch を決めるときに使う数) も表示する。
  (SFNNv20 の学習だけは、BulletOu dec8732 から score_drop_abs の局面も読み飛ばすので、「残り」を使う)

使い方
  psv_check.py teacher_gen2.psv
  psv_check.py branch.psv --positions-only
  psv_check.py teacher_gen2.psv --kifu games_gen2.jsonl
  psv_check.py teacher_gen2.psv --sample 0          (全局面を cshogi で検査。時間がかかる)
  psv_check.py teacher_gen2.psv --target-games 1700000   (目標まであと何局かも表示)
  psv_check.py teacher_gen2.psv --kifu games_gen2.jsonl --fix
      → teacher_gen2.fixed.psv と games_gen2.fixed.jsonl に修復したものを書く
  psv_check.py train.psv --count --skip-in-check --max-abs 31753   (学習に使う局面数を数える)

元のファイルは読むだけで書き換えない。問題がなければ終了コード 0、問題があれば 1 (--fix で修復を書き出したときも 1)。

大きな入力 (数十億局面): 局数・1 局の局面数・勝敗は、対局ごとの配列を作らずに数える。対局ごとの配列は
--kifu / --fix のときだけ作る (棋譜の各局の値と合わせて 1 局 40 バイトほど)。壊れたレコードの番号は --fix のときだけ覚える (5,000 万個まで)。
--sample の抜き出しも、抜き出す数に比例するメモリしか使わない。

速さ: 局面の検査は、調べる局面が多いとき (--sample 0 など) は CPU の数だけのプロセスで並列に行う (--jobs)。
PackedSfen の玉の升が壊れている (81 以上) と cshogi がプロセスごと落ちるので、先に調べて「読めない」と報告する。

必要なもの: Python 3.15 (3.10 以降なら動く), ``pip install numpy`` (局面の検査には cshogi)、
同じフォルダの psvlib
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from psvlib.psv_common import (PADDING_OFS, RECORD, RESULT_OFS, SCORE_LIMIT, VALUE_MATE, VALUE_MATE_IN_MAX_PLY,
                               Alignment, Kifu, Progress, align_games, check_flags, check_outputs, copy_games,
                               copy_kifu, is_game_start, looks_shuffled, open_records, plies_of, pool_size, read_kifu,
                               replacing, require_cshogi, sample_indices, scores_of)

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


class GameStats:
    """対局ごとの局面数と、先手から見た勝敗の集計。配列 (lens / results) は keep のときだけ残す。"""

    def __init__(self, keep: bool) -> None:
        self.keep = keep
        self.n = self.total = self.longest = 0
        self.shortest = 1 << 62
        self.wins = np.zeros(3, dtype=np.int64)  # 後手勝ち / 引き分け / 先手勝ち
        self.shuffled = False  # 対局の切れ目が多すぎる (配列が入力と同じくらい大きくなるので、残すのをやめる)
        self._lens: list[np.ndarray] = []
        self._results: list[np.ndarray] = []

    def add(self, lens: np.ndarray, results: np.ndarray) -> None:
        """終わった対局の局面数と、始まった対局の勝敗 (塊の切れ目では数がずれる) を足す。"""
        if len(lens):
            self.n += len(lens)
            self.total += int(lens.sum())
            self.shortest = min(self.shortest, int(lens.min()))
            self.longest = max(self.longest, int(lens.max()))
        self.wins += [int(np.count_nonzero(results == v)) for v in (-1, 0, 1)]
        if self.keep and not self.shuffled:
            if looks_shuffled(self.n, self.total):
                self.shuffled = True
                self._lens.clear()
                self._results.clear()
                return
            self._lens.append(lens.astype(np.int32))
            self._results.append(results.astype(np.int8))

    @property
    def lens(self) -> np.ndarray:
        return np.concatenate(self._lens)

    @property
    def results(self) -> np.ndarray:
        return np.concatenate(self._results)


def black_view(arr: np.ndarray) -> np.ndarray:
    """先手から見た勝敗。PackedSfen の先頭ビット = 手番 (0 = 先手, 1 = 後手)。"""
    res = arr[:, RESULT_OFS].view(np.int8)
    return np.where(arr[:, 0] & 1, -res, res)


def scan(path: Path, total: int, probs: Problems, keep_games: bool) -> dict:
    """全レコードを numpy で調べ、形式の問題を probs に足し、対局の集計などを返す。

    対局ごとの配列は keep_games のときだけ作る。作らないときのメモリは、入力の大きさによらない。
    勝敗の向きが局の途中で変わった所 (flips) は、棋譜で切れ目の見落としを除いてから問題にするので、ここでは返すだけ。
    """
    mm = open_records(path, total)
    games = GameStats(keep_games)
    n_flips = 0
    flips: list[np.ndarray] = []  # 勝敗の向きが変わった局面の番号 (keep_games でなければ、例の分だけ)
    max_flips = MAX_BAD_RECORDS + 1 if keep_games else MAX_SHOW
    n_mate = n_limit = 0
    score_abs_sum = 0.0
    hist_edges = np.array([0, 100, 300, 600, 1000, 1500, 2000, 3000, VALUE_MATE_IN_MAX_PLY])
    hist = np.zeros(len(hist_edges), dtype=np.int64)
    ply_min, ply_max = 1 << 30, 0
    prev_ply = prev_bv = None  # 前の塊の最後の gamePly と、先手から見た勝敗
    run = 0  # 前の塊から続いている対局の局面数
    prog = Progress("形式の検査")
    for start in range(0, total, CHUNK):
        a = np.ascontiguousarray(mm[start:start + CHUNK])
        n = len(a)
        absd = np.abs(scores_of(a).astype(np.int32))
        ply = plies_of(a)
        res = a[:, RESULT_OFS].view(np.int8)

        def bad(kind: str, mask: np.ndarray) -> None:
            nz = np.flatnonzero(mask)
            probs.add_records(start + nz)
            probs.add(kind, len(nz), [f"局面 {start + int(i):,}" for i in nz[:MAX_SHOW]])

        bad(f"score が ±{VALUE_MATE} を超えている", absd > VALUE_MATE)
        bad("game_result が -1・0・1 以外", (res < -1) | (res > 1))
        bad("padding (40 バイト目) が 0 でない", a[:, PADDING_OFS] != 0)
        # 40 バイトすべて 0 のレコードは、書き出しの途中で止まったファイルなどにできる (BulletOu 5fc250e 以降は
        # 学習で無視して WARN を出す)。gamePly も 0 なので、下の「gamePly が 0」とは分けて数える
        zero = ~a.any(axis=1)
        bad("40 バイトすべて 0 のレコード", zero)
        bad("gamePly が 0", (ply == 0) & ~zero)

        n_mate += int(np.count_nonzero(absd >= VALUE_MATE_IN_MAX_PLY))
        n_limit += int(np.count_nonzero(absd == SCORE_LIMIT))
        score_abs_sum += float(absd[absd < SCORE_LIMIT].sum())
        hist += np.bincount(np.searchsorted(hist_edges, absd, side="right") - 1, minlength=len(hist_edges))
        ply_min = min(ply_min, int(ply.min()))
        ply_max = max(ply_max, int(ply.max()))

        is_start = is_game_start(ply, prev_ply)
        bv = black_view(a)
        flip = np.empty(n, dtype=bool)  # 1 局の中では「先手から見た勝敗」が一定のはず
        flip[0] = prev_bv is not None and int(bv[0]) != prev_bv
        np.not_equal(bv[1:], bv[:-1], out=flip[1:])
        flip &= ~is_start
        found = np.flatnonzero(flip) + start
        if n_flips < max_flips and len(found):
            flips.append(found[:max_flips - n_flips])
        n_flips += len(found)

        starts = np.flatnonzero(is_start)
        if len(starts):
            carried = run + int(starts[0])  # 続いていた対局は、この塊の最初の切れ目まで
            lens = np.diff(starts)          # この塊の中で終わった対局
            games.add(np.concatenate(([carried], lens)) if carried else lens, bv[starts])
            run = n - int(starts[-1])       # 最後の切れ目から始まった対局は、次の塊へ続く
        else:
            run += n
        prev_ply, prev_bv = int(ply[-1]), int(bv[-1])
        prog.update((start + n) / total)
    prog.close()
    games.add(np.array([run], dtype=np.int64), np.zeros(0, dtype=np.int8))
    return {
        "games": games, "n_flips": n_flips, "flips": np.concatenate(flips) if flips else np.zeros(0, dtype=np.int64),
        "n_mate": n_mate, "n_limit": n_limit, "score_abs_mean": score_abs_sum / max(1, total - n_mate - n_limit),
        "hist": hist, "hist_edges": hist_edges, "ply_min": ply_min, "ply_max": ply_max,
    }


def legal_psv_move(board, m16: int) -> int:
    """PSV の指し手 (やねうら王の Move16) がこの局面の合法手なら cshogi の指し手、そうでなければ 0。

    board.legal_moves (cshogi の LegalAll) に含まれるかと同じ判定を、cshogi の is_legal と、is_legal が見ない条件
    (行き所のない駒・成れない成り・駒打ちの駒種・升の範囲) の確認で行う (合法手の集合を作る方法の約 1/10 の時間)。
    範囲外の升を cshogi に渡さないので、壊れたレコードでも安全に調べられる。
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


CHECK_BLOCK = 1 << 16  # 局面の検査で 1 回に (1 つのプロセスが) 調べる局面数
PARALLEL_MIN = 1 << 19  # この局面数以上を調べるときだけ複数のプロセスで並列に調べる


def run_blocks(func: Callable[..., tuple], tasks: list[tuple], sizes: list[int], jobs: int, label: str) -> list[tuple]:
    """func(*task) を順に、または (局面が多いとき) 並列に呼び、結果を tasks と同じ順で返す。sizes は進み具合の表示用。"""
    n = sum(sizes)
    n_jobs = min(pool_size(jobs), len(tasks))
    t0 = last_print = time.monotonic()
    results: list[tuple] = [()] * len(tasks)
    done = 0

    def show(force: bool = False) -> None:
        nonlocal last_print
        if force or time.monotonic() - last_print >= 1.0:
            last_print = time.monotonic()
            print(f"\r  {label} {100 * done / max(1, n):5.1f}% ({last_print - t0:.0f}s)", end="", file=sys.stderr)

    if n_jobs > 1 and n >= PARALLEL_MIN:
        print(f"  {label}: {n_jobs} プロセスで並列に調べます", file=sys.stderr)
        with ProcessPoolExecutor(n_jobs) as ex:
            futs = {ex.submit(func, *task): k for k, task in enumerate(tasks)}
            for fut in as_completed(futs):
                k = futs[fut]
                results[k] = fut.result()
                done += sizes[k]
                show()
    else:
        for k, task in enumerate(tasks):
            results[k] = func(*task)
            done += sizes[k]
            show()
    if last_print > t0:
        show(force=True)
        print(file=sys.stderr)
    return results


def check_block(path: str, total: int, start: int, stop: int, idx: np.ndarray | None, chain: bool = True,
                split_points: frozenset[int] = frozenset()) -> tuple:
    """局面 idx (None なら start..stop-1 の全部) を cshogi で調べる (並列に呼ばれる)。

    chain なら、指し手を指した局面が次のレコードの局面と一致するかも調べる。split_points は、手数が続いていても
    別の対局の始まりだと分かっている局面の番号 (check_kifu)。

    戻り値: (種類ごとの件数, 種類ごとの例 (MAX_SHOW 件まで), 壊れたレコードの番号, 王手がかかっている局面の数)
    """
    import cshogi

    mm = open_records(Path(path), total)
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
    n_in_check = 0
    for k, i in enumerate(idx_l):
        o = 40 * k
        ps = rb[o:o + 32]
        inmv[:] = ps
        try:
            # 玉の升 (先頭から 2〜8 bit 目と 9〜15 bit 目) が 81 以上だと cshogi がプロセスごと落ちる
            # ので、先に調べて読めない局面にする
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
        n_in_check += board.is_check()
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
        if chain and i + 1 < total and i + 1 not in split_points and nb[o + 36] | (nb[o + 37] << 8) == (rb[o + 36] | (rb[o + 37] << 8)) + 1:
            push(move)
            to_psfen(out)
            if out.tobytes() != nb[o:o + 32]:
                cnt["next"] += 1
                bad.append(i)
                if len(ex["next"]) < MAX_SHOW:
                    ex["next"].append(f"局面 {i:,} → {i + 1:,}")
    return cnt, ex, np.array(bad, dtype=np.int64), n_in_check


def check_positions(path: Path, total: int, sample: int, probs: Problems, seed: int, jobs: int = 0,
                    chain: bool = True, split_points: np.ndarray | None = None) -> tuple[int, int]:
    """抜き出した局面を cshogi で調べる。(調べた局面数, そのうち王手がかかっている局面の数) を返す (cshogi がなければ (-1, 0))。

    調べる局面が多いとき (--sample 0 など) は、jobs 個 (0 なら CPU の数) のプロセスで並列に調べる。
    結果 (件数・例・修復で取り除く局) は 1 つのプロセスで調べたときと同じ。
    """
    try:
        import cshogi  # noqa: F401
    except ImportError:
        return -1, 0
    if sample <= 0 or sample >= total:
        n = total
        tasks = [(a, min(total, a + CHECK_BLOCK), None) for a in range(0, total, CHECK_BLOCK)]
    else:
        sel = sample_indices(total, sample, np.random.default_rng(seed))
        n = len(sel)
        tasks = [(0, 0, sel[a:a + CHECK_BLOCK]) for a in range(0, n, CHECK_BLOCK)]
    splits = np.zeros(0, dtype=np.int64) if split_points is None else split_points

    def args_of(task: tuple) -> tuple:
        a, b, s = task
        lo, hi = (a, b) if s is None else (int(s[0]), int(s[-1]) + 1)
        near = splits[np.searchsorted(splits, lo):np.searchsorted(splits, hi, side="right")]
        return str(path), total, a, b, s, chain, frozenset(near.tolist())

    sizes = [(b - a) if s is None else len(s) for a, b, s in tasks]
    results = run_blocks(check_block, [args_of(task) for task in tasks], sizes, jobs, "局面の検査")
    cnt = {"bad": 0, "rt": 0, "ill": 0, "next": 0}
    ex_all: dict[str, list[str]] = {k: [] for k in cnt}
    n_in_check = 0
    for c, e, bad, m in results:
        n_in_check += m
        for key in cnt:
            cnt[key] += c[key]
            ex_all[key].extend(e[key][: MAX_SHOW - len(ex_all[key])])
        probs.add_records(bad)
    probs.add("PackedSfen として読めない", cnt["bad"], ex_all["bad"])
    probs.add("PackedSfen を読み直すと別のバイト列になる", cnt["rt"], ex_all["rt"])
    probs.add("記録された指し手がその局面で合法でない", cnt["ill"], ex_all["ill"])
    probs.add("指し手を指した局面が次のレコードの局面と違う", cnt["next"], ex_all["next"])
    return n, n_in_check


def count_block(path: str, total: int, start: int, stop: int, max_abs: int | None, in_check: bool) -> tuple[int, ...]:
    """局面 start..stop-1 を数える (並列に呼ばれる)。

    戻り値: (|score| >= max_abs の局面, 王手の局面, その両方の局面, 読めない局面)。前の 3 つに、読めない局面は入れない。
    読めない局面は、40 バイトすべて 0 のレコードと、(in_check のときだけ分かる) PackedSfen として読めない局面。
    """
    a = np.array(open_records(Path(path), total)[start:stop])
    readable = a.any(axis=1)
    big = np.zeros(len(a), dtype=bool) if max_abs is None else np.abs(scores_of(a).astype(np.int32)) >= max_abs
    check = np.zeros(len(a), dtype=bool)
    if in_check:
        check, ok = check_flags(a)
        readable &= ok
    big &= readable
    return tuple(int(np.count_nonzero(m)) for m in (big, check, big & check, ~readable))


def count_positions(path: Path, total: int, max_abs: int | None, in_check: bool, jobs: int) -> int:
    """--count: 条件に合う局面を除いた局面数を表示する。戻り値は終了コード。"""
    if in_check:
        require_cshogi("--skip-in-check")
    ranges = [(a, min(total, a + CHECK_BLOCK)) for a in range(0, total, CHECK_BLOCK)]
    results = run_blocks(count_block, [(str(path), total, a, b, max_abs, in_check) for a, b in ranges],
                         [b - a for a, b in ranges], jobs, "局面を数える")
    n_big, n_check, n_both, n_bad = (sum(x) for x in zip(*results))

    def line(label: str, n: int) -> None:
        print(f"  {label}: {fmt_n(n)} 局面 ({100 * n / total:.2f}%)")

    print(f"\n局面数   {fmt_n(total)}")
    if max_abs is not None or in_check or n_bad:
        print("除く局面")
    if max_abs is not None:
        line(f"|score| >= {max_abs}", n_big)
    if in_check:
        line("王手", n_check)
    if max_abs is not None and in_check:
        line("上の 2 つの両方", n_both)
    if n_bad:
        line("読めない局面 (壊れているので数えない)", n_bad)
    rest = total - n_bad - n_big - n_check + n_both
    print(f"残り     {fmt_n(rest)} ({100 * rest / total:.2f}%)")
    if max_abs is not None:
        n_read = total - n_bad - n_check
        print(f"\nBulletOu が PSV を 1 回読むときの局面数   {fmt_n(n_read)}"
              + (" (王手の局面だけを除いた数)" if in_check else ""))
        print("  score_drop_abs の局面は、重み 0 でバッチに入ります。positions_per_superbatch はこの数から決めてください")
        print("  (SFNNv20 の学習では score_drop_abs の局面も読み飛ばすので、「残り」の数から決めます)")
    if n_bad:
        print("\n壊れた局面があります。--count を付けずに調べてください")
    return 1 if n_bad else 0


class KifuCheck:
    """--kifu-out の JSONL を、PSV の各局の局面数と位置合わせして突き合わせた結果。"""

    def __init__(self, path: Path, game_len: np.ndarray, probs: Problems) -> None:
        self.path = path
        self.kifu: Kifu = read_kifu(path, max_bad_lines=MAX_SHOW)
        k = self.kifu
        self.notes: list[str] = []
        if k.partial:
            # 書き込みの途中で止まった最後の行
            self.notes.append("JSONL の最後の行は書きかけなので数えていません (次に yo_selfplay_psv.py を同じ --kifu-out で"
                              "起動すると自動で切り詰めます)")
        probs.add("JSONL に読めない行がある", len(k.bad_rows), [f"{x} 行目" for x in k.bad_lines])
        # 1 局も書き出さなかった対局 (全局面の評価値が取れなかったなど) は PSV に現れないので除いて比べる
        self.js = js = np.flatnonzero(k.written > 0).astype(np.int32)  # 突き合わせる局の番号 (k.written の添字)
        js_len = k.written[js]
        self.al: Alignment = align_games(game_len, js_len)
        al = self.al
        n_psv, n_js, n_ok = len(al.lens), len(js), len(al.psv)
        self.extra_psv = np.zeros(0, dtype=np.int64)  # JSONL のある範囲の中 (と後ろ) で JSONL にない PSV の局
        self.extra_rows = np.zeros(0, dtype=np.int64)  # PSV にない JSONL の局の行番号
        self.head = 0  # JSONL がない PSV の先頭の局数
        # 局面数がたまたま同じ局が少しだけあっても、対応しているとはみなさない
        self.unrelated = n_js > 0 and 2 * n_ok < min(n_psv, n_js)
        if self.unrelated:
            probs.add("PSV と JSONL が対応しません (別の生成のファイルではありませんか)", 1,
                      [f"PSV {n_psv:,} 局 / JSONL {n_js:,} 局" + (f" (局面数の並びが合ったのは {n_ok:,} 局だけ)" if n_ok else "")])
            self.al = Alignment(np.ones(len(game_len), dtype=np.int32), game_len, al.psv[:0], al.js[:0])
            return
        if not n_js:
            return
        if al.n_merged:
            self.notes.append(f"続けて書かれていて gamePly だけでは 1 局に見える所が {al.n_merged:,} か所あったので、"
                              "JSONL を見て分けました (問題ではありません)")
        self.head = head = int(al.psv[0])
        extra = np.ones(n_psv, dtype=bool)
        extra[:head] = extra[al.psv] = False
        self.extra_psv = np.flatnonzero(extra)
        extra = np.ones(n_js, dtype=bool)
        extra[al.js] = False
        extra_js = np.flatnonzero(extra)
        self.extra_rows = k.rows(js[extra_js])
        if head:
            self.notes.append(f"JSONL の {n_ok:,} 局は PSV の {head + 1:,} 局目以降と一致しました。PSV の先頭 {head:,} 局は"
                              " JSONL にありません (--kifu-out を付けずに生成した分か、別の JSONL に書いた分。"
                              "局面のデータとしては問題ありません)")
        if len(self.extra_psv) == 1 and int(self.extra_psv[0]) == n_psv - 1:
            # PSV を書いた直後 (JSONL を書く前) や、PSV の書き込みの途中で止めたときに起こる
            self.notes.append("最後の 1 局が JSONL にありません (書き込みの途中で止めたときに起こります。"
                              "それより前はすべて一致しています。--fix で取り除けます)")
        else:
            probs.add("JSONL のある範囲の中で、JSONL にない局が PSV にある (書き込みの途中で止めた局など)", len(self.extra_psv),
                      [f"PSV の {int(x) + 1:,} 局目 ({int(al.lens[x])} 局面)" for x in self.extra_psv[:MAX_SHOW]])
        probs.add("PSV にない局が JSONL にある", len(extra_js),
                  [f"JSONL の {int(row) + 1:,} 行目 ({int(js_len[x])} 局面)"
                   for row, x in zip(self.extra_rows[:MAX_SHOW], extra_js)])

    @property
    def has_extra(self) -> bool:
        return bool(len(self.extra_psv) or len(self.extra_rows))

    def rows_of(self, games: np.ndarray) -> np.ndarray:
        """PSV の局 (分けた後の番号) に対応する JSONL の行番号。"""
        return self.kifu.rows(self.js[self.al.js[np.isin(self.al.psv, games)]])

    def report(self) -> None:
        k = self.kifu
        reasons = np.bincount(k.reason, minlength=len(k.reason_names)).tolist()
        last = f"{int(k.game_no.max())}" if len(k.game_no) else "なし"
        print(f"\n棋譜 (JSONL): {fmt_n(len(k.written))} 局, 書き出した局面の合計 {fmt_n(k.written.sum(dtype=np.int64))}, 最後の局番号 {last}")
        print("  終局理由: " + ", ".join(f"{r} {fmt_n(c)}" for r, c in sorted(zip(k.reason_names, reasons), key=lambda x: -x[1])))
        n_dup = len(k.game_no) - len(np.unique(k.game_no))
        if n_dup:
            print(f"  注意: 同じ局番号が {n_dup} 局分重なっています (古い版で生成を再開した分。"
                  "kifu_convert.py は別名で書き出すので問題ありません)")
        for note in self.notes:
            print(f"  注意: {note}")
        if not self.has_extra and len(self.al.psv):
            print(f"  JSONL の {fmt_n(len(self.al.psv))} 局は、PSV の局ごとの局面数とすべて一致しました")


def split_games(path: Path, total: int, games: GameStats, al: Alignment) -> GameStats:
    """棋譜を見て分けた対局に合わせて、対局の集計を作り直す。"""
    points = al.split_points()
    results = np.repeat(games.results, al.parts)
    results[np.searchsorted(np.cumsum(al.lens, dtype=np.int64) - al.lens, points)] = black_view(np.asarray(open_records(path, total)[points]))
    out = GameStats(keep=True)
    out.add(al.lens, results)
    return out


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
    c = p.add_argument_group("局面数だけを数える")
    c.add_argument("--count", action="store_true",
                   help="検査はせずに、全局面を数える (--sample は使わない)。次の 2 つで、除く局面を指定できる")
    c.add_argument("--skip-in-check", action="store_true",
                   help="--count で、王手がかかっている局面を除く (BulletOu の skip_in_check。cshogi が必要)")
    c.add_argument("--max-abs", type=int, default=None, metavar="V",
                   help="--count で、|score| が V 以上の局面を除く (BulletOu の score_drop_abs と同じ値を指定する)")
    args = p.parse_args(argv)
    if not args.count and (args.skip_in_check or args.max_abs is not None):
        raise SystemExit("--skip-in-check / --max-abs は --count と一緒に使ってください")
    if args.count and (args.kifu is not None or args.fix or args.target_games is not None):
        raise SystemExit("--count は --kifu / --fix / --target-games と一緒には使えません")
    if args.max_abs is not None and args.max_abs < 1:
        raise SystemExit("--max-abs は 1 以上にしてください")
    if args.positions_only and (args.kifu is not None or args.fix or args.target_games is not None):
        raise SystemExit("--positions-only は --kifu / --fix / --target-games と一緒には使えません")

    path = args.psv
    for f in (path, args.kifu):
        if f is not None and not f.is_file():
            raise SystemExit(f"見つかりません: {f}")
    fix_psv = fix_kifu = None
    if args.fix:  # 長い検査をしてから止まらないように、先に確かめる
        fix_psv = args.fix_psv or path.with_name(path.stem + ".fixed.psv")
        if args.kifu is not None:
            fix_kifu = args.fix_kifu or args.kifu.with_name(args.kifu.stem + ".fixed.jsonl")
        check_outputs([fix_psv, fix_kifu], [path, args.kifu], args.force)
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
    if args.count:
        return count_positions(path, total, args.max_abs, args.skip_in_check, args.jobs)

    t0 = time.monotonic()
    need_games = args.kifu is not None or args.fix
    st = scan(path, total, probs, need_games)
    games: GameStats = st["games"]
    if need_games and games.shuffled:
        raise SystemExit("対局の切れ目が多すぎます (1 局の平均が 4 局面未満)。シャッフル後のファイルではありませんか。"
                         "--kifu / --fix はシャッフル前のファイルに使ってください (局面だけ調べるなら --positions-only)")
    k = None
    split_points = None
    n_flips, flips = st["n_flips"], st["flips"]
    if args.kifu is not None:
        k = KifuCheck(args.kifu, games.lens, probs)
        if k.al.n_merged:
            split_points = k.al.split_points()
            games = split_games(path, total, games, k.al)
            if n_flips == len(flips):
                flips = flips[~np.isin(flips, split_points)]
                n_flips = len(flips)
    if not args.positions_only:
        probs.add_records(flips if args.fix else flips[:1])
        probs.add("1 局の中で勝敗の向きが変わっている (壊れているか、対局の切れ目の見落とし)", n_flips,
                  [f"局面 {int(i):,}" for i in flips[:MAX_SHOW]])
    n_games = 0 if args.positions_only else games.n
    print(f"\n局面数   {fmt_n(total)}")
    if args.positions_only:
        print("(--positions-only: 対局の検査はしません)")
    else:
        print(f"局数     {fmt_n(n_games)} (gamePly が前の局面以下になった所で区切って数えた)")
    if n_games:
        print(f"1 局の局面数  平均 {games.total / n_games:.1f} / 最小 {games.shortest} / 最大 {games.longest}")
        ww, dr, bw = games.wins.tolist()
        print(f"勝敗 (局数)   先手勝ち {fmt_n(bw)} ({100 * bw / n_games:.1f}%) / 後手勝ち {fmt_n(ww)} "
              f"({100 * ww / n_games:.1f}%) / 引き分け {fmt_n(dr)} ({100 * dr / n_games:.1f}%)")
    if args.target_games is not None and n_games:
        left = max(0, args.target_games - n_games)
        print(f"目標 {fmt_n(args.target_games)} 局まで あと {fmt_n(left)} 局 (約 {fmt_n(left * games.total / n_games)} 局面)"
              f" → 再開するときは --games {left}")
    print(f"gamePly       {st['ply_min']} 〜 {st['ply_max']}")
    print(f"評価値        詰みスコア {100 * st['n_mate'] / total:.2f}% / 確定しない詰みなどの上限値 "
          f"{100 * st['n_limit'] / total:.2f}% / それ以外の |score| の平均 {st['score_abs_mean']:.0f}")
    edges, hist = st["hist_edges"], st["hist"]
    labels = [f"{edges[i]}〜{edges[i + 1] - 1}" for i in range(len(edges) - 1)] + ["詰み"]
    print("|score| の分布 " + " / ".join(f"{lb}: {100 * h / total:.1f}%" for lb, h in zip(labels, hist)))

    if args.sample >= 0:
        n_checked, n_in_check = check_positions(path, total, args.sample, probs, args.seed, args.jobs,
                                                not args.positions_only, split_points)
        if n_checked < 0:
            print("\n局面の検査: cshogi がないので飛ばしました (pip install cshogi)")
        else:
            print(f"\n局面の検査: {fmt_n(n_checked)} 局面を cshogi で調べました "
                  "(PackedSfen の読み直し / 指し手の合法性" + ("" if args.positions_only else " / 次の局面とのつながり") + ")")
            print(f"王手の局面    {100 * n_in_check / max(1, n_checked):.2f}% ({fmt_n(n_in_check)} / {fmt_n(n_checked)} 局面。"
                  "BulletOu の skip_in_check で学習に使わない分)")

    if k is not None:
        k.report()
    fixed = args.fix and run_fix(args, path, size, total, games.lens, probs, k, fix_psv, fix_kifu)

    print(f"\n({time.monotonic() - t0:.0f} 秒)")
    if not probs:
        print("結果: 問題は見つかりませんでした")
        return 1 if fixed else 0
    print("結果: 問題があります" + (" (修復したファイルを書き出しました)" if fixed else ""))
    for kind, n in probs.counts.items():
        print(f"  - {kind}: {fmt_n(n)} 件")
        for ex in probs.examples.get(kind, []):
            print(f"      {ex}")
    if not args.fix and (k is None or not k.unrelated) and (probs.any_bad or (k is not None and k.has_extra)):
        print("  → --fix を付けると、問題のある局を取り除いたファイルを書き出せます")
    return 1


def run_fix(args: argparse.Namespace, path: Path, size: int, total: int, lens: np.ndarray, probs: Problems,
            k: KifuCheck | None, fix_psv: Path, fix_kifu: Path | None) -> bool:
    """--fix: 取り除く局と行を決めて書き出す。書き出したら True。"""
    print("\n修復 (--fix):")
    if k is not None and k.unrelated:
        print("  PSV と JSONL が対応しないので修復しません (何も書き出していません)。同じ生成の JSONL を --kifu に渡すか、"
              "--kifu を付けずに PSV だけを修復してください")
        return False
    if probs.too_many:
        print(f"  壊れたレコードが {MAX_BAD_RECORDS:,} を超えたので修復しません。シャッフル後のファイルや、"
              "yo_selfplay_psv.py 以外が書いたファイルではありませんか")
        return False
    starts = np.concatenate(([0], np.cumsum(lens, dtype=np.int64)))
    bad_rec = np.unique(np.concatenate([np.zeros(0, dtype=np.int64), *probs.bad_records]))
    bad_games = np.unique(np.searchsorted(starts, bad_rec, side="right") - 1)
    if len(bad_games) > max(10, len(lens) // 100):
        print(f"  壊れた局が {fmt_n(len(bad_games))} 局 (全体の {100 * len(bad_games) / len(lens):.1f}%) もあるので"
              "修復しません。シャッフル後のファイルや、yo_selfplay_psv.py 以外が書いたファイル (枝分かれの PSV など)"
              " ではありませんか")
        return False
    drop_games = bad_games
    drop_rows = bad_game_rows = np.zeros(0, dtype=np.int64)
    if k is not None:
        drop_games = np.union1d(bad_games, k.extra_psv)
        bad_game_rows = k.rows_of(bad_games)  # 取り除く局に対応する JSONL の行も除く
        drop_rows = np.unique(np.concatenate([k.extra_rows, k.kifu.bad_rows, bad_game_rows]))
    partial = size % RECORD
    kifu_partial = k is not None and k.kifu.partial
    if not len(drop_games) and not len(drop_rows) and not partial and not kifu_partial:
        print("  取り除くものはありません (ファイルは書き出していません)")
        return False
    print(f"  PSV  : 壊れた局 {fmt_n(len(bad_games))} / JSONL にない局 "
          f"{fmt_n(len(k.extra_psv) if k is not None else 0)} → 合わせて {fmt_n(len(drop_games))} 局 "
          f"({fmt_n(int(lens[drop_games].sum()))} 局面) を取り除く"
          + (f" / 末尾の書きかけ {partial} バイトを除く" if partial else ""))
    if k is not None:
        print(f"  JSONL: 読めない行 {fmt_n(len(k.kifu.bad_rows))} / PSV にない局 {fmt_n(len(k.extra_rows))} / "
              f"PSV から取り除く局 {fmt_n(len(bad_game_rows))} → {fmt_n(len(drop_rows))} 行を取り除く"
              + (" / 書きかけの最後の行を除く" if kifu_partial else ""))
        if k.head:
            print(f"         (JSONL のない PSV の先頭 {fmt_n(k.head)} 局はそのまま残します)")
    if 0 < args.sample < total:
        print(f"  注意: 局面の検査は {fmt_n(args.sample)} 局面だけなので、見つかっていない壊れた局面が残っている"
              "かもしれません (漏れなく調べるなら --sample 0)")
    keep = np.ones(len(lens), dtype=bool)
    keep[drop_games] = False
    with replacing(fix_psv) as tmp:
        with open(tmp, "wb") as f:
            n_pos = copy_games(open_records(path, total), starts, keep, f, "PSV の書き出し")
        if k is not None and fix_kifu is not None:
            # 片方だけが新しくならないよう、JSONL を書き終えてから PSV を置き換える
            copy_kifu(k.path, fix_kifu, drop_rows, k.kifu.complete_bytes)
    print(f"  書き出しました: {fix_psv} ({fmt_n(int(keep.sum()))} 局, {fmt_n(n_pos)} 局面)"
          + (f" / {fix_kifu}" if fix_kifu is not None else ""))
    print("  確かめてから元のファイルと差し替えてください: psv_check.py " + str(fix_psv)
          + (f" --kifu {fix_kifu}" if fix_kifu is not None else ""))
    return True


if __name__ == "__main__":
    sys.exit(main())
