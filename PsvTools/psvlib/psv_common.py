#!/usr/bin/env python3
"""psv_*.py で共通に使う部品 (これだけを実行しても何もしない)。

psv_check.py / psv_drop_maxmoves.py / psv_split.py / psv_exclude.py / psv_shuffle.py / psv_dup_stats.py /
psv_fit_scale.py / psv_rescore.py / yo_selfplay_psv.py / kifu_formats.py / selfplay_match.py と、OrderTools のスクリプトが読み込む。

  1. レコードの形      40 バイトのどこに何があるか
  2. 入力              ファイルの一覧・ワイルドカード・書きかけの末尾の扱い
  3. 出力              上書きの確認、途中で止めても書きかけを残さない書き出し、ディスクの空きの確認
  4. 対局の切れ目      gamePly からの判定、棋譜 (JSONL) の読み込みと位置合わせ
  5. 同じ局面のまとめ  PackedSfen のハッシュと並べ替え
  6. 外部処理          メモリに入らない入力を、一時ファイル (バケット) に分けて処理する
  7. 中断と再開        Ctrl+C の扱いと、進み具合のファイルの保存
  8. そのほか          時間の表示、JSON に書けない値の扱い
"""

from __future__ import annotations

import contextlib
import datetime
import glob
import json
import logging
import math
import os
import re
import shutil
import signal
import sys
import tempfile
import threading
import time
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Callable, Iterable, Iterator

import numpy as np

log = logging.getLogger("psv_common")

# ---------------------------------------------------------------- 1. レコードの形

RECORD = 40       # PackedSfenValue 1 件のバイト数
SFEN_BYTES = 32   # 先頭の PackedSfen のバイト数
SCORE_OFS = 32    # 評価値 (int16、手番側から見た値)
PLY_OFS = 36      # gamePly (uint16)
RESULT_OFS = 38   # game_result (int8: 1 勝ち / 0 引き分け / -1 負け。手番側から見た値)
PADDING_OFS = 39  # 未使用 (0)

VALUE_MATE = 32000
VALUE_MATE_IN_MAX_PLY = VALUE_MATE - 246  # やねうら王: |score| がこれ以上なら詰みスコア
SCORE_LIMIT = VALUE_MATE_IN_MAX_PLY - 1   # 生成スクリプトが「確定しない詰み」などに書く上限値


def scores_of(arr: np.ndarray) -> np.ndarray:
    """(n, 40) uint8 のレコードの評価値 (int16)。"""
    return np.ascontiguousarray(arr[:, SCORE_OFS:SCORE_OFS + 2]).view("<i2").ravel()


def plies_of(arr: np.ndarray) -> np.ndarray:
    """(n, 40) uint8 のレコードの gamePly (uint16)。"""
    return np.ascontiguousarray(arr[:, PLY_OFS:PLY_OFS + 2]).view("<u2").ravel()


def record_words(arr: np.ndarray) -> np.ndarray:
    """(n, 40) uint8 のレコードを (n, 5) の uint64 として見る (連続ならコピーなし)。先頭 4 列が PackedSfen。"""
    return np.ascontiguousarray(arr).view("<u8")


def open_records(path: Path, total: int) -> np.memmap:
    """先頭から total レコードを (total, 40) の memmap で開く (生成中で伸びていても、書きかけの末尾を読まない)。"""
    return np.memmap(path, dtype=np.uint8, mode="r", shape=(total, RECORD))


def king_ok(arr: np.ndarray) -> np.ndarray:
    """(n, 40) uint8 のレコードの、玉の升 (PackedSfen の 2〜8 bit 目と 9〜15 bit 目) が 81 未満か。

    81 以上の局面を cshogi に渡すと、Python ごと落ちる。
    """
    return ((arr[:, 0] >> 1) < 81) & ((arr[:, 1] & 0x7F) < 81)


def require_cshogi(option: str) -> None:
    """option に cshogi が要ることを、長い処理を始める前に確かめる。"""
    try:
        import cshogi  # noqa: F401
    except ImportError:
        raise SystemExit(f"{option} には cshogi が必要です (pip install cshogi)") from None


def check_flags(sfens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """PackedSfen (n, 32 以上) の局面ごとに、(手番側の玉に王手がかかっているか, 読めるか) を cshogi で調べる。

    別のプロセスからも呼ぶ。読めない局面 (玉の升が範囲外・40 バイトすべて 0 など) は、王手でないとする。
    """
    import cshogi

    board = cshogi.Board()
    set_psfen, is_check = board.set_psfen, board.is_check
    check = np.zeros(len(sfens), dtype=bool)
    readable = king_ok(sfens) & ((sfens[:, 0] >> 1) != (sfens[:, 1] & 0x7F))  # 玉が 2 つとも同じ升 (すべて 0 など) は壊れている
    rows = np.ascontiguousarray(sfens[:, :SFEN_BYTES])
    for i in np.flatnonzero(readable).tolist():
        try:
            set_psfen(rows[i])
        except (RuntimeError, ValueError):
            readable[i] = False
        else:
            check[i] = is_check()
    return check, readable


def cpu_count() -> int:
    """このプロセスが使える CPU の数 (Python 3.13 以降は os.process_cpu_count で、CPU の割り当ても考える)。"""
    return getattr(os, "process_cpu_count", os.cpu_count)() or 1


def pool_size(jobs: int) -> int:
    """--jobs の値から、使うプロセスの数を決める (0 なら CPU の数。Windows の ProcessPoolExecutor は 61 まで)。"""
    return min(jobs if jobs > 0 else cpu_count(), 61)


def looks_like_psv(path: Path) -> bool:
    """中身のあるファイルの先頭が PSV として読めるか (違う形式のファイルに追記しないための確認)。"""
    with open(path, "rb") as f:
        data = f.read(64 * RECORD)
    a = np.frombuffer(data[:len(data) // RECORD * RECORD], dtype=np.uint8).reshape(-1, RECORD)
    result = a[:, RESULT_OFS].view(np.int8)
    return len(a) > 0 and bool(np.all(king_ok(a) & (result >= -1) & (result <= 1) & (a[:, PADDING_OFS] <= 1)))


# ---------------------------------------------------------------- 2. 入力


def record_count(path: Path, warn: Callable[[str], None] | None = None) -> int:
    """レコード数。末尾が書きかけ (生成中のファイルなど) なら、その分は数えない (読むときも読まない)。"""
    size = path.stat().st_size
    if size % RECORD:
        (warn or log.warning)(f"{path}: 末尾の {size % RECORD} バイトは書きかけのレコードなので無視します "
                              "(生成中のファイルなら正常です。生成中でなければ PSV ではないか壊れている可能性があります)")
    return size // RECORD


def read_exact(f: IO[bytes], out: np.ndarray) -> None:
    """f (バッファなしの FileIO) から out の大きさ分をそのまま out に読み込む (余分なコピーなし)。"""
    mv = memoryview(out).cast("B")
    got = 0
    while got < len(mv):
        k = f.readinto(mv[got:])  # type: ignore[attr-defined]
        if not k:
            raise SystemExit(f"{f.name}: 読み込みの途中でファイルが終わりました (実行中に短くなった可能性があります)")
        got += k


def read_blocks(path: Path, total: int, buf: np.ndarray) -> Iterator[np.ndarray]:
    """先頭から total レコードを、buf (使い回す) に少しずつ読んで返す。"""
    with open(path, "rb", buffering=0) as f:
        for lo in range(0, total, len(buf)):
            block = buf[:min(len(buf), total - lo)]
            read_exact(f, block)
            yield block


def read_into(inputs: list[Path], counts: list[int], arr: np.ndarray) -> Iterator[tuple[Path, np.ndarray]]:
    """全部の入力を arr に続けて読む。1 ファイル読むごとに (パス, その範囲) を返す。"""
    pos = 0
    for path, n in zip(inputs, counts):
        part = arr[pos:pos + n]
        with open(path, "rb", buffering=0) as f:
            read_exact(f, part)
        yield path, part
        pos += n


def expand_inputs(paths: Iterable[Path]) -> list[Path]:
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


def read_input_list(path: Path, option: str = "--input-list") -> list[Path]:
    """--input-list などのテキストファイルから PSV のパスを読む (option はエラーに出すオプションの名前)。

    1 行に 1 つ。空行と # で始まる行は飛ばし、前後の空白と "…" の引用符は取る。ワイルドカードも書ける。
    相対パスはリストファイルのあるフォルダから見た位置。文字コードは UTF-8 (BOM 付きも可) で読み、
    読めなければ cp932 (Windows のコマンドプロンプトで dir /b /s *.psv > list.txt としたときの文字コード)。
    """
    if not path.is_file():
        raise SystemExit(f"{option} のファイルが見つかりません: {path}")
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


def collect_inputs(paths: Iterable[Path] | None, lists: Iterable[Path] | None, warn: Callable[[str], None] | None = None,
                   list_option: str = "--input-list",
                   if_empty: str = "入力の PSV ファイルを指定してください (ファイル名を並べるか --input-list でリストを渡す)",
                   ) -> list[Path]:
    """コマンドラインのパスと、リストファイルのパスをまとめる。

    ワイルドカードを展開し、同じファイルが 2 回以上あれば 1 回にし (2 回読むと同じ局面が重複するため)、
    見つからないファイルはまとめて報告する。
    """
    raw = list(paths or [])
    for lst in lists or []:
        raw += read_input_list(lst, list_option)
    if not raw:
        raise SystemExit(if_empty)
    expanded = [p.resolve() for p in expand_inputs(raw)]
    out = list(dict.fromkeys(expanded))
    if len(out) < len(expanded):
        (warn or log.warning)(f"同じファイルが {len(expanded) - len(out)} 回重ねて指定されていたので、1 回だけ読みます")
    missing = [p for p in out if not p.is_file()]
    if missing:
        shown = "\n  ".join(str(p) for p in missing[:10])
        more = f"\n  ほか {len(missing) - 10} 個" if len(missing) > 10 else ""
        raise SystemExit(f"入力が見つかりません ({len(missing)} 個):\n  {shown}{more}")
    return out


def sample_indices(total: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """0 〜 total - 1 から k 個を重複なしで選ぶ (昇順)。メモリは k に比例する分だけ。

    numpy の choice は total 個の配列を作ることがあるので、大きな入力から多く選ぶときは自分で選ぶ。
    """
    if k >= total:
        return np.arange(total, dtype=np.int64)
    if total <= (1 << 26) or k <= total // 50:
        return np.sort(rng.choice(total, size=k, replace=False))  # k が total の 1/50 以下なら numpy も k に比例
    got = np.empty(0, dtype=np.int64)
    while len(got) < k:
        got = np.union1d(got, rng.integers(0, total, size=int((k - len(got)) * 1.1) + 16))
    return np.sort(rng.choice(got, size=k, replace=False))


def check_memory_mib(value: int) -> int:
    """--memory-mib の値を確かめて、バイト数にする。"""
    if value < 1:
        raise SystemExit("--memory-mib は 1 以上を指定してください")
    return value * 1024 * 1024


class Progress:
    """標準エラー出力に、1 秒に 1 回まで進み具合を書く。"""

    def __init__(self, label: str) -> None:
        self.label = label
        self.t0 = self.last = time.monotonic()
        self.shown = False

    def update(self, done: float) -> None:
        now = time.monotonic()
        if now - self.last >= 1.0:
            self.last = now
            self.shown = True
            print(f"\r  {self.label} {done:6.1%} ({now - self.t0:.0f}s)", end="", file=sys.stderr, flush=True)

    def close(self) -> None:
        if self.shown:
            print(file=sys.stderr, flush=True)
            self.shown = False


# ---------------------------------------------------------------- 3. 出力


def check_outputs(outputs: Iterable[Path | None], inputs: Iterable[Path | None], force: bool) -> None:
    """書き出す前の確認: 入力と同じファイル・出力どうしが同じファイル・すでにある出力 (--force なし) なら止める。"""
    ins = {p.resolve() for p in inputs if p is not None}
    seen: set[Path] = set()
    for o in outputs:
        if o is None:
            continue
        r = o.resolve()
        if r in ins:
            raise SystemExit(f"入力と出力が同じファイルです: {o}")
        if r in seen:
            raise SystemExit(f"2 つの出力が同じファイルです: {o}")
        seen.add(r)
        if o.exists() and not force:
            raise SystemExit(f"出力ファイルが既にあります (上書きするなら --force): {o}")


@contextlib.contextmanager
def replacing(path: Path) -> Iterator[Path]:
    """path の代わりに書く一時ファイル (path + ".tmp") を渡し、最後まで書けたら path に置き換える。

    途中で止まったら一時ファイルを消すので、書きかけのファイルが完成品と同じ名前で残ることはない。
    """
    tmp = path.with_name(path.name + ".tmp")
    try:
        yield tmp
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise


def volume_of(folder: Path) -> tuple[int, Path]:
    """フォルダのあるドライブの番号と、実際にあるフォルダ (これから作るフォルダなら、さかのぼって見つけたもの)。"""
    d = folder.resolve()
    while not d.exists():
        if d.parent == d:
            raise SystemExit(f"ドライブが見つかりません: {folder}")
        d = d.parent
    return d.stat().st_dev, d


def check_disk_space(needs: Iterable[tuple[Path, int, str]], skip: bool = False) -> None:
    """(フォルダ, 書き出すバイト数, 何のためか) を、同じドライブごとに足して空きと比べる。足りなければ止める。"""
    if skip:
        return
    volumes: dict[int, tuple[Path, list[int], list[str]]] = {}
    for folder, size, what in needs:
        dev, d = volume_of(folder)
        _, sizes, parts = volumes.setdefault(dev, (d, [], []))
        sizes.append(size)
        parts.append(f"{what} {size / 2**30:.1f} GiB")
    for d, sizes, parts in volumes.values():
        free = shutil.disk_usage(d).free
        if free < sum(sizes):
            raise SystemExit(f"ディスクの空きが足りません: {d} の空き {free / 2**30:.1f} GiB / 必要 "
                             f"{sum(sizes) / 2**30:.1f} GiB ({'、'.join(parts)})。空きの多いドライブを指定してください "
                             "(圧縮したドライブなど、足りると分かっているなら --no-disk-check)")


# ---------------------------------------------------------------- 4. 対局の切れ目


def is_game_start(ply: np.ndarray, prev: int | None) -> np.ndarray:
    """各局面が、新しい対局の始まりか (bool の配列)。prev は 1 つ前の局面の gamePly (ファイルの先頭なら None)。

    シャッフル前の PSV では 1 局の局面が続いていて、対局の途中では gamePly が必ず増える。なので、gamePly が前の局面
    以下になった所を対局の始まりとする。次の対局が前の対局の終わりより大きい手数から始まる (開始局面ファイルを
    使った生成などでまれに起きる) と見落とすが、対局の途中を切れ目と取り違えることはない。
    見落としは、棋譜 (JSONL) があれば align_games が見つける。
    """
    start = np.empty(len(ply), dtype=bool)
    if len(ply):
        start[0] = prev is None or int(ply[0]) <= prev
        np.less_equal(ply[1:], ply[:-1], out=start[1:])
    return start


def looks_shuffled(n_games: int, n_records: int) -> bool:
    """対局の切れ目が多すぎる (1 局の平均が 4 局面未満) か。シャッフル後のファイルなどを見分ける。"""
    return n_games > (1 << 20) and n_games * 4 > n_records


@dataclass
class Alignment:
    """PSV の局と JSONL の局の対応。

    parts   渡した PSV の局ごとの、実際の局数。gamePly だけでは 1 局に見えていた続きの局は 2 以上 (ふつうは 1)
    lens    それを分けた後の、PSV の局ごとの局面数
    psv     対応した PSV の局番号 (lens の添字、昇順)
    js      対応した JSONL の局番号 (psv と同じ長さ)
    """
    parts: np.ndarray
    lens: np.ndarray
    psv: np.ndarray
    js: np.ndarray

    @property
    def n_merged(self) -> int:
        """切れ目を見落としていた局の数。"""
        return int(np.count_nonzero(self.parts > 1))

    def split_points(self) -> np.ndarray:
        """見落としていた切れ目の局面番号 (分けた 2 局目からの始まり)。"""
        starts = np.cumsum(self.lens, dtype=np.int64) - self.lens
        first = np.zeros(len(starts), dtype=bool)
        first[np.cumsum(self.parts) - self.parts] = True
        return starts[~first]


ALIGN_WINDOW = 16  # 食い違ったときに飛ばす局数の上限 (続きの局をまとめて 1 局と数えた数の上限も同じ)
ALIGN_RUN = 8      # 最初の位置を探すときに、続けて一致するか調べる局数
ALIGN_SURE = 5     # 食い違った後、いちばん近くでこれだけ続けて一致する所があれば、そこから再開する


def _merged_count(pl: np.ndarray, jl: np.ndarray, i: int, j: int) -> int:
    """PSV の局 i が、JSONL の局 j からの m 局 (m >= 2) を続けたものなら m、そうでなければ 0。"""
    m = int(np.searchsorted(np.cumsum(jl[j:j + ALIGN_WINDOW]), pl[i])) + 1
    return m if m >= 2 and j + m <= len(jl) and int(jl[j:j + m].sum()) == int(pl[i]) else 0


def _run_length(pl: np.ndarray, jl: np.ndarray, i: int, j: int) -> int:
    """(i, j) から続けて合う PSV の局の数 (ALIGN_SURE まで)。続きの局の合計と合うものも数える。"""
    n = 0
    while n < ALIGN_SURE and i + n < len(pl) and j < len(jl):
        m = 1 if pl[i + n] == jl[j] else _merged_count(pl, jl, i + n, j)
        if not m:
            break
        n += 1
        j += m
    return n


def _walk(pl: np.ndarray, jl: np.ndarray, i: int, j: int) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]]]:
    """(i, j) から両方を進め、一致した区間 (PSV の位置, JSONL の位置, 長さ) と、
    1 局に見えていた続きの局 (PSV の位置, JSONL の位置, 局数) を返す。"""
    n_p, n_j = len(pl), len(jl)
    ranges: list[tuple[int, int, int]] = []
    merged: list[tuple[int, int, int]] = []
    while i < n_p and j < n_j:
        n = min(n_p - i, n_j - j, 1 << 16)
        eq = pl[i:i + n] == jl[j:j + n]
        k = n if eq.all() else int(np.argmin(eq))
        if k:
            ranges.append((i, j, k))
            i += k
            j += k
            continue
        # 局面数が続きの局の合計と同じで、その後も 3 局 (か、どちらかの末尾まで) 合うなら、切れ目の見落とし
        m = _merged_count(pl, jl, i, j)
        if m and _run_length(pl, jl, i + 1, j + m) >= min(3, n_p - i - 1, n_j - j - m):
            merged.append((i, j, m))
            i += 1
            j += m
            continue
        # 飛ばした先で一致が長く続く所にする (同じ長さなら飛ばす局数の合計が少ない方)。ALIGN_SURE 局一致すれば
        # そこで決める (長くしすぎると、続けて 2 か所が壊れたときに、間の正しい局まで飛ばしてしまう)。3 局以上続く所がなければ (末尾まで一致して届く短い所を除いて) 位置合わせをやめる
        best: tuple[int, int, tuple[int, int] | None] = (0, 0, None)  # (一致した局数, -飛ばした局数, (di, dj))
        for skip in range(1, 2 * ALIGN_WINDOW + 1):
            for di in range(max(0, skip - ALIGN_WINDOW), min(skip, ALIGN_WINDOW) + 1):
                dj = skip - di
                m = _run_length(pl, jl, i + di, j + dj)
                # 3 局未満でも、どちらかの末尾まで合ったのならよい (続きの局があると、ここは少なめに見る)
                if (m >= 3 or 0 < m == min(n_p - i - di, n_j - j - dj)) and (m, -skip) > best[:2]:
                    best = (m, -skip, (di, dj))
            if best[0] >= ALIGN_SURE:
                break
        if best[2] is None:
            break
        i += best[2][0]
        j += best[2][1]
    return ranges, merged


def align_games(psv_len: np.ndarray, js_len: np.ndarray) -> Alignment:
    """PSV の局ごとの局面数と JSONL の局ごとの書き出し局面数 (0 の局を除く) を位置合わせする。

    yo_selfplay_psv.py は PSV と JSONL に同じ順で 1 局ずつ書くので、両方に入っている局は同じ順に並ぶ。
    片方にしかない局 (--kifu-out なしで生成した分、書き込みの途中で止まった局など) を飛ばしながら、
    局面数の並びが一致する所を対応させる。

      1. JSONL の最初の局から ALIGN_RUN 局の並びが PSV のどこから始まるかを探す (見つからなければ JSONL の次の局から)
      2. そこから両方を順に進める。食い違ったら、まず PSV の 1 局が JSONL の続きの局の合計と同じか (切れ目の
         見落とし) を見て、そうなら分ける。違えば、両方を合わせて ALIGN_WINDOW 局まで飛ばして、並びが再び一致する所を
         探す。JSONL の先頭の方は逆向きに同じことをする
    """
    # 数千万局でもメモリを使いすぎないよう、局ごとの配列は int32 で持つ
    psv_len = np.asarray(psv_len, dtype=np.int32)
    js_len = np.asarray(js_len, dtype=np.int32)
    n_p, n_j = len(psv_len), len(js_len)
    empty = np.zeros(0, dtype=np.int32)
    none = Alignment(np.ones(n_p, dtype=np.int32), psv_len, empty, empty)

    start = None
    for j0 in range(min(n_j, 256) if n_p else 0):
        cand = np.nonzero(psv_len == js_len[j0])[0]
        for t in range(1, min(ALIGN_RUN, n_j - j0)):
            cand = cand[cand + t < n_p]
            cand = cand[psv_len[cand + t] == js_len[j0 + t]]
            if len(cand) == 0:
                break
        if len(cand):
            start = (int(cand[0]), j0)
            break
    if start is None:
        return none

    i0, j0 = start
    ranges, merged = _walk(psv_len, js_len, i0, j0)
    if i0 > 0 and j0 > 0:
        # JSONL の先頭の方は、見つけた所から逆向きに位置合わせする (先頭近くで局が抜けているとき)
        r2, m2 = _walk(psv_len[:i0][::-1].copy(), js_len[:j0][::-1].copy(), 0, 0)
        ranges = [(i0 - a - k, j0 - b - k, k) for a, b, k in reversed(r2)] + ranges
        merged = [(i0 - 1 - a, j0 - b - m, m) for a, b, m in reversed(m2)] + merged
    if not ranges:
        return none
    # 分けた局の分だけ、後ろの局番号をずらす
    parts, lens = none.parts, psv_len
    if merged:
        parts[[i for i, _, _ in merged]] = [m for _, _, m in merged]
        first = np.cumsum(parts, dtype=np.int32)
        first -= parts
        lens = np.repeat(psv_len, parts)
        for i, j, m in merged:
            lens[first[i]:first[i] + m] = js_len[j:j + m]
        ranges = [(int(first[i]), j, k) for i, j, k in ranges]
        merged = [(int(first[i]), j, m) for i, j, m in merged]
    pairs = ranges + merged
    # ranges の 1 区間の中には分けた局がないので、番号は続いている
    pairs.sort()
    return Alignment(parts, lens, np.concatenate([np.arange(a, a + k, dtype=np.int32) for a, _, k in pairs]),
                     np.concatenate([np.arange(b, b + k, dtype=np.int32) for _, b, k in pairs]))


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
        return int(mg.group(1)), json.loads(b'"' + mr.group(1) + b'"'), line.count(_WRITTEN)
    g = json.loads(line)
    return int(g.get("game", -1)), str(g.get("reason", "?")), sum(1 for d in g["plies"] if d.get("written"))


@dataclass
class Kifu:
    """JSONL の中身。行番号は、空行を除いて 0 から数えたもの。"""
    written: np.ndarray         # 局ごとの、PSV に書いた局面数 (int32)
    reason: np.ndarray          # 局ごとの終局理由の番号 (uint16、reason_names の添字)
    game_no: np.ndarray         # 局ごとの "game" の番号 (int64。game_numbers=False で読んだときは空)
    reason_names: list[str]
    bad_rows: np.ndarray        # 読めない行の行番号
    bad_lines: list[int]        # 読めない行の、ファイルの中の行番号 (1 から。はじめの何個か)
    complete_bytes: int         # 書きかけの最後の行を除いた大きさ
    partial: bool               # 最後の行が書きかけか

    def rows(self, games: np.ndarray) -> np.ndarray:
        """局の番号 (written の添字) を、行番号に直す。"""
        if not len(self.bad_rows):
            return games
        good = np.ones(len(self.written) + len(self.bad_rows), dtype=bool)
        good[self.bad_rows] = False
        return np.flatnonzero(good)[games]


def read_kifu(path: Path, game_numbers: bool = True, max_bad_lines: int = 10) -> Kifu:
    """yo_selfplay_psv.py の --kifu-out の JSONL を、1 行ずつ読む (1 局 20 KB ほどあり、丸ごとは読めないため)。"""
    written, reason, game_no = array("i"), array("H"), array("q")
    names: dict[str, int] = {}
    bad_rows: list[int] = []
    bad_lines: list[int] = []
    size = path.stat().st_size
    prog = Progress("棋譜の読み込み")
    done = complete = 0
    row = -1
    partial = False
    with path.open("rb", buffering=1 << 20) as f:
        for lineno, line in enumerate(f, 1):
            done += len(line)
            prog.update(done / max(1, size))
            if not line.endswith(b"\n"):
                partial = True
                break
            complete = done
            if not line.strip():
                continue
            row += 1
            try:
                no, why, n = parse_kifu_line(line)
            except (ValueError, KeyError, TypeError, AttributeError):
                bad_rows.append(row)
                if len(bad_lines) < max_bad_lines:
                    bad_lines.append(lineno)
                continue
            written.append(n)
            reason.append(names.setdefault(why, len(names)))
            if game_numbers:
                game_no.append(no)
    prog.close()

    def to_np(a: array, dtype) -> np.ndarray:
        return np.frombuffer(a, dtype=dtype) if len(a) else np.zeros(0, dtype=dtype)

    return Kifu(to_np(written, np.int32), to_np(reason, np.uint16), to_np(game_no, np.int64), list(names), np.array(bad_rows, dtype=np.int64), bad_lines, complete, partial)


def copy_kifu(src: Path, dst: Path, drop_rows: np.ndarray, complete_bytes: int) -> None:
    """drop_rows の行と、書きかけの最後の行を除いた JSONL を書く。"""
    drop = set(drop_rows.tolist())
    with replacing(dst) as tmp, src.open("rb", buffering=1 << 20) as f, open(tmp, "wb") as out:
        row = -1
        read = 0
        for line in f:
            read += len(line)
            if read > complete_bytes:
                break
            if not line.strip():
                continue
            row += 1
            if row not in drop:
                out.write(line)


COPY_CHUNK = 1 << 20  # 範囲をコピーするときに 1 回に書く局面数 (40 MiB)


def copy_games(mm: np.memmap, starts: np.ndarray, keep: np.ndarray, out: IO[bytes], label: str) -> int:
    """keep が真の局の局面を、続いた区間ごとにまとめて書く。書いた局面数を返す。starts は局の始まり + 末尾 (局数 + 1 個)。"""
    edge = np.diff(keep.astype(np.int8), prepend=np.int8(0), append=np.int8(0))
    prog = Progress(label)
    n = 0
    g0s, g1s = np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)
    del edge
    n_total = int((starts[g1s] - starts[g0s]).sum())
    for g0, g1 in zip(g0s, g1s):
        for lo in range(int(starts[g0]), int(starts[g1]), COPY_CHUNK):
            hi = min(int(starts[g1]), lo + COPY_CHUNK)
            out.write(mm[lo:hi])
            n += hi - lo
            prog.update(n / max(1, n_total))
    prog.close()
    return n


# ---------------------------------------------------------------- 5. 同じ局面のまとめ

MASK64 = 0xFFFFFFFFFFFFFFFF


def sfen_hash(words: np.ndarray, seed: int = 0, order: tuple[int, ...] = (0, 1, 2, 3)) -> np.ndarray:
    """PackedSfen の 4 語 (record_words) から 64 bit のハッシュ (splitmix64 系の混合) を作る。order は混ぜる順。

    バケットの振り分けに使うので、式を変えると psv_shuffle.py の同じ seed の出力が変わる。同じ局面のまとめにも使う
    (各語に定数を掛けて足すだけのような弱い混ぜ方だと、実際の局面では 100 万局面に 1 組ほど衝突する)。
    """
    with np.errstate(over="ignore"):
        h = np.full(len(words), np.uint64(0x9E3779B97F4A7C15) ^ np.uint64(seed & MASK64))
        t = np.empty_like(h)
        for i in order:
            h ^= words[:, i]
            h *= np.uint64(0xBF58476D1CE4E5B9)
            np.right_shift(h, np.uint64(31), out=t)
            h ^= t
            h *= np.uint64(0x94D049BB133111EB)
            np.right_shift(h, np.uint64(29), out=t)
            h ^= t
    return h


VERIFY_CHUNK = 1 << 18  # ハッシュの衝突を確かめるときに 1 回に比べる局面数 (一時配列は 2 × 10 MiB)


def group_records_lexsort(arr: np.ndarray, want_order: bool = False):
    """group_records と同じ結果を、32 バイトのキーの安定ソートで求める (遅い。ハッシュが衝突したときだけ使う)。"""
    n = len(arr)
    words = record_words(arr)
    order = np.lexsort((words[:, 3], words[:, 2], words[:, 1], words[:, 0]))  # 安定: 同じ局面は入力順
    new = np.zeros(n, dtype=bool)
    new[0] = True
    for j in range(4):
        col = words[order, j]
        new[1:] |= col[1:] != col[:-1]
        del col
    first_sorted = order[new]
    gid = np.cumsum(new, dtype=np.int32)
    gid -= 1
    del new
    by_first = np.argsort(first_sorted, kind="stable")
    renum = np.empty(len(first_sorted), dtype=np.int32)
    renum[by_first] = np.arange(len(first_sorted), dtype=np.int32)
    first = first_sorted[by_first]
    del by_first, first_sorted
    inv = np.empty(n, dtype=np.int32)
    inv[order] = renum[gid]
    return first, inv, (np.argsort(inv, kind="stable") if want_order else None)


def group_records(arr: np.ndarray, want_order: bool = False):
    """PackedSfen が同じレコードをまとめる (arr は 1 件以上)。

    戻り値 (first, inv, grouped):
      first    局面ごとの最初のレコードの番号 (昇順 = 入力で最初に現れた順)
      inv      レコードごとの局面の番号 (int32、first の添字。最初に現れた順に 0, 1, 2, ...)
      grouped  want_order のとき np.argsort(inv, kind="stable") と同じ配列 (局面の番号の順、同じ局面の中は
               入力順)。並べ替えをし直さずに作る。want_order でなければ None
    64 bit のハッシュで 1 回だけ安定ソートし、同じハッシュのまとまりの中で 32 バイトがすべて一致するかを確かめる。
    1 つでも違えば (ハッシュの衝突。64 bit なのでまず起きない) group_records_lexsort でやり直す。
    """
    n = len(arr)
    words = record_words(arr)
    h = sfen_hash(words)
    order = np.argsort(h, kind="stable")
    hs = h[order]
    del h
    new = np.empty(n, dtype=bool)
    new[0] = True
    np.not_equal(hs[1:], hs[:-1], out=new[1:])
    del hs
    starts = np.flatnonzero(new).astype(np.int32)
    gid = np.cumsum(new, dtype=np.int32)
    gid -= 1
    del new
    first_sorted = order[starts]  # 安定なので各まとまりの先頭が最初に現れたレコード
    # 同じハッシュのレコードが、そのまとまりの最初のレコードと 32 バイトとも一致するか (少しずつ比べる)
    for a in range(0, n, VERIFY_CHUNK):
        b = min(n, a + VERIFY_CHUNK)
        if not np.array_equal(np.take(words, order[a:b], axis=0)[:, :4],
                              np.take(words, first_sorted[gid[a:b]], axis=0)[:, :4]):
            log.info("ハッシュの衝突があったので、この %d 局面は確実な方法でまとめ直します (結果は変わりません)", n)
            del order, gid, starts, first_sorted
            return group_records_lexsort(arr, want_order)
    # ハッシュ順のまとまり k に、最初に現れた順の番号 renum[k] を付ける
    by_first = np.argsort(first_sorted)  # 値はすべて異なるので、安定でなくても同じ結果
    first = first_sorted[by_first]
    del first_sorted
    renum = np.empty(len(first), dtype=np.int32)
    renum[by_first] = np.arange(len(first), dtype=np.int32)
    grouped = None
    if want_order:
        # まとまり k (並べ替えた順で starts[k] から) を、番号 renum[k] の位置へ移す。安定な並べ替えなので、まとまりの中は
        # すでに入力順に並んでいる (メモリを抑えるため、作業用の配列は int32 にして、使い終わったらすぐに消す)
        shift = np.empty(len(first), dtype=np.int32)  # はじめは番号順のまとまりの大きさ
        shift[renum] = np.diff(starts, append=np.int32(n))
        np.cumsum(shift[:-1].copy(), out=shift[1:])
        shift[0] = 0                                  # 番号ごとの始まりの位置
        shift = shift[renum]
        shift -= starts                               # まとまり k をずらす量
        del by_first, starts
        dest = shift[gid]
        del shift
        dest += np.arange(n, dtype=np.int32)
        grouped = np.empty(n, dtype=np.int64)
        grouped[dest] = order
        del dest
    else:
        del by_first, starts
    renum = renum[gid]
    del gid
    inv = np.empty(n, dtype=np.int32)
    inv[order] = renum
    return first, inv, grouped


# ---------------------------------------------------------------- 6. 外部処理 (一時ファイルに分けて処理する)

WRITE_CHUNK = 1 << 16   # 並べ替えながら書き出すときに 1 回に取り出す局面数 (2.5 MiB。CPU のキャッシュに収まる)
MAX_OPEN_BUCKETS = 900  # 同時に開く一時ファイルの数の上限 (OS のファイル数の上限に収める。Linux の既定は 1024)
RESPLIT_SLACK = 1.5     # バケットが予定の大きさのこの倍を超えたら、さらに分けてから処理する
MAX_LEVEL = 4           # さらに分ける回数の上限


def write_rows(f: IO[bytes], arr: np.ndarray, idx: np.ndarray, buf: np.ndarray) -> None:
    """arr[idx] (行の並べ替え) を書き出す。並べ替えた配列を丸ごと作らず、len(buf) 行ずつ buf に取り出して書く。

    np.take(..., out=) で使い回すバッファに取り出すほうが、arr[idx] で新しい配列を作るより 2〜3 倍速い。
    """
    step = len(buf)
    for a in range(0, len(idx), step):
        part = idx[a:a + step]
        out = buf[:len(part)]
        np.take(arr, part, axis=0, out=out)
        f.write(out)


def new_write_buffer(n: int = WRITE_CHUNK) -> np.ndarray:
    return np.empty((max(1, min(WRITE_CHUNK, n)), RECORD), dtype=np.uint8)


@dataclass
class BucketPlan:
    """外部処理の分け方。"""
    n_buckets: int
    budget_records: int  # 1 回にメモリで処理してよいレコード数の目安
    chunk_records: int   # 入力を 1 回に読むレコード数
    tmpdir: Path


def plan_buckets(total: int, mem: int, factor: int, tmpdir: Path) -> BucketPlan | None:
    """メモリ mem バイトで処理する分け方。1 回に処理する大きさの factor 倍のメモリを使うとみなし、
    全部が 1 回で収まるなら None。

    psv_shuffle.py の同じ seed の出力はこの判定で変わるので、式を変えない。
    """
    total_bytes = total * RECORD
    if total_bytes * factor <= mem:
        return None
    n = max(2, math.ceil(total_bytes * factor / mem))
    if n > MAX_OPEN_BUCKETS:
        log.info("バケットが %d 個要るので、%d 個に分けてから、それぞれをさらに小分けにします", n, MAX_OPEN_BUCKETS)
        n = MAX_OPEN_BUCKETS
    return BucketPlan(n, max(1, mem // factor // RECORD), max(1024, mem // 4 // RECORD), tmpdir.resolve())


# (レコード, 分ける数, 段) → 行き先の番号。段は 0 が最初の振り分け、1 以上がさらに分けるとき
AssignFn = Callable[[np.ndarray, int, int], np.ndarray]


def hash_assign(seed: int = 0) -> AssignFn:
    """同じ局面が必ず同じ行き先になる分け方。段ごとに違うハッシュを使う (前の段の中では剰余がそろっているため)。"""
    def assign(chunk: np.ndarray, k: int, level: int) -> np.ndarray:
        return sfen_hash(record_words(chunk), (seed + 0x9E3779B97F4A7C15 * level) & MASK64) % np.uint64(k)
    return assign


class _Scatter:
    """レコードを行き先ごとのファイルに書き分ける (行き先の中の順番は、渡した順のまま)。"""

    def __init__(self, paths: list[Path], assign: AssignFn, level: int) -> None:
        self.assign, self.level = assign, level
        self.sizes = np.zeros(len(paths), dtype=np.int64)
        self.buf = new_write_buffer()
        self.files: list[IO[bytes]] = []
        try:
            for p in paths:
                self.files.append(open(p, "wb"))
        except BaseException:
            self.close()
            raise

    def add(self, chunk: np.ndarray) -> None:
        k = len(self.files)
        ids = self.assign(chunk, k, self.level).astype(np.uint16)
        order = np.argsort(ids, kind="stable")  # 16 bit の安定ソートは基数ソートになる (64 bit の整数より数倍速い)
        cnt = np.bincount(ids, minlength=k)
        del ids
        bounds = np.zeros(k + 1, dtype=np.int64)
        np.cumsum(cnt, out=bounds[1:])
        self.sizes += cnt
        for b in np.flatnonzero(cnt).tolist():
            write_rows(self.files[b], chunk, order[bounds[b]:bounds[b + 1]], self.buf)

    def close(self) -> None:
        for f in self.files:
            f.close()


def iter_buckets(inputs: list[Path], counts: list[int], plan: BucketPlan, prefix: str, assign: AssignFn,
                 prepare: Callable[[Path, np.ndarray], np.ndarray] | None = None,
                 order: Callable[[int], Iterable[int]] = range,
                 label: str = "集計", log_every: int = 10) -> Iterator[np.ndarray]:
    """入力を一時ファイル (バケット) に振り分け、1 つずつメモリに読んで返す。

    prepare  読んだレコードを振り分ける前に書き換える (パスも渡す)。戻り値のレコードだけを振り分ける
    order    k 個のバケットを処理する順番 (range なら番号順)
    予定の RESPLIT_SLACK 倍を超えたバケット (同じ局面がとても多いときや、数を MAX_OPEN_BUCKETS で抑えたとき) は、
    さらに小分けにする。小分けにしても小さくならない (1 つの局面ばかりの) ときは、そのまま 1 度に返す。
    返す配列は使い回すので、次に進む前に手放すこと。途中でやめるときは close() する (一時ファイルを消す)。
    """
    plan.tmpdir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    limit = int(plan.budget_records * RESPLIT_SLACK)
    with tempfile.TemporaryDirectory(prefix=prefix, dir=plan.tmpdir) as td:
        paths = [Path(td) / f"bucket_{i:05d}.bin" for i in range(plan.n_buckets)]
        sc = _Scatter(paths, assign, 0)
        try:
            buf = np.empty((min(plan.chunk_records, max(counts)), RECORD), dtype=np.uint8)
            for path, total in zip(inputs, counts):
                for chunk in read_blocks(path, total, buf) if total else ():
                    if prepare is not None:
                        chunk = prepare(path, chunk)
                    sc.add(chunk)
                log.info("振り分け: %s (%d 局面) 済 %.0fs", path, total, time.monotonic() - t0)
            chunk = None  # buf の一部を指したままだと、del しても buf のメモリが空かない
            del buf, chunk
        finally:
            sc.close()
        sizes = sc.sizes
        del sc

        order0 = list(order(plan.n_buckets))
        bbuf = np.empty((max(1, min(int(sizes.max()), limit)), RECORD), dtype=np.uint8)
        n_resplit = biggest = 0
        for k, b in enumerate(order0, 1):
            todo = [(paths[b], int(sizes[b]), 0)]  # 後ろから取り出す
            while todo:
                path, size, level = todo.pop()
                if size > limit and level < MAX_LEVEL:
                    n = min(MAX_OPEN_BUCKETS, max(2, math.ceil(size / plan.budget_records)))
                    subs = [path.with_name(f"{path.stem}_{j:03d}.bin") for j in range(n)]
                    sc = _Scatter(subs, assign, level + 1)
                    try:
                        for chunk in read_blocks(path, size, np.empty((min(plan.chunk_records, size), RECORD), dtype=np.uint8)):
                            sc.add(chunk)
                        chunk = None
                    finally:
                        sc.close()
                    path.unlink()
                    n_resplit += 1
                    # 小分けにしても小さくならない (同じ局面がほとんど) なら、それ以上は分けない
                    nxt = level + 1 if int(sc.sizes.max()) < 0.9 * size else MAX_LEVEL
                    todo += [(subs[j], int(sc.sizes[j]), nxt) for j in reversed(list(order(n)))]
                    del sc
                    continue
                if size > len(bbuf):
                    biggest = max(biggest, size)
                    del bbuf
                    bbuf = np.empty((size, RECORD), dtype=np.uint8)
                with open(path, "rb", buffering=0) as f:
                    read_exact(f, bbuf[:size])
                yield bbuf[:size]
                path.unlink()
            if k % max(1, plan.n_buckets // log_every) == 0 or k == plan.n_buckets:
                log.info("%s: %d/%d バケット %.0fs", label, k, plan.n_buckets, time.monotonic() - t0)
        if n_resplit:
            log.info("大きすぎるバケット %d 個は、さらに小分けにして処理しました", n_resplit)
        if biggest:
            log.warning("同じ局面がとても多いバケットがあり、%d 局面 (%.1f GiB) を 1 度にメモリで処理しました",
                        biggest, biggest * RECORD / 2**30)


# ---------------------------------------------------------------- 7. 中断と再開


class CtrlC:
    """with の中では、Ctrl+C を例外にせずに数える (count)。繰り返しの区切りで count を見て止まること。

    例外にすると、ファイルに書いてから進み具合を数えるまでの間で止まることがあり、再開したときに同じ分をもう一度書く。
    Windows では、終わりを待っている間 (join など) は Ctrl+C が効かないので、待つほうも短い時間で区切る。
    """

    def __init__(self) -> None:
        self.count = 0

    def _handler(self, signum, frame) -> None:
        self.count += 1  # ここでロックを取るもの (Event.set など) を呼ぶと、止まったままになることがある

    def __enter__(self) -> "CtrlC":
        self.main = threading.current_thread() is threading.main_thread()
        if self.main:
            self.old = signal.signal(signal.SIGINT, self._handler)
        return self

    def __exit__(self, *exc) -> None:
        if self.main:
            signal.signal(signal.SIGINT, self.old)


def save_json(path: Path, obj: object, sync: bool = True) -> None:
    """JSON を一時ファイルに書いてから置き換える (途中で止まっても、前の中身か新しい中身のどちらかが残る)。

    sync なら、置き換える前にディスクに書き込む (停電しても空のファイルにならない。HDD では 1 回数十ミリ秒かかる)。
    Windows ではウイルス対策ソフトなどが一瞬ファイルを開いていて置き換えに失敗することがあるので、少し待ってやり直す。
    """
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False)
        if sync:
            f.flush()
            os.fsync(f.fileno())
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05)


# ---------------------------------------------------------------- 8. そのほか


def fmt_dur(sec: float) -> str:
    """秒を h:mm:ss に"""
    sec = int(max(sec, 0) + 0.5)
    return f"{sec // 3600}:{sec // 60 % 60:02d}:{sec % 60:02d}"


def fmt_clock(sec: float) -> str:
    """今から sec 秒後の時刻 (日付が変わるなら日付も付ける)"""
    t = datetime.datetime.now() + datetime.timedelta(seconds=sec)
    return t.strftime("%H:%M" if t.date() == datetime.date.today() else "%m/%d %H:%M")


def json_clean(o: object) -> object:
    """NaN / Infinity は JSON の規格外なので null にする"""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: json_clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_clean(v) for v in o]
    return o
