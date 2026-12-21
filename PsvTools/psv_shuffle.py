#!/usr/bin/env python3
"""PSV (PackedSfenValue, 40 bytes/局面) ファイルを 1 本に結合してシャッフルする。

tatara の nnue-train は ``--data`` にファイル 1 本を取り、ディスク上でシャッフル済みで
あることを前提に読む。自己対局で作った PSV は 1 局ぶんの局面が連続しているので、
学習前にこのスクリプトでシャッフルしておく。
(BulletOu は学習時にもシャッフルするが、--dedup の重複除去や、シャッフル窓の外まで混ぜたいときに使う)

メモリに収まらない大きさでも扱えるよう、2 パスの外部シャッフルを行う:
  1. 入力を順に読み、各局面をランダムなバケット (一時ファイル) に振り分ける
  2. バケットを 1 つずつメモリに読み、Fisher–Yates (numpy permutation) で並べ替えて出力へ追記
各局面の行き先バケットも順序も一様乱数で決まるので、結果は全体の一様シャッフルになる。

``--dedup`` を付けると同一局面 (先頭 32 bytes の PackedSfen が一致) を 1 つにまとめる。
このときバケットは局面のハッシュで決めるため、重複は必ず同じバケットに入り、
バケット内の重複除去だけで全体の重複が取り除ける。

まとめ方 (``--dedup-mode``):
  first    入力順で最初の 1 件をそのまま残す (従来の動作)
  maxabs   score の絶対値が最大のレコードをそのまま残す
  mean     score の平均
  trimmed  score の上位・下位 ``--dedup-trim`` % ずつを除いた平均
  median   score の中央値
mean / trimmed / median は ``--dedup-space winrate`` で勝率 (シグモイド) に変換してから集計し、
評価値に戻すこともできる。
集計系 (mean / trimmed / median) では詰みスコア (|score| >= 31754) を優先する
(yo_selfplay_psv.py の --score-select mean と同じ考え方):
  - 詰みが片方の向きだけ: その向きの詰みだけで手数を平均する (通常の評価値は使わない)
  - 手番側が詰ます詰みと詰まされる詰みが両方ある: ``--dedup-mate-conflict`` に従い、
    skip ならその局面を出力しない、last なら入力順で最後の詰みを採用する
  - 詰みがない: 通常どおり集計する
``--dedup-result-prior K`` (K > 0) を付けると、重複した局面の score に試合の勝率を混ぜる:
  勝率 = (勝ち + 0.5 × 引き分け + K × 評価値の勝率) / (重複数 + K),  score = SCALE × log(勝率 / (1 − 勝率))
評価値の勝率は上の集計 (mean / trimmed / median) の結果を ``--dedup-scale`` で勝率に直したもの。
重複数が K より少ない局面は評価値が、多い局面 (序盤など) は試合の勝率が主になる。
重複のない局面と、詰みを優先した局面には適用しない。
集計系では、score 以外の欄は最初の 1 件のものを使う。
game_result の決め方 (``--dedup-result``):
  sample    重複したレコードから 1 件を無作為に選び、その勝敗を使う (既定)。
            多くの局面を平均すると、勝敗の期待値が重複全体の実際の勝率と一致する
  majority  重複全体の多数決 (勝ち・負けの合計の符号、同数なら引き分け 0。以前の動作)。
            52% 勝ち・48% 負けの局面でも「勝ち」になるので、序盤のように何度も現れる局面ほど
            学習の勝敗項 ((1 - λ) × 勝敗) が実際より極端になる
``--dedup-result-prior`` を使うと、重複した局面の score に試合の勝率がすでに入っているので、
学習の λ を 1 未満にすると試合の結果を二重に使うことになる (λ = 1.0 で学習するか、下の ``--lambda`` を使う)。

λ を見越した score (``--lambda L``、``--lambda-scope``):
  BulletOu の学習の目標値は λ × σ(score / S) + (1 − λ) × 勝敗 (勝ち 1 / 引き分け 0.5 / 負け 0。S は
  wrm_target_scaling、offset 0)。--lambda に学習の lambda を、--dedup-scale に S を渡すと、次の局面の score と
  game_result の組を、この目標値がちょうど狙った勝率 p になるものに置き換える:
    dup        試合の勝率を混ぜた重複局面 (--dedup-result-prior)。p は混ぜた勝率。
               学習の勝敗項で試合の結果を二重に使わなくなる
    eval-only  実際の対局のレコードがない --eval-only の局面 (重複していない局面も含む)。p は score の勝率。
               評価値から引いた勝敗の揺らぎがなくなり、学習の勝敗項は実際の対局の結果にだけかかる
    both       両方 (既定)
  勝敗は |p − 0.5| < (1 − λ) / 2 なら引き分け、それより勝率が高ければ勝ち、低ければ負けにし、
  score = S × log((p − c × 勝敗) / (1 − p − c × (1 − 勝敗)))  (c = 1 − λ) とする。
  例: λ = 0.8875、S = 545 なら、評価値でおよそ ±120 以内が引き分け。score の符号 (有利・不利の向き) は変わらず、
  |score| は勝ち・負けにした局面では元以下、引き分けにした局面では約 1/λ 倍 (十数点まで) 大きくなる。
  上のどちらでもない局面 (重複のない実際の対局の局面など) は変えないので、学習では今までどおり λ で勝敗が混ざる。
  詰みスコアと、BulletOu の score_drop_abs 31753 で除かれる |score| >= 31753 の局面も変えない。
  学習の lambda・wrm_target_scaling と違う値で作ると目標値がずれるので、学習の設定と必ずそろえる
  (テストの PSV も同じ --lambda で作ると、検証の損失が学習と同じ目標値で測れる)。

勝敗が実際の対局の結果でない入力 (``--eval-only``):
  yo_selfplay_psv.py の --output-branch / --output-better や psv_rescore.py の出力は、勝敗欄を評価値の勝率で
  引いて決めている。--eval-only に渡した入力のレコードは、同じ局面の score の集計には使うが、勝敗には使わない:
  - --dedup-result-prior の「試合の勝率」は、実際の対局のレコードの勝敗だけで数える
    (重複数も実際の対局のレコードの数。実際の対局のレコードが 2 件以上ある局面だけに混ぜる)
  - game_result は、実際の対局のレコードがあればその中から選ぶ (sample は 1 件を無作為に、majority は多数決)。
    なければ (--eval-only の入力にしかない局面) 今までどおり全部から選ぶ
  --eval-only の入力は、ほかの入力と同じく出力に含まれる (重複がなければそのまま出る)。
  見分けるために一時的に PSV の 40 バイト目 (padding) を使い、出力では 0 に戻す。

速さとメモリ (同じ入力・同じ seed・同じ --memory-mib なら、出力は以前の版とバイト単位で同じ):
  - 並べ替えた配列を丸ごと作らず、少しずつ取り出しながら書き出す
  - 重複除去は、使い終わった配列をすぐに消し、勝敗と詰みは該当するレコードだけで数える
  - メモリのピーク (1,500 万局面での実測): 並べ替えだけなら入力の約 1.3 倍 (以前は約 2.3 倍)、
    重複除去ありでも約 2.9 倍まで (以前は約 4 倍)。外部シャッフルでも --memory-mib の約 2/3 まで (以前はほぼ全部)
  - バケットの振り分けは 16 bit の基数ソート、同一局面のまとめは 1 回のハッシュのソート
    (以前は 32 バイトのキーで 4 回の並べ替え) にした。ハッシュが衝突したら以前の方法でやり直すので結果は同じ
  - 入力は確保済みのバッファへ直接読む (毎回大きな配列を確保し直さない)

大きな入力 (数十億局面):
  - 一時ファイルは同時に 900 個までにする。それより多くのバケットが要るとき (入力がとても大きいか --memory-mib が
    小さいとき) は、900 個に分けてから、それぞれをさらに小分けにして処理する (以前はエラーで止まっていた)
  - --dedup で同じ局面がとても多い (序盤の局面が対局の数だけ出るなど) と、そのバケットだけが大きくなる。
    予定の 1.5 倍を超えたバケットは、別のハッシュでさらに小分けにしてから処理する。それでも小さくならない
    (1 つの局面ばかりの) ときは、そのまま 1 度に処理する (1 局面あたり約 80 バイト。6,500 万回出る局面で約 5 GB)
  - 偏りのない普通の入力では、同じ seed なら以前の版と同じ出力になる
必要なディスク容量: 一時ファイル + 出力で入力合計のおよそ 2 倍。
入力は *.psv のようなワイルドカードでも指定できる (Windows のコマンドプロンプト向け)。
生成中のファイルで末尾のレコードが書きかけ (サイズが 40 の倍数でない) のときは、その書きかけ分を無視する。
必要なもの: Python 3.15 (3.10 以降なら動く), ``pip install numpy``
"""

from __future__ import annotations

import argparse
import functools
import glob
import logging
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

import numpy as np

log = logging.getLogger("psv_shuffle")

RECORD = 40
SFEN_BYTES = 32
SCORE_OFS = 32  # i16 LE
RESULT_OFS = 38  # i8
VALUE_MATE_IN_MAX_PLY = 32000 - 246  # やねうら王: |score| がこれ以上なら詰みスコア
MASK64 = 0xFFFFFFFFFFFFFFFF
WRITE_CHUNK = 1 << 16  # 並べ替えながら書き出すときに 1 回に取り出す局面数 (2.5 MiB。CPU のキャッシュに収まる)

DEDUP_MODES = ("first", "maxabs", "mean", "trimmed", "median")


def record_count(path: Path) -> int:
    """レコード数。末尾が書きかけ (生成中のファイルなど) なら、その分は数えない (読むときも読まない)。"""
    size = path.stat().st_size
    if size % RECORD:
        log.warning("%s: 末尾の %d バイトは書きかけのレコードなので無視します (生成中のファイルなら正常です。"
                    "生成中でなければ PSV ではないか壊れている可能性があります)", path, size % RECORD)
    return size // RECORD


def read_exact(f, out: np.ndarray) -> None:
    """f (バッファなしの FileIO) から out の大きさ分をそのまま out に読み込む (余分なコピーなし)。"""
    mv = memoryview(out).cast("B")
    got = 0
    while got < len(mv):
        k = f.readinto(mv[got:])
        if not k:
            raise SystemExit(f"{f.name}: 読み込みの途中でファイルが終わりました (実行中に短くなった可能性があります)")
        got += k


def read_records_into(path: Path, out: np.ndarray) -> None:
    """先頭から len(out) レコードを out に読む (書きかけの末尾は読まない)。"""
    with open(path, "rb", buffering=0) as f:
        read_exact(f, out)


def write_rows(f, arr: np.ndarray, idx: np.ndarray, buf: np.ndarray) -> None:
    """arr[idx] (行の並べ替え) を書き出す。並べ替えた配列を丸ごと作らず、len(buf) 行ずつ buf に取り出して書く。

    書き出すバイト列は arr[idx].tofile() と同じ。np.take(..., out=) で使い回すバッファに取り出すほうが、
    arr[idx] (fancy index) で新しい配列を作るより 2〜3 倍速い (余分なメモリも buf の分だけ)。
    """
    step = len(buf)
    for a in range(0, len(idx), step):
        part = idx[a:a + step]
        out = buf[:len(part)]
        np.take(arr, part, axis=0, out=out)
        f.write(out)


def write_permuted(f, arr: np.ndarray, perm: np.ndarray) -> None:
    """arr[perm] を書き出す (書き出すバイト列は arr[perm].tofile() と同じ)。"""
    if len(perm):
        write_rows(f, arr, perm, np.empty((min(WRITE_CHUNK, len(perm)), RECORD), dtype=np.uint8))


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


def sfen_hash(chunk: np.ndarray, seed: int) -> np.ndarray:
    """PackedSfen 32 bytes から 64bit ハッシュ (splitmix64 系の混合) を作る (バケットの振り分け用)。

    値は以前の版と同じ (同じ seed なら同じバケットに入る)。一時配列を作らないよう、その場で計算する。
    """
    words = record_words(chunk)
    with np.errstate(over="ignore"):
        h = np.full(len(chunk), np.uint64(0x9E3779B97F4A7C15) ^ np.uint64(seed & MASK64))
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


def group_hash(words: np.ndarray) -> np.ndarray:
    """同一局面をまとめるときに並べ替えに使うハッシュ (PackedSfen の 4 語の積和)。

    並べ替えにしか使わず、同じハッシュのレコードが本当に同じ局面かは後で確かめるので、混ぜ方は簡単でよい。
    """
    with np.errstate(over="ignore"):
        h = words[:, 0] * _GROUP_K[0]
        t = np.empty_like(h)
        for j in range(1, 4):
            np.multiply(words[:, j], _GROUP_K[j], out=t)
            h += t
    return h


VERIFY_CHUNK = 1 << 18  # ハッシュの衝突を確かめるときに 1 回に比べる局面数 (一時配列は 2 × 10 MiB)


def group_records_lexsort(arr: np.ndarray, want_order: bool = False):
    """以前の版のまとめ方 (32 バイトのキーで安定ソート)。ハッシュが衝突したときだけ使う。"""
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
    """PackedSfen が同じレコードをまとめる (結果は以前の版の lexsort による方法と同じ)。

    戻り値 (first, inv, grouped):
      first    局面ごとの最初のレコードの番号 (昇順 = 入力で最初に現れた順)
      inv      レコードごとの局面の番号 (int32、first の添字。最初に現れた順に 0, 1, 2, ...)
      grouped  want_order のとき np.argsort(inv, kind="stable") と同じ配列 (局面の番号の順、同じ局面の中は
               入力順)。並べ替えをし直さずに作る。want_order でなければ None
    32 バイトのキーで 4 回安定ソートする代わりに、64 bit のハッシュで 1 回だけ安定ソートする。
    同じハッシュのまとまりの中で 32 バイトがすべて一致するかを確かめ、1 つでも違えば (ハッシュの衝突。
    数億局面に 1 回あるかないか) 以前の方法でやり直す。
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
    starts = np.flatnonzero(new)
    gid = np.cumsum(new, dtype=np.int32)
    gid -= 1
    del new
    first_sorted = order[starts]  # 安定なので各まとまりの先頭が最初に現れたレコード
    if not want_order:
        starts = None  # 以降は grouped を作るときにしか使わない (メモリを空ける)
    # 同じハッシュのレコードが、そのまとまりの最初のレコードと 32 バイトとも一致するか (少しずつ比べる)
    for a in range(0, n, VERIFY_CHUNK):
        b = min(n, a + VERIFY_CHUNK)
        if not np.array_equal(np.take(words, order[a:b], axis=0)[:, :4],
                              np.take(words, first_sorted[gid[a:b]], axis=0)[:, :4]):
            log.info("ハッシュの衝突があったので、この %d 局面は以前の方法でまとめます", n)
            del order, gid, starts, first_sorted
            return group_records_lexsort(arr, want_order)
    by_first = np.argsort(first_sorted)  # 値はすべて異なるので、安定でなくても同じ結果
    renum = np.empty(len(first_sorted), dtype=np.int32)
    renum[by_first] = np.arange(len(first_sorted), dtype=np.int32)
    first = first_sorted[by_first]
    del by_first, first_sorted
    inv = np.empty(n, dtype=np.int32)
    inv[order] = renum[gid]
    if not want_order:
        return first, inv, None
    # ハッシュ順のまとまり k (並べ替えた順で starts[k] から) を、局面の番号 renum[k] の位置へ移す。
    # 安定な並べ替えなので、まとまりの中はすでに入力順に並んでいる
    counts = np.bincount(inv, minlength=len(first))
    base = np.cumsum(counts, dtype=np.int64)
    base -= counts
    del counts
    base = base[renum]
    base -= starts
    del renum, starts
    dest = base[gid]
    del base, gid
    dest += np.arange(n, dtype=np.int64)
    grouped = np.empty(n, dtype=np.int64)
    grouped[dest] = order
    return first, inv, grouped


EVAL_ONLY_OFS = 39  # --eval-only の入力の印を一時的に置く場所 (padding)。出力では 0 に戻す
# --lambda で変えない |score| の下限 (詰みスコアと「確定しない詰みなどの上限値」31753)。BulletOu の
# score_drop_abs 31753 で学習から除かれる値なので、そのままにしておく。変えた score もこれ未満に収める
LAMBDA_SCORE_LIMIT = VALUE_MATE_IN_MAX_PLY - 1


def lambda_target(p: np.ndarray, pc: np.ndarray, lam: float, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """学習の目標値 λ × σ(score / scale) + (1 − λ) × 勝敗 がちょうど p になる (score, game_result) を返す。

    p は目標の勝率、pc は 1 − p (大きな評価値でも桁落ちしないよう別に渡す)。勝敗 r (勝ち 1 / 引き分け 0.5 / 負け 0、
    game_result は 1 / 0 / -1) は、|p − 0.5| < (1 − λ) / 2 なら引き分け、それより勝率が高ければ勝ち、低ければ負け
    (λ = 0.8875 なら 44.4〜55.6%、scale 545 の評価値でおよそ ±120 が引き分け)。
    score = scale × log((p − c × r) / (pc − c × (1 − r)))   (c = 1 − λ)。λ が 0.5 以上 1 未満なら、どの p でも成り立つ。
    この選び方だと score の符号は p の向き (有利・不利) のまま変わらない。|score| は、勝ち・負けにした局面では
    p を評価値に直した値以下になり、引き分けにした局面では約 1/λ 倍 (±120 の範囲なので十数点まで) 大きくなる。
    (引き分けだけを使うと、p が 1 − c/2 や c/2 に近い局面で score がいくらでも大きくなるので、勝ち・負けも使う)
    """
    c = 1.0 - lam
    d = 0.5 * (p - pc)  # p − 0.5 (pc から求めて、p が 1 に近くても正確に)
    r = np.where(np.abs(d) < c / 2, 0.5, np.where(d > 0, 1.0, 0.0))
    score = scale * (np.log(p - c * r) - np.log(pc - c * (1.0 - r)))
    result = np.rint(2.0 * r - 1.0).astype(np.int8)
    lim = LAMBDA_SCORE_LIMIT - 1
    return np.clip(np.rint(score), -lim, lim).astype("<i2"), result


def apply_lambda_eval_only(arr: np.ndarray, lam: float, scale: float, stats: dict[str, int]) -> None:
    """padding (EVAL_ONLY_OFS) が 1 のレコード (勝敗が評価値から引いた値の局面) の score と game_result を、
    学習の目標値が元の score の勝率 σ(score / scale) にちょうどなるように置き換える (--lambda。その場で書き換える)。"""
    step = 1 << 20  # 一時配列 (1 レコードあたり数十バイト) が大きくならないよう、100 万件ずつ処理する
    for a in range(0, len(arr), step):
        part = arr[a:a + step]
        s = np.ascontiguousarray(part[:, SCORE_OFS:SCORE_OFS + 2]).view("<i2").ravel()
        idx = np.flatnonzero((part[:, EVAL_ONLY_OFS] == 1) & (np.abs(s.astype(np.int32)) < LAMBDA_SCORE_LIMIT))
        if not len(idx):
            continue
        x = s[idx].astype(np.float64) / scale
        new_score, new_result = lambda_target(1.0 / (1.0 + np.exp(-x)), 1.0 / (1.0 + np.exp(x)), lam, scale)
        part[idx, SCORE_OFS:SCORE_OFS + 2] = new_score.view(np.uint8).reshape(-1, 2)
        part[idx, RESULT_OFS] = new_result.view(np.uint8)
        stats["eval_only"] = stats.get("eval_only", 0) + len(idx)
        stats["draw"] = stats.get("draw", 0) + int(np.count_nonzero(new_result == 0))


def dedup_records(arr: np.ndarray, mode: str = "first", trim_pct: float = 10.0,
                  space: str = "score", scale: float = 600.0, mate_conflict: str = "skip",
                  result_prior: float = 0.0, stats: dict[str, int] | None = None,
                  result_mode: str = "majority", rng: np.random.Generator | None = None,
                  eval_only: bool = False, lam: float | None = None,
                  lam_stats: dict[str, int] | None = None) -> np.ndarray:
    """PackedSfen が同じレコードを 1 件にまとめる (arr: (n, 40) uint8)。まとめ方はモジュール説明を参照。

    出力は、各局面が入力で最初に現れた順に並ぶ。
    eval_only=True なら、padding (EVAL_ONLY_OFS) が 1 のレコードは勝敗を使わない (--eval-only。モジュール説明を参照)。
    出力の padding (EVAL_ONLY_OFS) は、実際の対局のレコードがない局面 (--eval-only の入力にしかない局面) で 1、
    ほかは 0 (呼び出し側が --lambda の eval-only の処理に使い、書き出す前に 0 に戻す)。
    lam を渡すと、試合の勝率を混ぜた局面の score と game_result を、学習 (λ = lam) の目標値がちょうど
    混ぜた勝率になる組に置き換える (--lambda。lam_stats の "dup" と "draw" に数を加える)。
    stats を渡すと、詰みを優先した局面数 ("mate")、詰みが食い違った局面数 ("conflict")、
    試合の勝率を混ぜた局面数 ("result") と、そのうち試合の勝率の方が重かった局面数 ("result_major")
    を加算する。
    """
    if len(arr) == 0:
        return arr
    # 局面の番号順に並べた順序は maxabs と、勝敗を無作為に選ぶ (sample) ときだけ使う
    want_order = mode == "maxabs" or (mode != "first" and result_mode == "sample")
    first, inv, grouped = group_records(arr, want_order)
    n_groups = len(first)
    if mode == "first" or n_groups == len(arr):
        del inv, grouped
        return np.take(arr, first, axis=0)

    # メモリのピークを抑えるため、使い終わった配列はすぐに消す (del)
    n = len(arr)
    scores = np.ascontiguousarray(arr[:, SCORE_OFS:SCORE_OFS + 2]).view("<i2").ravel().astype(np.int32)
    counts = np.bincount(inv, minlength=n_groups).astype(np.int32)
    ends = np.cumsum(counts, dtype=np.int64)
    starts = (ends - counts).astype(np.int32)

    if mode == "maxabs":
        # 局面ごとに |score| が最大のレコード (同値なら入力順で後のもの) を残す。
        # 以前は np.lexsort((|score|, inv)) の各局面の末尾を取っていた。局面の番号順・入力順に並べた順序の上で
        # 「最大値と等しい最後のレコード」を取れば同じものになる
        del first, inv, ends
        a = np.abs(scores)
        del scores
        a = a[grouped]
        mx = np.maximum.reduceat(a, starts)
        hit = a == np.repeat(mx, counts)
        del a, mx
        pos = np.where(hit, np.arange(n, dtype=np.int64), -1)
        del hit
        last = np.maximum.reduceat(pos, starts)
        del pos
        keep = grouped[last]
        del grouped, last
        keep.sort()  # 値はすべて異なるので np.sort と同じ並び
        return np.take(arr, keep, axis=0)

    # 集計系: 局面ごとに score の昇順に並べ、順位で除外範囲を決める。
    # (局面の番号, score) を 1 つの整数にして直接ソートする (以前の np.lexsort((scores, inv)) と同じ並びになり、
    #  並べ替えの添字の配列を作らないので速い)
    key = inv.astype(np.int64)
    key <<= 16
    key |= scores + 32768
    key.sort()
    g = (key >> 16).astype(np.int32)
    key &= 0xFFFF
    s = key.astype(np.float64)
    s -= 32768.0
    del key
    lo, hi = s[starts], s[ends - 1]  # 局面ごとの最小・最大の score
    del ends
    if mode == "mean":
        keep = None
    else:
        rank = np.arange(n, dtype=np.int32)
        rank -= starts[g]
        cnt = counts[g]
        if mode == "median":
            keep = (rank == (cnt - 1) // 2) | (rank == cnt // 2)
        elif mode == "trimmed":
            # 片側で除く件数 = floor(件数 × PCT / 100)。cnt × (PCT / 100) の順に計算すると、29% のような値で
            # 0.29 × 100 = 28.999… になって 1 件少なくなるので、掛けてから割り、誤差の分だけ足して切り捨てる
            # (局面ごとに計算してからレコードに配る。レコードごとに計算するのと同じ値で、一時配列が小さい)
            k = np.floor(counts * trim_pct / 100.0 + 1e-9).astype(np.int32)[g]
            keep = (rank >= k) & (rank < cnt - k)
            del k
        else:
            raise ValueError(f"不明な dedup モード: {mode}")
        del rank, cnt
    if space == "winrate":
        s = 1.0 / (1.0 + np.exp(-s / scale))  # 以降 s は勝率
    if keep is None:
        agg = np.bincount(g, weights=s, minlength=n_groups) / counts
    else:
        gk = g[keep]
        agg = np.bincount(gk, weights=s[keep], minlength=n_groups) / np.bincount(gk, minlength=n_groups)
        del gk, keep
    del g, s
    if space == "winrate":
        p = np.clip(agg, 1e-12, 1.0 - 1e-12)
        agg = scale * np.log(p / (1.0 - p))
    # 全件が同じ score の局面 (重複なしの局面を含む) は元の値をそのまま使う (詰みスコアや丸め誤差を守る)
    agg = np.where(lo == hi, lo, agg)
    del lo, hi

    # 局面ごとの勝ち・負けの数と、勝敗の和 (以前は勝敗を重みにして np.bincount で足していた。重みは 8 バイトの
    # 浮動小数に直されて 1 レコードあたり 8 バイトの一時配列ができるので、勝ち・負けのレコードだけを数える。
    # 値は整数なので以前と同じ)
    results = arr[:, RESULT_OFS].view(np.int8)
    rw = results == 1
    rl = results == -1
    if eval_only:
        # 勝敗を数えるのは実際の対局のレコードだけ。実際の対局のレコードがない局面は、今までどおり全部で数える
        synth = arr[:, EVAL_ONLY_OFS] == 1
        n_real = np.bincount(inv[~synth], minlength=n_groups)
        use_all = n_real == 0
        countable = ~synth | use_all[inv]
        rw &= countable
        rl &= countable
        if stats is not None:
            n_syn = np.bincount(inv[synth], minlength=n_groups)
            stats["eval_only_with_real"] = stats.get("eval_only_with_real", 0) + int(
                np.count_nonzero((n_syn > 0) & (n_real > 0)))
            stats["eval_only_records_with_real"] = stats.get("eval_only_records_with_real", 0) + int(
                n_syn[n_real > 0].sum())
            del n_syn
        res_counts = np.where(use_all, counts, n_real).astype(np.int32)
    else:
        countable = None
        use_all = None
        res_counts = counts
    n_res_win = np.bincount(inv[rw], minlength=n_groups)
    n_res_loss = np.bincount(inv[rl], minlength=n_groups)
    other = ~(rw | rl)
    del rw, rl
    other &= results != 0  # -1・0・1 以外の値 (壊れたレコード) も以前と同じく和に入れる
    if countable is not None:
        other &= countable
    result_sum = n_res_win - n_res_loss
    if other.any():
        result_sum = result_sum + np.bincount(inv[other], weights=results[other], minlength=n_groups)
    del other
    # 勝ちと負けの両方を含む重複局面 (多数決にすると勝率の情報が失われる局面) の数 (stats 用)
    n_mixed = int(np.count_nonzero((n_res_win > 0) & (n_res_loss > 0)))
    del n_res_win, n_res_loss

    # 試合の勝率を混ぜる (重複した局面だけ。詰みの局面は後で詰みの優先が上書きする)
    blended = np.zeros(n_groups, dtype=bool)
    p_blend = None
    if result_prior > 0:
        eval_wr = 1.0 / (1.0 + np.exp(-agg / scale))
        wins = (result_sum + res_counts) / 2.0  # 勝ち + 0.5 × 引き分け
        p = np.clip((wins + result_prior * eval_wr) / (res_counts + result_prior), 1e-12, 1.0 - 1e-12)
        lim = VALUE_MATE_IN_MAX_PLY - 1  # 詰みスコアと取り違えないよう詰みの範囲には入れない
        mixed = np.clip(scale * np.log(p / (1.0 - p)), -lim, lim)
        # --eval-only のときは、実際の対局のレコードが 2 件以上ある局面だけに混ぜる
        blended = (counts > 1) if countable is None else (n_real > 1)
        agg = np.where(blended, mixed, agg)
        if lam is not None:
            p_blend = p  # --lambda で、混ぜた勝率から score と勝敗の組を求め直す
        del eval_wr, wins, p, mixed

    # 詰みの優先 (trimmed / median で除外された分も含め、重複全体の詰みを見る)。
    # 詰みのレコードは少ないので、詰みのレコードだけで数と和を求める (全レコードを重みにするより速く、
    # 一時配列も小さい。値は整数の和なので以前と同じ)
    win = scores >= VALUE_MATE_IN_MAX_PLY
    loss = scores <= -VALUE_MATE_IN_MAX_PLY
    iw = inv[win]
    n_win = np.bincount(iw, minlength=n_groups)
    sum_win = np.bincount(iw, weights=scores[win], minlength=n_groups)
    del iw
    il = inv[loss]
    n_loss = np.bincount(il, minlength=n_groups)
    sum_loss = np.bincount(il, weights=scores[loss], minlength=n_groups)
    del il
    only_win = (n_win > 0) & (n_loss == 0)
    only_loss = (n_loss > 0) & (n_win == 0)
    conflict = (n_win > 0) & (n_loss > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        agg = np.where(only_win, sum_win / n_win, agg)
        agg = np.where(only_loss, sum_loss / n_loss, agg)
    del sum_win, sum_loss
    if conflict.any() and mate_conflict == "last":
        mate_idx = np.nonzero(win | loss)[0]
        last = np.full(n_groups, -1, dtype=np.int64)
        np.maximum.at(last, inv[mate_idx], mate_idx)  # 局面ごとに入力順で最後の詰み
        agg = np.where(conflict, scores[np.maximum(last, 0)], agg)
        del mate_idx, last
    del win, loss
    if stats is not None:
        # 重複のない局面は数えない
        stats["mate"] = stats.get("mate", 0) + int(np.count_nonzero((only_win | only_loss) & (counts > 1)))
        stats["conflict"] = stats.get("conflict", 0) + int(np.count_nonzero(conflict))
        if result_prior > 0:
            used = blended & (n_win == 0) & (n_loss == 0)
            stats["result"] = stats.get("result", 0) + int(np.count_nonzero(used))
            stats["result_major"] = stats.get("result_major", 0) + int(
                np.count_nonzero(used & (res_counts >= result_prior)))
            del used
        stats["result_mixed"] = stats.get("result_mixed", 0) + n_mixed
    # --lambda: 試合の勝率を混ぜた局面 (詰みを優先した局面を除く)
    lam_sel = (blended & (n_win == 0) & (n_loss == 0)) if p_blend is not None else None
    del scores, n_win, n_loss, only_win, only_loss, blended
    if result_mode == "sample":
        # 局面ごとに、重複したレコードから 1 件を一様に選んでその勝敗を使う
        if rng is None:
            rng = np.random.default_rng()
        # (grouped は局面の番号の順に並べた順序なので、局面 g は starts[g]..ends[g]-1)
        if countable is not None:
            # 局面ごとに実際の対局のレコードを前に並べ、その中 (なければ全部) から選ぶ
            gpos = np.repeat(np.arange(n_groups, dtype=np.int64), counts)
            grouped = grouped[np.lexsort(((arr[grouped, EVAL_ONLY_OFS] == 1), gpos))]
            del gpos
        off = np.minimum(np.floor(rng.random(n_groups) * res_counts).astype(np.int64),
                         res_counts.astype(np.int64) - 1)
        new_result = results[grouped[starts.astype(np.int64) + off]].astype(np.int8)
        del off
    elif result_mode == "majority":
        new_result = np.sign(result_sum).astype(np.int8)
    else:
        raise ValueError(f"不明な --dedup-result: {result_mode}")
    del inv, grouped, result_sum, counts, starts
    new_score = np.clip(np.rint(agg), -32767, 32767).astype("<i2")
    del agg
    if lam_sel is not None and lam_sel.any():
        pb = p_blend[lam_sel]
        new_score[lam_sel], new_result[lam_sel] = lambda_target(pb, 1.0 - pb, lam, scale)
        if lam_stats is not None:
            lam_stats["dup"] = lam_stats.get("dup", 0) + int(np.count_nonzero(lam_sel))
            lam_stats["draw"] = lam_stats.get("draw", 0) + int(np.count_nonzero(new_result[lam_sel] == 0))
        del pb
    del lam_sel, p_blend
    # 実際の対局のレコードがない局面の印 (--lambda の eval-only の処理に使う。呼び出し側で 0 に戻す)
    marker = use_all.astype(np.uint8) if use_all is not None else None

    if mate_conflict == "skip" and conflict.any():
        # 詰みが食い違った局面は出力しない (出力を作ってから除くと、出力の大きさの配列がもう 1 つできるので先に除く)
        ok = ~conflict
        first, new_score, new_result = first[ok], new_score[ok], new_result[ok]
        if marker is not None:
            marker = marker[ok]
        del ok
    del conflict
    out = np.take(arr, first, axis=0)  # 局面ごとの最初の 1 件 (最初に現れた順。コピー)
    del first
    out[:, SCORE_OFS:SCORE_OFS + 2] = new_score.view(np.uint8).reshape(-1, 2)
    out[:, RESULT_OFS] = new_result.view(np.uint8)
    if eval_only:
        out[:, EVAL_ONLY_OFS] = marker
    return out


DedupFn = Callable[[np.ndarray], np.ndarray]
LambdaFn = Callable[[np.ndarray], None]


def finish_eval_only(arr: np.ndarray, lam_eval: LambdaFn | None) -> None:
    """--eval-only の印 (padding) を書き出す前に 0 に戻す。--lambda の eval-only の処理があれば先に行う。"""
    if lam_eval is not None:
        lam_eval(arr)
    arr[:, EVAL_ONLY_OFS] = 0


def shuffle_in_memory(inputs: list[Path], counts: list[int], output: Path, rng: np.random.Generator,
                      dedup: DedupFn | None, eval_only: set[Path] | None = None,
                      lam_eval: LambdaFn | None = None) -> tuple[int, int]:
    arr = np.empty((sum(counts), RECORD), dtype=np.uint8)
    pos = 0
    for p, n in zip(inputs, counts):
        read_records_into(p, arr[pos:pos + n])
        if eval_only:
            arr[pos:pos + n, EVAL_ONLY_OFS] = 1 if p in eval_only else 0
        pos += n
    n_in = len(arr)
    if dedup is not None:
        arr = dedup(arr)
    if eval_only:
        finish_eval_only(arr, lam_eval)
    perm = rng.permutation(len(arr))
    with open(output, "wb") as f:
        write_permuted(f, arr, perm)
    return n_in, len(arr)


RESPLIT_SLACK = 1.5  # バケットが予定の大きさのこの倍を超えたら、さらに分けてから処理する
MAX_OPEN_BUCKETS = 900  # 同時に開く一時ファイルの数の上限 (OS のファイル数の上限に収める)


def split_bucket(path: Path, size: int, k: int, dedup: bool, seed: int, level: int,
                 rng: np.random.Generator, buf_records: int) -> tuple[list[Path], np.ndarray]:
    """バケットの一時ファイルを k 個にさらに分ける (同じ局面は同じ小分けに入る。--dedup でないときは乱数で分ける)。

    小分けの中の順番は元のバケットの中の順番 (入力の順) のまま。元のファイルは消す。"""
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
                if dedup:
                    # 1 段目と違う seed のハッシュで分ける (1 段目のバケットの中ではハッシュの剰余がそろっているため)
                    ids = (sfen_hash(chunk, (seed + 0x9E3779B97F4A7C15 * level) & MASK64) % np.uint64(k)).astype(np.uint16)
                else:
                    ids = rng.integers(0, k, size=n).astype(np.uint16)
                order = np.argsort(ids, kind="stable")
                cnt = np.bincount(ids, minlength=k)
                bounds = np.zeros(k + 1, dtype=np.int64)
                np.cumsum(cnt, out=bounds[1:])
                sizes += cnt
                for j in np.flatnonzero(cnt).tolist():
                    write_rows(files[j], chunk, order[bounds[j]:bounds[j + 1]], wbuf)
                done += n
    finally:
        for fp in files:
            fp.close()
    path.unlink()
    return sub_paths, sizes


def shuffle_external(inputs: list[Path], counts: list[int], output: Path, rng: np.random.Generator,
                     dedup: DedupFn | None, seed: int, n_buckets: int, chunk_records: int,
                     tmpdir: Path, eval_only: set[Path] | None = None, budget_records: int | None = None,
                     lam_eval: LambdaFn | None = None) -> tuple[int, int]:
    """budget_records: 1 回にメモリで処理してよいレコード数の目安。バケットがこの RESPLIT_SLACK 倍を超えたら
    (同じ局面がとても多い --dedup や、バケットの数を上限で抑えたとき)、さらに小分けにしてから処理する。"""
    n_in = n_out = 0
    bucket_sizes = np.zeros(n_buckets, dtype=np.int64)
    with tempfile.TemporaryDirectory(prefix="psv_shuffle_", dir=tmpdir) as td:
        bucket_paths = [Path(td) / f"bucket_{i:05d}.bin" for i in range(n_buckets)]
        files = [open(bp, "wb") for bp in bucket_paths]
        try:
            # パス 1: バケットへの振り分け。読み込み用のバッファは 1 回だけ確保して使い回す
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
                        if eval_only:
                            chunk[:, EVAL_ONLY_OFS] = 1 if path in eval_only else 0
                        if dedup is not None:
                            ids = (sfen_hash(chunk, seed) % np.uint64(n_buckets)).astype(np.uint16)
                        else:
                            ids = rng.integers(0, n_buckets, size=n).astype(np.uint16)
                        # バケット番号 (16 bit) の安定ソートは基数ソートになる (64 bit の整数より数倍速い)
                        order = np.argsort(ids, kind="stable")
                        sizes = np.bincount(ids, minlength=n_buckets)
                        del ids
                        bounds = np.zeros(n_buckets + 1, dtype=np.int64)
                        np.cumsum(sizes, out=bounds[1:])
                        bucket_sizes += sizes
                        for b in np.flatnonzero(sizes).tolist():
                            write_rows(files[b], chunk, order[bounds[b]:bounds[b + 1]], wbuf)
                        del order
                        done += n
                        n_in += n
                    log.info("振り分け: %s (%d 局面) 済 %.0fs", path, total, time.monotonic() - t0)
            chunk = None  # buf の一部を指したままだと、del しても buf のメモリが空かない
            del buf, wbuf, chunk
        finally:
            for f in files:
                f.close()

        # パス 2: バケットごとにシャッフルして出力。読み込み用のバッファは最大のバケットに合わせて確保する
        # (大きすぎるバケットはさらに小分けにするので、予定の RESPLIT_SLACK 倍まで。小分けにできないほど
        #  同じ局面が多いときだけ、その大きさに広げる)
        limit = int(budget_records * RESPLIT_SLACK) if budget_records else None
        order = rng.permutation(n_buckets)  # バケットの出力順もランダムにする
        cap = int(bucket_sizes.max()) if limit is None else min(int(bucket_sizes.max()), limit)
        state = {"bbuf": np.empty((max(1, cap), RECORD), dtype=np.uint8), "n_out": 0, "resplit": 0, "big": 0}

        def process(bp: Path, size: int, level: int, out) -> None:
            if limit is not None and size > limit and level < 4:
                k = min(MAX_OPEN_BUCKETS, max(2, math.ceil(size / budget_records)))
                subs, sub_sizes = split_bucket(bp, size, k, dedup is not None, seed, level + 1, rng, chunk_records)
                state["resplit"] += 1
                # 小分けにしても小さくならない (同じ局面がほとんど) なら、それ以上は分けない
                next_level = level + 1 if int(sub_sizes.max()) < 0.9 * size else 4
                for j in rng.permutation(k).tolist():
                    process(subs[j], int(sub_sizes[j]), next_level, out)
                return
            if size > len(state["bbuf"]):
                state["big"] = max(state["big"], size)
                state["bbuf"] = None
                state["bbuf"] = np.empty((size, RECORD), dtype=np.uint8)
            arr = state["bbuf"][:size]
            read_records_into(bp, arr)
            if dedup is not None:
                arr = dedup(arr)
            if eval_only:
                finish_eval_only(arr, lam_eval)
            perm = rng.permutation(len(arr))
            write_permuted(out, arr, perm)
            state["n_out"] += len(arr)
            del arr, perm
            bp.unlink()

        with open(output, "wb") as out:
            for k, b in enumerate(order, 1):
                process(bucket_paths[b], int(bucket_sizes[b]), 0, out)
                if k % max(1, n_buckets // 20) == 0 or k == n_buckets:
                    log.info("シャッフル出力: %d/%d バケット %.0fs", k, n_buckets, time.monotonic() - t0)
        n_out = state["n_out"]
        if state["resplit"]:
            log.info("大きすぎるバケット %d 個は、さらに小分けにして処理しました", state["resplit"])
        if state["big"]:
            log.warning("同じ局面がとても多いバケットがあり、%d 局面 (%.1f GiB) を 1 度にメモリで処理しました",
                        state["big"], state["big"] * RECORD / 2**30)
    return n_in, n_out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="PSV ファイルを 1 本に結合してシャッフルする (tatara の --data 用)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("inputs", type=Path, nargs="*", help="入力 PSV ファイル (複数可、*.psv のようなワイルドカードも可)")
    p.add_argument("--input-list", type=Path, action="append", metavar="TXT",
                   help="入力 PSV のパスを 1 行に 1 つ書いたテキストファイル (何個でも可、複数回指定可)。"
                        "相対パスはこのファイルのあるフォルダから見た位置。例: dir /b /s *.psv > list.txt")
    p.add_argument("-o", "--output", type=Path, required=True, help="出力 PSV ファイル (上書き)")
    p.add_argument("--seed", type=int, default=None, help="乱数 seed (省略時は毎回異なる)")
    p.add_argument("--memory-mib", type=int, default=4096,
                   help="メモリ上で一括シャッフルするかを決める目安 (MiB)。入力合計がこの 1/3 以下 (--dedup 時は 1/4 以下) なら"
                        "メモリ上で一括シャッフル、それより大きければバケットに分けて外部シャッフル "
                        "(判定は以前の版と同じなので同じ seed なら同じ結果になる。実際に使うメモリはこの値の約 3/4 まで。"
                        "並べ替えだけなら約 4 割まで)")
    p.add_argument("--tmpdir", type=Path, default=None,
                   help="一時ファイルの置き場所 (省略時は出力ファイルと同じディレクトリ)")
    p.add_argument("--dedup", action="store_true", help="同一局面 (PackedSfen 一致) を 1 件にまとめる")
    p.add_argument("--dedup-mode", choices=DEDUP_MODES, default=None,
                   help="同一局面のまとめ方 (指定すると --dedup も有効になる。省略時 first)。"
                        "first=最初の1件 maxabs=|score|最大 mean=平均 trimmed=上下を除いた平均 median=中央値")
    p.add_argument("--dedup-trim", type=float, default=10.0, metavar="PCT",
                   help="trimmed で上位・下位それぞれから除く割合 (%%)。件数×PCT/100 を切り捨てた件数を片側から除く")
    p.add_argument("--dedup-space", choices=["score", "winrate"], default="score",
                   help="mean/trimmed/median を評価値のまま集計するか、勝率に変換して集計するか")
    p.add_argument("--dedup-result-prior", type=float, default=0.0, metavar="K",
                   help="重複した局面の score に試合の勝率を混ぜる。K は評価値の重み (何局ぶんとみなすか)。"
                        "重複数が K を超える局面では試合の勝率の方が重くなる。0 で無効。推奨 100 "
                        "(mean/trimmed/median のときだけ使える)")
    p.add_argument("--dedup-mate-conflict", choices=["skip", "last"], default="skip",
                   help="mean/trimmed/median で、同じ局面に手番側が詰ます詰みと詰まされる詰みが両方あるときの扱い。"
                        "skip=その局面を出力しない, last=入力順で最後の詰みを採用")
    p.add_argument("--dedup-scale", type=float, default=None,
                   help="winrate 変換の係数: 勝率 = 1 / (1 + exp(-score / SCALE))。学習側の設定 "
                        "(BulletOu の wrm_target_scaling) と同じ値にする。省略時は 600 (警告を出す)")
    p.add_argument("--dedup-result", choices=["sample", "majority"], default="sample",
                   help="集計系 (mean/trimmed/median) で、まとめた局面の game_result の決め方。"
                        "sample=重複から 1 件を無作為に選んだ勝敗 (期待値が実際の勝率と一致する), "
                        "majority=多数決 (以前の動作。互角に近い局面でも勝ち/負けに丸められる)")
    p.add_argument("--eval-only", type=Path, nargs="+", default=[], metavar="PSV",
                   help="勝敗が実際の対局の結果でない入力 (--output-branch / --output-better / psv_rescore.py の出力など。"
                        "ワイルドカードも可)。出力には含め、同じ局面の score の集計にも使うが、"
                        "--dedup-result-prior の試合の勝率と game_result には使わない (先頭の説明を参照)。"
                        "ほかの入力と別に、ここにだけ書く")
    p.add_argument("--lambda", dest="lam", type=float, default=None, metavar="L",
                   help="学習 (BulletOu) の lambda。指定すると、学習で λ × 評価値の勝率 + (1 − λ) × 勝敗 を計算したときに"
                        "ちょうど狙った勝率になるよう、score と game_result の組を置き換える (先頭の説明を参照)。"
                        "0.5 以上 1 未満。--dedup-scale も学習の wrm_target_scaling と同じ値で指定する")
    p.add_argument("--lambda-scope", choices=["both", "dup", "eval-only"], default="both",
                   help="--lambda を適用する局面。dup=試合の勝率を混ぜた重複局面 (--dedup-result-prior が必要), "
                        "eval-only=実際の対局のレコードがない --eval-only の局面, both=両方")
    p.add_argument("--force", action="store_true", help="出力ファイルが既にあっても上書きする")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")

    if args.eval_only and not args.inputs and not args.input_list:
        raise SystemExit("--eval-only のほかに、実際の対局の入力 PSV を指定してください")
    inputs = collect_inputs(args.inputs, args.input_list, log.warning)
    eval_only: set[Path] = set()
    if args.eval_only:
        eo = collect_inputs(args.eval_only, None, log.warning)
        both = sorted(set(inputs) & set(eo))
        if both:
            raise SystemExit(f"同じファイルが入力と --eval-only の両方にあります: {both[0]}")
        inputs = inputs + eo
        eval_only = set(eo)
        if (args.dedup or args.dedup_mode is not None) and (args.dedup_mode or "first") not in ("mean", "trimmed", "median"):
            raise SystemExit("--eval-only で重複をまとめるときは、--dedup-mode mean / trimmed / median にしてください "
                             "(first / maxabs は 1 件をそのまま残すので、勝敗を分けて扱えません)")
    output = args.output.resolve()
    for x in inputs:
        if x == output:
            raise SystemExit(f"入力と出力が同じファイルです: {x}")
    if output.exists() and not args.force:
        raise SystemExit(f"出力ファイルが既にあります (上書きするなら --force): {output}")
    if args.dedup_result_prior < 0:
        raise SystemExit("--dedup-result-prior は 0 以上を指定してください")
    if args.dedup_result_prior > 0 and (args.dedup_mode or "first") not in ("mean", "trimmed", "median"):
        raise SystemExit("--dedup-result-prior は --dedup-mode mean / trimmed / median と組み合わせてください")
    if not 0.0 <= args.dedup_trim < 50.0:
        raise SystemExit("--dedup-trim は 0 以上 50 未満で指定してください")
    lam_dup = lam_eo = False
    if args.lam is not None:
        if not 0.5 <= args.lam < 1.0:
            raise SystemExit("--lambda は 0.5 以上 1 未満で指定してください (1.0 なら学習で勝敗を使わないので不要です)")
        if args.dedup_scale is None:
            raise SystemExit("--lambda には --dedup-scale (学習の wrm_target_scaling と同じ値) も指定してください")
        lam_dup = args.lambda_scope in ("both", "dup") and args.dedup_result_prior > 0
        lam_eo = args.lambda_scope in ("both", "eval-only") and bool(eval_only)
        if args.lambda_scope in ("both", "dup") and args.dedup_result_prior <= 0:
            log.warning("--dedup-result-prior がないので、--lambda は重複局面には何もしません")
        if args.lambda_scope in ("both", "eval-only") and not eval_only:
            log.warning("--eval-only の入力がないので、--lambda は eval-only の局面には何もしません")
        if not (lam_dup or lam_eo):
            raise SystemExit("--lambda を適用する局面がありません (--lambda-scope と、--dedup-result-prior / --eval-only を確認してください)")
    if args.dedup_scale is None:
        if args.dedup_space == "winrate" or args.dedup_result_prior > 0:
            log.warning("--dedup-scale が指定されていないので 600 を使います。psv_fit_scale.py で測った S "
                        "(学習の wrm_target_scaling と同じ値) を指定してください")
        args.dedup_scale = 600.0
    if args.dedup_scale <= 0:
        raise SystemExit("--dedup-scale は正の値を指定してください")
    seed = args.seed if args.seed is not None else int.from_bytes(os.urandom(8), "little")
    dedup: DedupFn | None = None
    mate_stats: dict[str, int] = {}
    lam_stats: dict[str, int] = {}
    lam_eval: LambdaFn | None = None
    if lam_eo:
        lam_eval = functools.partial(apply_lambda_eval_only, lam=args.lam, scale=args.dedup_scale, stats=lam_stats)
    if args.dedup or args.dedup_mode is not None:
        mode = args.dedup_mode or "first"
        # 勝敗の無作為抽出には、並べ替えとは別の乱数列を使う (同じ seed なら並べ替えの結果は以前と変わらない)
        result_rng = np.random.default_rng([seed & MASK64, 0x5EED])
        dedup = functools.partial(dedup_records, mode=mode, trim_pct=args.dedup_trim,
                                  space=args.dedup_space, scale=args.dedup_scale,
                                  mate_conflict=args.dedup_mate_conflict,
                                  result_prior=args.dedup_result_prior, stats=mate_stats,
                                  result_mode=args.dedup_result, rng=result_rng, eval_only=bool(eval_only),
                                  lam=args.lam if lam_dup else None, lam_stats=lam_stats)
        desc = mode
        if mode == "trimmed":
            desc += f" {args.dedup_trim:g}%"
        if mode in ("mean", "trimmed", "median") and args.dedup_space == "winrate":
            desc += f" (winrate, scale={args.dedup_scale:g})"
        if mode in ("mean", "trimmed", "median"):
            desc += f" 詰みの食い違い={args.dedup_mate_conflict} 勝敗={args.dedup_result}"
        if args.dedup_result_prior > 0:
            desc += f" 試合の勝率を混ぜる K={args.dedup_result_prior:g}"
        log.info("重複のまとめ方: %s", desc)
        if args.dedup_result_prior > 0 and not lam_dup:
            log.info("注意: --dedup-result-prior で重複局面の score に試合の勝率が入るので、学習は λ=1.0 "
                     "(勝敗項なし) を勧めます。λ<1 だと試合の結果を二重に使います "
                     "(--lambda を付けると、λ<1 でも二重にならないようにできます)")
    if args.lam is not None:
        where = " と ".join(x for x, on in (("試合の勝率を混ぜた重複局面", lam_dup), ("--eval-only の局面", lam_eo)) if on)
        log.info("λ を見越した score: %s を、学習 (lambda=%g, wrm_target_scaling=%g, offset 0) の目標値が"
                 "狙った勝率になる score と勝敗の組にします。学習の設定はこの値と同じにしてください",
                 where, args.lam, args.dedup_scale)
    if output.suffix.lower() == ".hcpe":
        raise SystemExit("出力の拡張子が .hcpe だと tatara が HCPE として読むので、別の拡張子にしてください")

    counts = [record_count(x) for x in inputs]
    total = sum(counts)
    total_bytes = total * RECORD
    mem = args.memory_mib * 1024 * 1024
    rng = np.random.default_rng(seed)
    log.info("入力 %d ファイル, %d 局面 (%.2f GiB), seed=%d", len(inputs), total,
             total_bytes / 2**30, seed)
    if eval_only:
        n_eo = sum(c for x, c in zip(inputs, counts) if x in eval_only)
        log.info("勝敗を使わない入力 (--eval-only): %d ファイル, %d 局面 (%s)", len(eval_only), n_eo,
                 ", ".join(x.name for x in inputs if x in eval_only))

    t0 = time.monotonic()
    tmp_out = output.with_name(output.name + ".tmp")
    try:
        # メモリ上で一括にするか・バケットの数の判定は、同じ seed で以前の版と同じ結果になるよう以前のままにする
        # (1,500 万局面での実測のピークは、以前の版は並べ替えだけなら入力の約 2.3 倍、重複除去ありは最大約 4 倍
        #  だった。今の版は約 1.3 倍と約 2.9 倍なので、この倍率には余裕がある)
        factor = 4 if dedup is not None else 3
        if total_bytes * factor <= mem:
            n_in, n_out = shuffle_in_memory(inputs, counts, tmp_out, rng, dedup, eval_only, lam_eval)
        else:
            # 1 バケットの処理でも上と同じ倍率のメモリを使うので、1 バケットを mem / factor 以下にする
            n_buckets = max(2, math.ceil(total_bytes * factor / mem))
            # 一時ファイルを同時に開くので、バケットは OS のファイル数の上限 (Linux 既定 1024) に収まる数にする。
            # それより多く要るとき (入力がとても大きいか --memory-mib が小さいとき) は、パス 2 でバケットを
            # さらに小分けにする (以前はエラーで止まっていた)
            budget_records = max(1, mem // factor // RECORD)
            if n_buckets > MAX_OPEN_BUCKETS:
                log.info("バケットが %d 個要るので、%d 個に分けてから、それぞれをさらに小分けにします", n_buckets, MAX_OPEN_BUCKETS)
                n_buckets = MAX_OPEN_BUCKETS
            chunk_records = max(1024, mem // 4 // RECORD)
            tmpdir = (args.tmpdir or output.parent).resolve()
            tmpdir.mkdir(parents=True, exist_ok=True)  # 無ければ作る
            log.info("外部シャッフル: %d バケット (1 バケット約 %.0f MiB), 一時ディレクトリ %s",
                     n_buckets, total_bytes / n_buckets / 2**20, tmpdir)
            n_in, n_out = shuffle_external(inputs, counts, tmp_out, rng, dedup, seed, n_buckets,
                                           chunk_records, tmpdir, eval_only, budget_records, lam_eval)
        os.replace(tmp_out, output)
    except MemoryError:
        tmp_out.unlink(missing_ok=True)
        raise SystemExit(
            "メモリが足りません。--memory-mib を今の半分くらいに下げて実行し直してください "
            "(バケットが増えて 1 回に処理する量が減るので、使うメモリが減ります)。"
            "ほかにメモリを使っているプログラムがあれば閉じてください") from None
    except BaseException:
        tmp_out.unlink(missing_ok=True)
        raise

    msg = f"完了: {n_out} 局面 → {output} ({time.monotonic() - t0:.0f}s)"
    if dedup is not None:
        msg += f"  重複除去 {n_in - n_out} 件 ({(n_in - n_out) / max(1, n_in):.1%})"
        if mate_stats:
            msg += f"  詰み優先 {mate_stats['mate']} 局面"
            if args.dedup_mate_conflict == "skip":
                msg += f"  詰みの食い違いで除外 {mate_stats['conflict']} 局面"
            else:
                msg += f"  詰みの食い違い {mate_stats['conflict']} 局面 (最後の詰みを採用)"
            if args.dedup_result_prior > 0:
                msg += (f"  試合の勝率を混ぜた {mate_stats['result']} 局面"
                        f" (うち試合の勝率の方が重い {mate_stats['result_major']} 局面)")
            if eval_only and "eval_only_with_real" in mate_stats:
                msg += (f"  --eval-only のレコードが実際の対局の局面と重なった {mate_stats['eval_only_with_real']} 局面"
                        f" ({mate_stats['eval_only_records_with_real']} 件。勝敗には使わず score の集計だけに使った)")
            if "result_mixed" in mate_stats:
                msg += (f"  勝ちと負けの両方を含む重複局面 {mate_stats['result_mixed']} "
                        f"(勝敗は {args.dedup_result} で決定)")
    if args.lam is not None:
        n_lam = lam_stats.get("dup", 0) + lam_stats.get("eval_only", 0)
        msg += (f"  λ を見越した score {n_lam} 局面 (重複局面 {lam_stats.get('dup', 0)}、"
                f"--eval-only {lam_stats.get('eval_only', 0)}。うち勝敗を引き分けにした {lam_stats.get('draw', 0)})")
    log.info(msg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
