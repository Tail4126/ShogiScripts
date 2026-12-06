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
最初からやり直すときは --restart (--force でも同じ。出力ファイルがすでにあるときの上書きも、これを付ける)。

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
  - yo_selfplay_psv.py と同じフォルダに置いて実行する (エンジンの操作と評価値の読み取りを使い回す)。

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
import glob
import hashlib
import json
import logging
import math
import os
import random
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # 同じフォルダの yo_selfplay_psv.py を使う
import yo_selfplay_psv as ysp  # noqa: E402

try:
    import cshogi
except ImportError:  # --analyze-only の王手の割合以外は cshogi なしでは動かない
    cshogi = None

log = logging.getLogger("psv_rescore")

RECORD = 40
PSV_DTYPE = np.dtype([("sfen", "V32"), ("score", "<i2"), ("move", "<u2"), ("ply", "<u2"),
                      ("result", "i1"), ("pad", "u1")])
assert PSV_DTYPE.itemsize == RECORD

CHUNK = 64  # 1 回にエンジン 1 つへ渡す局面数 (隣り合う局面を同じエンジンで探索すると置換表が役に立つ)
PROGRESS_VERSION = 1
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

    def column(self, name: str) -> np.ndarray:
        """全レコードの 1 つの欄 (ファイルの順につなげたもの)。"""
        return np.concatenate([m[name] for m in self.maps]) if self.maps else np.empty(0, PSV_DTYPE[name])

    def signature(self) -> list:
        return [[str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns] for p in self.paths]


def expand_inputs(paths: list[Path]) -> list[Path]:
    """Windows のコマンドプロンプトは tree.w*.psv を展開しないので、ワイルドカードはここで展開する。"""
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


def king_ok(sfen: np.ndarray) -> np.ndarray:
    """PackedSfen の玉の升 (先頭から 2〜8 bit 目と 9〜15 bit 目) が 81 未満か。

    81 以上だと cshogi がプロセスごと落ちる (psv_check.py と同じ確認)。"""
    b = sfen.view(np.uint8).reshape(-1, 32)
    return ((b[:, 0] >> 1) < 81) & ((b[:, 1] & 0x7F) < 81)


def unique_first(sfen: np.ndarray) -> np.ndarray:
    """局面 (PackedSfen) ごとに最初に出てきたレコードの通し番号 (昇順)。"""
    if len(sfen) == 0:
        return np.empty(0, dtype=np.int64)
    _, first = np.unique(sfen, return_index=True)
    first.sort()
    return first.astype(np.int64)


# ---------------------------------------------------------------------------
# 解析
# ---------------------------------------------------------------------------


def pct(a: np.ndarray, qs=(0, 1, 10, 50, 90, 99, 100)) -> str:
    if len(a) == 0:
        return "-"
    v = np.percentile(a, qs, method="lower")
    return "  ".join(f"{q}%:{int(x)}" for q, x in zip(qs, v))


def analyze(inp: Inputs, check_sample: int, seed: int) -> None:
    total = inp.total
    print(f"入力 {len(inp.paths)} ファイル / {total:,} レコード ({total * RECORD / 2**30:.2f} GiB)")
    for p, t in zip(inp.paths, inp.tails):
        if t:
            print(f"  注意: {p} の末尾 {t} バイトは書きかけなので無視します")
    if total == 0:
        return
    sfen = inp.column("sfen")
    ply = inp.column("ply")
    score = inp.column("score").astype(np.int32)
    move = inp.column("move")
    result = inp.column("result")
    ok = king_ok(sfen)
    first = unique_first(sfen[ok])
    n_uni = len(first)
    print(f"異なる局面 {n_uni:,} ({n_uni / total:.1%})  重複 {total - n_uni:,}")
    _, counts = np.unique(sfen[ok], return_counts=True)
    if len(counts):
        print(f"  同じ局面の出現回数: 平均 {counts.mean():.2f}  最大 {counts.max():,}  "
              f"1 回だけ {np.mean(counts == 1):.1%}  10 回以上 {np.mean(counts >= 10):.1%}")
    if (~ok).any():
        print(f"  玉の升が壊れたレコード {int((~ok).sum()):,} 個 (読み飛ばします)")
    print(f"gamePly    : {pct(ply)}")
    print(f"静的評価   : {pct(score)}")
    a = np.abs(score)
    print("  |静的評価| : " + "  ".join(f">={t}:{np.mean(a >= t):.1%}" for t in (500, 1000, 2000, 3000, 10000)))
    if (move != 0).any() or (result != 0).any():
        print(f"注意: 指し手 ({np.mean(move != 0):.1%}) や勝敗 ({np.mean(result != 0):.1%}) が入ったレコードがあります。"
              "サンプリングの PSV ではなく、普通の教師の PSV が混ざっていませんか")
    if cshogi is None:
        print("(cshogi がないので王手の局面の割合は調べません)")
        return
    rng = np.random.default_rng(seed)
    idx = ok.nonzero()[0]
    if check_sample and len(idx) > check_sample:
        idx = np.sort(rng.choice(idx, check_sample, replace=False))
    board = cshogi.Board()
    buf = np.empty(32, dtype=np.uint8)
    n_check = n_term = n_decl = 0
    for r in inp.records(idx):
        buf[:] = np.frombuffer(r["sfen"].tobytes(), dtype=np.uint8)
        board.set_psfen(buf)
        n_check += board.is_check()
        if board.is_game_over():
            n_term += 1
        elif board.is_nyugyoku():
            n_decl += 1
    n = len(idx)
    print(f"局面の検査 ({n:,} 局面{'。抜き出し' if n < len(ok) else ''}): 王手されている {n_check / n:.1%}  "
          f"指し手なし {n_term / n:.2%}  宣言勝ちできる {n_decl / n:.2%}")


# ---------------------------------------------------------------------------
# 選別
# ---------------------------------------------------------------------------


def select(inp: Inputs, cfg: argparse.Namespace) -> tuple[np.ndarray, dict]:
    """探索し直す局面の通し番号 (昇順) と、選別の内訳。"""
    info: dict = {"total": inp.total}
    sfen = inp.column("sfen")
    ok = king_ok(sfen)
    info["bad_king"] = int((~ok).sum())
    if cfg.dedup:
        sel = ok.nonzero()[0][unique_first(sfen[ok])]
        info["after_dedup"] = len(sel)
    else:
        sel = ok.nonzero()[0].astype(np.int64)
    del sfen
    if cfg.min_ply > 1 or cfg.max_ply is not None:
        ply = inp.column("ply")[sel]
        m = ply >= cfg.min_ply
        if cfg.max_ply is not None:
            m &= ply <= cfg.max_ply
        sel = sel[m]
        info["after_ply"] = len(sel)
    if cfg.max_static is not None:
        sc = np.abs(inp.column("score")[sel].astype(np.int32))
        sel = sel[sc <= cfg.max_static]
        info["after_static"] = len(sel)
    rng = np.random.default_rng(cfg.seed)
    if cfg.sample_rate < 1.0:
        sel = sel[rng.random(len(sel)) < cfg.sample_rate]
        info["after_rate"] = len(sel)
    if cfg.max_positions is not None and len(sel) > cfg.max_positions:
        sel = np.sort(rng.choice(sel, cfg.max_positions, replace=False))
        info["after_max"] = len(sel)
    info["selected"] = len(sel)
    return sel.astype(np.int64), info


def selection_digest(sel: np.ndarray) -> str:
    return hashlib.blake2b(sel.astype("<i8").tobytes(), digest_size=16).hexdigest()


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


class Worker:
    """1 つのエンジンと cshogi の盤面を持つ (1 つのスレッドだけが使う)。"""

    def __init__(self, cfg: argparse.Namespace, wid: int, io_log: IO[str] | None) -> None:
        self.cfg = cfg
        self.wid = wid
        self.io_log = io_log
        self.engine: ysp.UsiEngine | None = None
        self.board = cshogi.Board()
        self.buf = np.empty(32, dtype=np.uint8)
        self.consecutive_errors = 0

    def start(self) -> ysp.UsiEngine:
        """エンジンを用意する (なければ起動して isready を済ませる)。"""
        if self.engine is None:
            cfg = self.cfg
            e = ysp.UsiEngine(cfg.engine, cfg.engine_cwd, list(cfg.engine_opts), f"w{self.wid}", self.io_log,
                              cfg.go_timeout, cfg.prefer_exact, cfg.priority_flags)
            try:
                e.new_game(isready_each_game=True)
            except ysp.EngineError:
                e.quit(force=True)
                raise
            self.engine = e
        return self.engine

    def drop(self) -> None:
        if self.engine is not None:
            self.engine.quit(force=True)
            self.engine = None

    def search(self, sfen: str) -> ysp.GoResult:
        """探索する。エンジンが落ちたら 1 回だけ起動し直してやり直す。"""
        for attempt in (0, 1):
            try:
                res = self.start().go(f"position sfen {sfen}", self.cfg.go_args)
                self.consecutive_errors = 0
                return res
            except ysp.EngineTimeout:
                self.drop()
                raise
            except ysp.EngineError as e:
                self.drop()
                self.consecutive_errors += 1
                if attempt or self.consecutive_errors >= self.cfg.max_consecutive_errors:
                    raise
                log.warning("[w%d] %s (起動し直してやり直します)", self.wid, e)
        raise AssertionError

    def fresh(self) -> None:
        """置換表と探索の履歴を消す (isready)。起動したばかりのエンジンは済んでいるので何もしない。"""
        if self.engine is not None:
            try:
                self.engine.new_game(isready_each_game=True)
            except ysp.EngineError as e:
                log.warning("[w%d] %s (起動し直します)", self.wid, e)
                self.drop()

    def run_chunk(self, recs: np.ndarray, stop: threading.Event) -> ChunkResult | None:
        cfg = self.cfg
        out = ChunkResult()
        if cfg.isready_each_chunk:
            self.fresh()
        parts: list[bytes] = []
        b = self.board

        def skip(reason: str) -> None:
            out.skips[reason] = out.skips.get(reason, 0) + 1

        for r in recs:
            if stop.is_set():
                return None  # 途中で止めたチャンクは書かない (再開したときにやり直す)
            sfen_bytes = r["sfen"].tobytes()
            self.buf[:] = np.frombuffer(sfen_bytes, dtype=np.uint8)
            try:
                b.set_psfen(self.buf)
            except (RuntimeError, ValueError):
                skip("bad_sfen")
                continue
            if b.is_game_over():
                skip("terminal")
                continue
            if cfg.skip_in_check and b.is_check():
                skip("in_check")
                continue
            ply = int(r["ply"])
            toks = b.sfen().split()
            toks[-1] = str(max(1, ply))  # PackedSfen は手数を持たないので PSV の gamePly を使う
            sfen = " ".join(toks)
            try:
                res = self.search(sfen)
            except ysp.EngineTimeout as e:
                log.warning("[w%d] %s", self.wid, e)
                skip("timeout")
                continue
            except ysp.EngineError as e:
                if self.consecutive_errors >= cfg.max_consecutive_errors:
                    raise
                log.warning("[w%d] %s (この局面は飛ばします)", self.wid, e)
                skip("error")
                continue
            if res.bestmove in ("resign", "win"):
                skip(res.bestmove)
                continue
            m = b.move_from_usi(res.bestmove)
            if not m or not b.is_legal(m):
                skip("illegal")
                continue
            if res.score is None:
                skip("no_score")
                continue
            raw = res.score.to_value(cfg.score_unit)
            value = ysp.score_value(res.score, cfg.score_unit, cfg.score_factor)  # --score-rescale で換算した値
            if res.score.kind == "mate":
                if cfg.skip_mate_scores:
                    skip("mate")
                    continue
                out.mates += 1
            else:
                if cfg.max_abs_score is not None and abs(value) > cfg.max_abs_score:
                    skip("max_abs")
                    continue
                out.pairs.append((int(r["score"]), raw))  # 静的評価との比較は換算前の値で
            result = 0
            if cfg.result_scale is not None:
                # 局面と --seed だけで決まる乱数 (--workers の数や再開によらず同じ勝敗になる)
                key = hashlib.blake2b(sfen_bytes + cfg.seed.to_bytes(8, "little", signed=True), digest_size=8)
                result = ysp.sample_result(value, cfg.result_scale, random.Random(int.from_bytes(key.digest())))
            m16 = cshogi.move16_to_psv(cshogi.move16(m))
            parts.append(ysp.PSV_STRUCT.pack(sfen_bytes, value, m16, min(ply, 0xFFFF), result, 0))
            out.written += 1
        out.data = b"".join(parts)
        return out


# ---------------------------------------------------------------------------
# 進み具合 (再開用)
# ---------------------------------------------------------------------------


def progress_path(output: Path) -> Path:
    return output.with_name(output.name + ".progress.json")


def save_progress(path: Path, state: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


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
        c["sx"] += x.sum(); c["sy"] += y.sum()
        c["sxx"] += (x * x).sum(); c["syy"] += (y * y).sum(); c["sxy"] += (x * y).sum()
        c["sad"] += np.abs(y - x).sum()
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
    eng = p.add_argument_group("エンジン")
    eng.add_argument("--engine", type=Path, help="やねうら王の実行ファイル")
    eng.add_argument("--engine-cwd", type=Path, default=None, help="エンジンの作業フォルダ (既定: 実行ファイルのフォルダ)")
    eng.add_argument("--option", action="append", default=[], metavar="NAME=VALUE",
                     help="USI オプション (何回でも)。例 --option EvalDir=eval --option USI_Hash=256")
    eng.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                     help="エンジンの数 (それぞれ Threads=1 で探索する)")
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
    eng.add_argument("--engine-log", type=Path, default=None, help="USI 通信ログ (デバッグ用)")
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
    o.add_argument("--score-rescale", type=ysp.parse_rescale, default=None, metavar="S:S2",
                   help="探索の評価値を、勝率の係数 S の尺度から S2 の尺度に換算して書き出す (評価値 × S2 / S。"
                        "詰みと優等局面 / 劣等局面の値はそのまま)。yo_selfplay_psv.py の --score-rescale と同じ値にする")
    o.add_argument("--result-scale", type=float, default=None, metavar="S",
                   help="game_result を、勝率 1 / (1 + exp(-評価値 / S)) で引いた勝ち (1) / 負け (-1) にする "
                        "(詰みは符号で決める)。S は学習の wrm_target_scaling (--score-rescale 後の単位)。"
                        "省略時は 0 (引き分け)")
    o.add_argument("--restart", "--force", dest="restart", action="store_true",
                   help="途中までの結果を捨てて最初からやり直す / 出力ファイルがすでにあれば上書きする")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    cfg = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if cfg.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    cfg.inputs = expand_inputs(cfg.inputs)
    inp = open_inputs(cfg.inputs)
    analyze(inp, cfg.check_sample, cfg.seed)
    if cfg.analyze_only:
        return 0

    # ---- 引数の確認 ----
    if cfg.output is None or cfg.engine is None:
        raise SystemExit("--output と --engine を指定してください (解析だけなら --analyze-only)")
    if cshogi is None:
        raise SystemExit("cshogi が見つかりません (局面の読み込みと指し手の変換に使います)")
    if cfg.nodes is None and cfg.depth is None and cfg.movetime is None:
        raise SystemExit("探索の量を --nodes / --depth / --movetime のどれかで指定してください")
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
    cfg.go_args = ysp.go_args(cfg.nodes, cfg.movetime, cfg.depth)
    cfg.score_factor = cfg.score_rescale[1] / cfg.score_rescale[0] if cfg.score_rescale else 1.0
    if cfg.result_scale is not None and not (cfg.result_scale > 0 and math.isfinite(cfg.result_scale)):
        raise SystemExit("--result-scale は正の値を指定してください")
    if cfg.result_scale is None:
        log.warning("--result-scale がないので、game_result はすべて 0 (引き分け) になります。学習で勝敗を混ぜるなら、"
                    "学習の wrm_target_scaling と同じ値を --result-scale に指定してください")
    # yo_selfplay_psv.py と同じ USI オプションの組み立て (MultiPV=1、定跡なし、など)。
    # Threads は 1。サンプリングの局面は手数が多いこともあるので、引き分けにする手数は既定で無制限 (0)。
    cfg.threads = 1
    cfg.max_moves = 0
    opts = ysp.engine_options(cfg)
    if not any(k == "USI_Hash" for k, _ in opts):
        opts.append(("USI_Hash", "64"))
    cfg.engine_opts = tuple(opts)
    cfg.priority_flags = ysp.set_priority(cfg.priority)

    # ---- 選別 ----
    sel, info = select(inp, cfg)
    names = {"after_dedup": "重複を除いて", "after_ply": "手数で絞って", "after_static": "静的評価で絞って",
             "after_rate": "--sample-rate で", "after_max": "--max-positions で"}
    print("選別: " + "  →  ".join([f"{inp.total:,}"] + [f"{names[k]} {v:,}" for k, v in info.items() if k in names]))
    if len(sel) == 0:
        raise SystemExit("探索する局面がありません")
    digest = selection_digest(sel)
    n_chunks = (len(sel) + CHUNK - 1) // CHUNK

    # ---- 再開 ----
    prog_path = progress_path(cfg.output)
    state = {
        "version": PROGRESS_VERSION,
        "inputs": inp.signature(),
        "selection": {"dedup": cfg.dedup, "min_ply": cfg.min_ply, "max_ply": cfg.max_ply,
                      "max_static": cfg.max_static, "sample_rate": cfg.sample_rate,
                      "max_positions": cfg.max_positions, "seed": cfg.seed},
        "n_selected": len(sel), "digest": digest, "chunk": CHUNK,
        "go": cfg.go_args, "engine": str(cfg.engine), "options": [list(x) for x in cfg.engine_opts],
        "isready_each_chunk": cfg.isready_each_chunk,
        "write": {"score_unit": cfg.score_unit, "skip_mate_scores": cfg.skip_mate_scores,
                  "max_abs_score": cfg.max_abs_score, "skip_in_check": cfg.skip_in_check,
                  "score_rescale": list(cfg.score_rescale) if cfg.score_rescale else None,
                  "result_scale": cfg.result_scale},
        "done_chunks": 0, "output_bytes": 0, "stats": new_stats(),
    }
    if cfg.restart and prog_path.exists():
        prog_path.unlink()
    if prog_path.exists():
        old = json.loads(prog_path.read_text(encoding="utf-8"))
        same = all(old.get(k) == state[k] for k in ("version", "inputs", "selection", "n_selected", "digest", "chunk"))
        if not same:
            raise SystemExit(f"{prog_path} は別の入力か選別の条件で作られたものです。"
                             "最初からやり直すなら --force を付けてください")
        for k in ("go", "engine", "options", "write", "isready_each_chunk"):
            if old.get(k) != state[k]:
                log.warning("前回と %s の設定が違います (前回: %s)。続きはこの設定で探索します", k, old.get(k))
        state["done_chunks"], state["output_bytes"], state["stats"] = old["done_chunks"], old["output_bytes"], old["stats"]
        if not cfg.output.exists() or cfg.output.stat().st_size < state["output_bytes"]:
            raise SystemExit(f"{cfg.output} が前回より短くなっています。最初からやり直すなら --force を付けてください")
        print(f"再開: {state['done_chunks'] * CHUNK:,} / {len(sel):,} 局面まで済み")
    elif cfg.output.exists() and cfg.output.stat().st_size and not cfg.restart:
        raise SystemExit(f"{cfg.output} がすでにあります。上書きするなら --force を付けてください")
    out_f = open(cfg.output, "r+b" if state["output_bytes"] else "wb")
    out_f.truncate(state["output_bytes"])
    out_f.seek(state["output_bytes"])
    save_progress(prog_path, state)

    # ---- 探索 ----
    io_log = open(cfg.engine_log, "w", encoding="utf-8") if cfg.engine_log else None
    stop = threading.Event()
    local = threading.local()
    workers: list[Worker] = []
    workers_lock = threading.Lock()

    def task(ci: int) -> ChunkResult | None:
        w = getattr(local, "w", None)
        if w is None:
            with workers_lock:
                w = Worker(cfg, len(workers), io_log)
                workers.append(w)
            local.w = w
        return w.run_chunk(inp.records(sel[ci * CHUNK:(ci + 1) * CHUNK]), stop)

    t0 = time.monotonic()
    start_chunk = state["done_chunks"]
    next_submit = start_chunk
    pending: dict[int, Future] = {}
    done: dict[int, ChunkResult] = {}
    last_report = last_save = t0
    interrupted = False
    error: BaseException | None = None
    pool = ThreadPoolExecutor(max_workers=cfg.workers, thread_name_prefix="rescore")
    print(f"探索: {len(sel) - start_chunk * CHUNK:,} 局面 / エンジン {cfg.workers} 個 / go {cfg.go_args}")
    try:
        while state["done_chunks"] < n_chunks:
            while not stop.is_set() and next_submit < n_chunks and len(pending) + len(done) < cfg.workers * 4:
                pending[next_submit] = pool.submit(task, next_submit)
                next_submit += 1
            if not pending:
                break
            finished, _ = wait(list(pending.values()), timeout=1.0, return_when=FIRST_COMPLETED)
            for ci in [ci for ci, f in pending.items() if f in finished]:
                res = pending.pop(ci).result()  # エンジンの異常終了が続いたときはここで例外になる
                if res is not None:
                    done[ci] = res
            # 順番どおりに書く (再開できるように、書いたチャンクの数とファイルの長さを記録する)
            while state["done_chunks"] in done:
                res = done.pop(state["done_chunks"])
                out_f.write(res.data)
                merge_stats(state["stats"], res)
                state["done_chunks"] += 1
            now = time.monotonic()
            if now - last_save >= 10 or state["done_chunks"] == n_chunks:
                out_f.flush()
                os.fsync(out_f.fileno())
                state["output_bytes"] = out_f.tell()
                save_progress(prog_path, state)
                last_save = now
            if now - last_report >= 60:
                last_report = now
                fin = min(state["done_chunks"] * CHUNK, len(sel))
                rate = (fin - start_chunk * CHUNK) / max(now - t0, 1e-9)
                eta = (len(sel) - fin) / rate if rate > 0 else float("inf")
                log.info("%s / %s 局面 (%.1f%%)  %.1f 局面/秒  残り %s  書き出し %s", f"{fin:,}", f"{len(sel):,}",
                         100 * fin / len(sel), rate, fmt_eta(eta), f"{state['stats']['written']:,}")
    except KeyboardInterrupt:
        interrupted = True
        print("\n中断します (探索中の局面が終わるのを待っています。もう一度 Ctrl+C で強制終了)")
        stop.set()
    except BaseException as e:  # エンジンの異常終了が続いたなど
        error = e
        stop.set()
    finally:
        stop.set()
        for f in pending.values():
            f.cancel()
        try:
            pool.shutdown(wait=True)
        except KeyboardInterrupt:
            pass
        for w in workers:
            if w.engine is not None:
                w.engine.quit()
        out_f.flush()
        os.fsync(out_f.fileno())
        state["output_bytes"] = out_f.tell()
        out_f.close()
        save_progress(prog_path, state)
        if io_log:
            io_log.close()

    searched = min(state["done_chunks"] * CHUNK, len(sel))
    print_stats(state["stats"], searched, cfg.score_unit)
    if error is not None:
        log.error("止めました: %s", error)
        print(f"続きから再開するには同じコマンドをもう一度実行してください ({searched:,} / {len(sel):,} 局面まで済み)")
        return 1
    if interrupted or state["done_chunks"] < n_chunks:
        print(f"続きから再開するには同じコマンドをもう一度実行してください ({searched:,} / {len(sel):,} 局面まで済み)")
        return 1
    prog_path.unlink()
    print(f"完了: {cfg.output} ({state['output_bytes'] // RECORD:,} 局面, {time.monotonic() - t0:.0f} 秒)")
    return 0


def fmt_eta(sec: float) -> str:
    if not math.isfinite(sec):
        return "?"
    h, rem = divmod(int(sec), 3600)
    return f"{h}時間{rem // 60:02d}分" if h else f"{rem // 60}分{rem % 60:02d}秒"


if __name__ == "__main__":
    sys.exit(main())
