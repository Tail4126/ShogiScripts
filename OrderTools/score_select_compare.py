#!/usr/bin/env python3
"""yo_selfplay_psv.py の棋譜 JSONL から、評価値の選び方 (--score-select) ごとの「勝敗の当てやすさ」を比べる。

棋譜 JSONL には局面ごとに、対局時の評価値と各解析の評価値がすべて残っているので、
生成し直さなくても play / 解析1 / 解析2 / maxabs / mean などを同じ局面で比べられる。

選び方ごとに、勝率の係数 S を推定し (psv_fit_scale.py と同じ、交差エントロピー最小)、
その S での交差エントロピーを出す。交差エントロピーが小さいほど、その評価値は勝敗をよく当てている
(= 教師として情報が多い) と言える。公平に比べるため、どの評価値にも詰みが出ていない局面だけを使う。
優等局面 / 劣等局面の値 (USI の cp ±35281 = 内部値 ±31753) も、勝率と結びつかず学習でも除外される
(BulletOu の score_drop_abs 31753、psv_fit_scale.py の --max-abs 31753) ので、詰みと同じく除く。

評価値は PSV と同じやねうら王内部の単位 (--score-unit internal) で扱うので、psv_fit_scale.py が出す S と同じ単位になる。

メモリは 1 局面あたり 4 バイト × (解析回数 + 1) ほど。全部を読むと遅い・大きいときは --max-games で先頭の局だけにできる。

使い方:
  score_select_compare.py games.jsonl
  score_select_compare.py games.jsonl --unit cp       (--score-unit cp で生成したとき)
  score_select_compare.py games.jsonl --max-games 100000

同じフォルダに orderlib が必要。PsvTools の psv_fit_scale.py と psvlib フォルダも使う
(同じフォルダか、隣の PsvTools フォルダから探す)。
必要なもの: Python 3.15 (3.10 以降なら動く), numpy
"""

from __future__ import annotations

import argparse
import json
import sys
from array import array
from pathlib import Path

import numpy as np

import orderlib  # noqa: F401  (PsvTools の部品を読み込めるようにする)
from psv_fit_scale import cross_entropy, golden_scale
from psvlib.usi_engine import Score, is_superior

CHUNK = 1 << 20  # 勝率平均などを計算するときに 1 回に扱う局面数


def parse_score(s: str | None, unit: str) -> int | None:
    """"cp 123" / "cp -5 lowerbound" を内部値に。詰み ("mate ...")・優等局面 / 劣等局面の値・欠けは None。"""
    if not s:
        return None
    tok = s.split()
    if len(tok) < 2 or tok[0] != "cp":
        return None
    sc = Score("cp", tok[1])
    return None if is_superior(sc) else sc.to_value(unit)


def start_of(position: str) -> tuple[int, int]:
    """'position startpos ...' / 'position sfen B T H N ...' から (開始局面の手番 0=先手 1=後手, 開始局面の手数)。"""
    tok = position.split()
    if len(tok) >= 2 and tok[1] == "sfen" and len(tok) >= 6:
        return (0 if tok[3] == "b" else 1), int(tok[5])
    return 0, 1


def load(paths: list[Path], unit: str, max_games: int = 0) -> tuple[np.ndarray, np.ndarray, dict]:
    """戻り値: 評価値の表 (局面数 x (1 + 解析回数) の int32, 手番側視点),
    手番側から見た勝敗 × 2 (int8 の 2 = 勝ち / 1 = 引き分け / 0 = 負け), 集計。"""
    vals = array("i")  # 局面ごとの評価値を行の順に並べたもの
    res = array("b")  # 手番側から見た勝敗 × 2 (2 = 勝ち, 1 = 引き分け, 0 = 負け)
    st = {"games": 0, "plies": 0, "mate_or_missing": 0, "bad_lines": 0, "no_result": 0}
    cache: dict[str, int | None] = {}  # 同じ表記 ("cp 123" など) は何度も出るので、変換結果を覚えておく
    ncol = None
    done = False
    for path in paths:
        if done:
            break
        with path.open("rb", buffering=1 << 20) as f:
            for line in f:
                if not line.endswith(b"\n"):
                    break  # 書きかけの最後の行
                if max_games and st["games"] >= max_games:
                    done = True
                    break
                try:
                    g = json.loads(line)
                    start_turn, start_ply = start_of(g["position"])
                    winner = {"black": 0, "white": 1, "draw": None}.get(g["winner"], -1)
                    plies = g["plies"]
                except (ValueError, KeyError, TypeError):
                    st["bad_lines"] += 1
                    continue
                if winner == -1:  # 勝敗の分からない対局 (引き分けとは違うので、使わない)
                    st["no_result"] += 1
                    continue
                st["games"] += 1
                for d in plies:
                    st["plies"] += 1
                    row = [d.get("play")] + list(d.get("analyses") or ())
                    for k, sc in enumerate(row):
                        v = cache.get(sc, False) if sc is not None else None
                        if v is False:
                            v = cache[sc] = parse_score(sc, unit)
                        row[k] = v
                    if ncol is None:
                        ncol = len(row)
                    if len(row) != ncol or None in row:
                        st["mate_or_missing"] += 1
                        continue
                    turn = start_turn if (d["ply"] - start_ply) % 2 == 0 else 1 - start_turn
                    vals.extend(row)
                    res.append(1 if winner is None else (2 if winner == turn else 0))
    if not res:
        raise SystemExit("比べられる局面がありません (解析なしで生成した棋譜では比べられません)")
    table = np.frombuffer(vals, dtype=np.int32).reshape(-1, ncol)
    return table, np.frombuffer(res, dtype=np.int8), st


def compress(scores: np.ndarray, t2: np.ndarray):
    """(評価値, 勝敗) の組ごとにまとめて (評価値, 目標勝率, 件数) にする (psv_fit_scale.py と同じ考え方)。

    評価値は整数、勝敗は 3 通りなので、局面が何億あっても組は高々十数万通りになり、S の探索が速い。
    """
    key = scores.astype(np.int64)
    key *= 4
    key += t2
    u, cnt = np.unique(key, return_counts=True)
    del key
    sc = np.floor_divide(u, 4)
    return sc.astype(np.float64), (u - sc * 4).astype(np.float64) / 2.0, cnt.astype(np.float64)


def fit_scale(scores: np.ndarray, t2: np.ndarray) -> tuple[float, float]:
    """交差エントロピー最小の S と、その S での交差エントロピー。同じ (評価値, 勝敗) の局面はまとめて計算する。"""
    scores, target, w = compress(scores, t2)
    s = golden_scale(scores, target, w)
    return s, cross_entropy(scores, target, s, w)


def winrate_mean(table: np.ndarray, scale: float) -> np.ndarray:
    """yo_selfplay_psv.py の mean と同じ: 勝率に直して平均し、評価値に戻す (少しずつ計算して int32 で返す)。"""
    out = np.empty(len(table), dtype=np.int32)
    for a in range(0, len(table), CHUNK):
        t = table[a:a + CHUNK].astype(np.float64)
        p = (1.0 / (1.0 + np.exp(-t / scale))).mean(axis=1)
        p = np.clip(p, 1e-12, 1.0 - 1e-12)
        out[a:a + CHUNK] = np.round(scale * np.log(p / (1.0 - p)))
    return out


def maxabs(table: np.ndarray) -> np.ndarray:
    """絶対値が最大のもの。同じ絶対値なら後ろ (後の解析) を採用する。"""
    idx = table.shape[1] - 1 - np.argmax(np.abs(table[:, ::-1]), axis=1)
    return table[np.arange(len(table)), idx]


def ljust_w(text: str, width: int) -> str:
    """全角文字を幅 2 として左寄せする (表の列をそろえるため)。"""
    w = sum(2 if ord(ch) > 0x2E7F else 1 for ch in text)
    return text + " " * max(0, width - w)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="評価値の選び方ごとに、勝敗の当てやすさ (交差エントロピー) と S を比べる")
    p.add_argument("kifu", type=Path, nargs="+", help="yo_selfplay_psv.py の --kifu-out の JSONL (複数可)")
    p.add_argument("--unit", choices=["internal", "cp"], default="internal",
                   help="生成時の --score-unit (既定 internal。PSV と psv_fit_scale.py の S と同じ単位)")
    p.add_argument("--max-games", type=int, default=0, metavar="N",
                   help="先頭から N 局だけ使う (0 で全部)。数十 GB の棋譜で、試しに比べたいとき用")
    args = p.parse_args(argv)

    table, t2, st = load(args.kifu, args.unit, args.max_games)
    n_pass = table.shape[1] - 1
    print(f"{st['games']:,} 局 / 局面 {st['plies']:,} のうち、詰み・優等/劣等局面や欠けのない {len(table):,} 局面で比べます"
          f" (解析 {n_pass} 回)")
    if st["bad_lines"]:
        print(f"注意: 読めない行 {st['bad_lines']} 行を飛ばしました")
    if st["no_result"]:
        print(f"注意: 勝敗の分からない対局 {st['no_result']} 局を飛ばしました")

    cands: list[tuple[str, np.ndarray]] = [("play (対局時のみ)", table[:, 0])]
    cands += [(f"解析{i}" + (" (= last)" if i == n_pass else ""), table[:, i]) for i in range(1, n_pass + 1)]
    cands.append(("maxabs (全部の絶対値最大)", maxabs(table)))
    for label, sub in (("mean (全部の勝率平均)", table), ("mean (解析だけの勝率平均)", table[:, 1:])):
        if sub.shape[1] < 2:
            continue
        # mean の勝率換算の係数は S そのもの。S は mean の結果で変わるので、2 回推定し直して合わせる
        s = fit_scale(table[:, -1], t2)[0]
        for _ in range(2):
            s = fit_scale(winrate_mean(sub, s), t2)[0]
        cands.append((label + f" [係数 {s:.0f}]", winrate_mean(sub, s)))

    decided = t2 != 1
    print("\n" + ljust_w("選び方", 38) + f"{'S':>7}  {'交差エントロピー':<16}{'符号一致':<10}|score| 中央値")
    best = None
    out = []
    for label, sc in cands:
        s, ce = fit_scale(sc, t2)
        nz = decided & (sc != 0)
        acc = float(np.mean((sc[nz] > 0) == (t2[nz] == 2))) if nz.any() else float("nan")
        out.append((label, s, ce, acc, float(np.median(np.abs(sc)))))
        if best is None or ce < best[1]:
            best = (label, ce)
    for label, s, ce, acc, med in out:
        mark = "  ← 最良" if best and label == best[0] else ""
        print(ljust_w(label, 38) + f"{s:>7.0f}  {ce:<16.5f}{acc:<10.1%}{med:>8.0f}{mark}")
    print("\n交差エントロピーは小さいほど良い (勝敗をよく当てる)。S は選び方ごとに違うので、"
          "本番で使う選び方で測った S を --score-rescale に使う")
    return 0


if __name__ == "__main__":
    sys.exit(main())
