#!/usr/bin/env python3
"""PSV の評価値と勝敗から、勝率の係数 S (勝率 = 1 / (1 + exp(-score / S))) を推定する。

--wrm-*-offset 0 の設定では、学習の目標勝率が sigmoid(score / S) になる。
求めた S は次の値に揃える:
  BulletOu   wrm_target_scaling (教師側)。予測側の wrm_in_scaling は、エンジンの評価値をどの尺度に
             したいかで決める (教師と同じ尺度なら同じ値)。
             wrm_nnue2score には S を使わない。BulletOu では 8128 / FV_SCALE (FV_SCALE=24 なら 338.6667)
             というエンジン側の倍率なので、S を入れるとエンジン上の評価値の大きさがずれる
  tatara     --scale / --wrm-in-scaling / --wrm-target-scaling / --wrm-nnue2score
  yo_selfplay_psv.py の --score-mean-scale、psv_shuffle.py の --dedup-scale

推定方法: 手番側から見た勝敗を目標にした交差エントロピーを最小にする S を 1 次元探索で求める
(Texel tuning の K 推定と同じ考え方)。詰みスコアは勝率に情報がないので除外する。
引き分けの扱い (--draws):
  skip  勝ち・負けの局面だけで推定する (既定。BulletOu の --analyze-score-winrate と同じ)
  half  引き分けを勝率 0.5 として含める (以前の既定)
引き分けが評価値によらずほぼ一定の割合で起きる (最大手数・千日手で終わる) データでは、half にすると
大差の局面の「0.5」が混ざってカーブが平らになり、S が 1 割ほど大きく出る。両方の値を表示するので、
評価値帯ごとの引き分け率の列を見て選ぶ。
生成中のファイルにも使える (末尾の書きかけのレコードは無視する)。

FV_SCALE の推定 (--current-fv-scale F --target-scale C):
  FV_SCALE が分からない (合っていない) 評価関数で自己対局した PSV から、評価値の尺度を C にするための FV_SCALE を
  F_new = F × S / C で求める。やねうら王の評価値は FV_SCALE に反比例するので、FV_SCALE を F → F_new にすると
  評価値が F / F_new 倍になり、S も同じ倍率で変わる (探索の結果も変わるので比例は近似。F_new で生成し直して
  S を測り、C に近いか確かめる)。例: FV_SCALE=16 で生成して S = 450 なら、C = 600 にするには 16 × 450 / 600 = 12。
  C はそろえたい尺度 (BulletOu の wrm_in_scaling に入れる値や、手持ちのほかの評価関数の S など)。

そのほかの出力:
  - offset も一緒に当てはめた S と offset (sigmoid((score - offset) / S))。offset は先手・後手の有利不利などの片寄り。
    BulletOu の wrm_*_offset を 0 で使うなら、上の S (offset なし) を使う。
  - --bootstrap N: S の信頼区間 (既定 200 回)。PSV の連続した --block-size 局面をひとまとまりとして選び直すので、
    対局の順に並んだ (シャッフル前の) PSV では同じ対局の局面のつながりも考えに入る。シャッフル後の PSV では
    区間が狭く出すぎる (そのときは注意を表示する)。
  - 手数の帯ごとの S (--phase-cuts。既定 40,100 で 序盤・中盤・終盤)。
  - --report-dir DIR: 評価値の区間ごとの表 (calibration.csv)、手数の帯ごとの表 (phase.csv)、まとめ (summary.json)、
    グラフ (calibration.png、matplotlib があるとき) を書き出す。
  (FV_SCALE の推定・信頼区間・帯ごとの表・グラフは、yaneuraou_psv_scale.py の機能をこちらにまとめたもの。
  あちらとの違い: 引き分けは既定で除く (0.5 として含めた値も表示する)、対局ごとに重みをそろえる処理はしない
  (BulletOu の学習と同じく局面ごとに数える)、scipy は使わない)

S の探索は、同じ (評価値, 勝敗) の局面をまとめてから行う (結果は同じで、数十倍速い)。
抜き出した局面は 1 つ 150 バイトほどメモリを使うので、--sample が --memory-mib (既定 4096、約 2,800 万局面) に
収まらないときは、収まる数を一様に抜き出す (数十億局面に --sample 1000000000000 を付けても落ちない)。

必要なもの: Python 3.15 (3.10 以降なら動く), ``pip install numpy``
           (グラフを書くときだけ ``pip install matplotlib``)

例:
  python psv_fit_scale.py teacher.psv --sample 10000000
  python psv_fit_scale.py unknown_fv.psv --sample 1000000000000 --current-fv-scale 16 --target-scale 600 --report-dir report
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path
from typing import Callable

import numpy as np

RECORD = 40
VALUE_MATE_IN_MAX_PLY = 32000 - 246
# yo_selfplay_psv.py / psv_shuffle.py が「確定しない詰み」などを詰みの範囲に入れないために書く上限値。
# 勝敗と結びつかない値なので、0.3% 混ざるだけで S の推定が大きくずれる
SCORE_LIMIT = VALUE_MATE_IN_MAX_PLY - 1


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


def load_sample(paths: list[Path], n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """全ファイルから一様に n 件 (以下) を抜き出す。抜き出したレコードと、全ファイルを通した番号 (昇順) を返す。"""
    sizes = []
    for p in paths:
        size = p.stat().st_size
        if size % RECORD:  # 生成中のファイルは末尾のレコードが書きかけのことがある
            print(f"注意: {p} の末尾 {size % RECORD} バイトは書きかけのレコードなので無視します "
                  "(生成中のファイルなら正常です)", file=sys.stderr)
        sizes.append(size // RECORD)
    total = sum(sizes)
    if total == 0:
        raise SystemExit("局面が 1 つもありません")
    take = min(n, total)
    if total <= (1 << 26) or take <= total // 50:
        idx = np.sort(rng.choice(total, size=take, replace=False))  # 以前の版と同じ選び方
    elif take >= total:
        idx = np.arange(total, dtype=np.int64)
    else:
        # numpy の choice は、この場合 total 個の配列を作る (80 億局面なら 64 GB) ので、take 個分のメモリで選ぶ
        got = np.empty(0, dtype=np.int64)
        while len(got) < take:
            got = np.union1d(got, rng.integers(0, total, size=int((take - len(got)) * 1.1) + 16))
        idx = np.sort(rng.choice(got, size=take, replace=False))
    out = []
    offset = 0
    for p, size in zip(paths, sizes):
        # idx は昇順なので、このファイルの範囲は二分探索で切り出せる (ファイルが多くても速い)
        a, b = np.searchsorted(idx, [offset, offset + size])
        sel = idx[a:b] - offset
        if len(sel):
            # 形は数えたレコード数で決める (生成中でファイルが伸びていても、書きかけの末尾を読まない)
            mm = np.memmap(p, dtype=np.uint8, mode="r", shape=(size, RECORD))
            out.append(np.asarray(mm[sel]))
        offset += size
    return np.concatenate(out), idx


def looks_shuffled(paths: list[Path], n: int = 200_000) -> bool | None:
    """先頭のファイルの先頭 n 局面で、gamePly が前の局面より小さくなる割合を見る。

    対局の順に並んだ PSV では対局の切れ目だけ (1 局 100 局面なら 1%)、シャッフル後は約半分になる。
    """
    size = paths[0].stat().st_size // RECORD
    n = min(n, size)
    if n < 1000:
        return None
    mm = np.memmap(paths[0], dtype=np.uint8, mode="r", shape=(n, RECORD))
    ply = np.ascontiguousarray(mm[:, 36:38]).view("<u2").ravel().astype(np.int64)
    return float(np.mean(np.diff(ply) < 0)) > 0.10


def cross_entropy(scores: np.ndarray, target: np.ndarray, s: float, weight: np.ndarray | None = None) -> float:
    """交差エントロピー (weight があれば重み付き平均)。"""
    x = scores / s
    log_p = -np.logaddexp(0.0, -x)  # log sigmoid(x)
    log_q = -np.logaddexp(0.0, x)  # log (1 - sigmoid(x))
    v = target * log_p + (1.0 - target) * log_q
    if weight is None:
        return float(-np.mean(v))
    return float(-(v @ weight) / weight.sum())


FIT_LO, FIT_HI = 10.0, 20000.0  # S を探す範囲
BYTES_PER_SAMPLE = 160  # 抜き出した局面 1 つあたりのメモリ (実測で約 150 バイト)


def compress(scores: np.ndarray, target: np.ndarray):
    """(評価値, 目標勝率) の組ごとにまとめて、(評価値, 目標勝率, 件数) にする。

    評価値は整数 (±31753 未満)、目標勝率は 0 / 0.5 / 1 なので、200 万局面でも組は高々十数万通りになる。
    交差エントロピーは組ごとの値 × 件数の和と同じなので、S の探索 (80 回の評価) を組の数だけの計算で行える。
    整数でない評価値が混ざっていたら (この使い方では起きない) まとめずに返す。
    """
    si = np.rint(scores)
    t2 = np.rint(target * 2.0)
    if not (np.array_equal(si, scores) and np.array_equal(t2, target * 2.0)
            and np.abs(si).max(initial=0) < 2 ** 40):
        return scores, target, None
    key = si.astype(np.int64) * 4 + t2.astype(np.int64)  # 目標勝率 × 2 は 0 / 1 / 2
    u, cnt = np.unique(key, return_counts=True)
    sc = np.floor_divide(u, 4)
    return sc.astype(np.float64), (u - sc * 4).astype(np.float64) / 2.0, cnt.astype(np.float64)


def compress_inverse(scores: np.ndarray, target: np.ndarray):
    """compress と同じまとめ方で、各局面がどの組になったか (inverse) も返す (信頼区間の計算用)。"""
    si = np.rint(scores).astype(np.int64)
    t2 = np.rint(target * 2.0).astype(np.int64)
    u, inv, cnt = np.unique(si * 4 + t2, return_inverse=True, return_counts=True)
    sc = np.floor_divide(u, 4)
    return sc.astype(np.float64), (u - sc * 4).astype(np.float64) / 2.0, cnt.astype(np.float64), inv.ravel()


def golden_scale(scores: np.ndarray, target: np.ndarray, w: np.ndarray | None,
                 lo: float = FIT_LO, hi: float = FIT_HI, iters: int = 80) -> float:
    """log(S) 上の黄金分割探索で、(重み付きの) 交差エントロピー最小の S を求める。"""
    a, b = np.log(lo), np.log(hi)
    g = (np.sqrt(5.0) - 1.0) / 2.0
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = cross_entropy(scores, target, np.exp(c), w), cross_entropy(scores, target, np.exp(d), w)
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = cross_entropy(scores, target, np.exp(c), w)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = cross_entropy(scores, target, np.exp(d), w)
    return float(np.exp((a + b) / 2.0))


def fit_scale_offset(scores: np.ndarray, target: np.ndarray, w: np.ndarray | None, s0: float) -> tuple[float, float]:
    """勝率 = sigmoid((score - offset) / S) の S と offset を Newton 法で求める (s0 は offset なしの S)。"""
    w = np.ones_like(scores) if w is None else w
    x = scores / s0
    theta = np.array([0.0, 1.0])  # z = theta[0] + theta[1] * x

    def loss(t: np.ndarray) -> float:
        z = t[0] + t[1] * x
        return float(w @ (np.logaddexp(0.0, z) - target * z) / w.sum())

    cur = loss(theta)
    for _ in range(100):
        z = theta[0] + theta[1] * x
        p = np.exp(-np.logaddexp(0.0, -z))
        r, h = p - target, p * (1.0 - p)
        grad = np.array([w @ r, w @ (r * x)])
        hess = np.array([[w @ h, w @ (h * x)], [w @ (h * x), w @ (h * x * x)]])
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
        k = 1.0
        while k > 1e-6:
            nxt = theta - k * step
            v = loss(nxt)
            if v <= cur:
                break
            k /= 2.0
        if k <= 1e-6:
            break
        done = abs(cur - v) < 1e-13
        theta, cur = nxt, v
        if done:
            break
    if theta[1] <= 0:
        return float("nan"), float("nan")
    s = s0 / theta[1]
    return float(s), float(-theta[0] * s)


def bootstrap_scale(sc: np.ndarray, tg: np.ndarray, inv: np.ndarray, blocks: np.ndarray, reps: int,
                    rng: np.random.Generator) -> np.ndarray:
    """連続した局面のまとまり (blocks) を単位に選び直して S を求め直す (block bootstrap)。"""
    _, binv = np.unique(blocks, return_inverse=True)
    binv = binv.ravel()
    nb = int(binv.max()) + 1
    out = []
    for _ in range(reps):
        mult = np.bincount(rng.integers(0, nb, nb), minlength=nb).astype(np.float64)
        w = np.bincount(inv, weights=mult[binv], minlength=len(sc))
        keep = w > 0
        out.append(golden_scale(sc[keep], tg[keep], w[keep], iters=40))
    return np.array(out)


def fit_scale(scores: np.ndarray, target: np.ndarray, lo: float = FIT_LO, hi: float = FIT_HI) -> float:
    """log(S) 上の黄金分割探索で交差エントロピー最小の S を求める。

    同じ (評価値, 目標勝率) の局面をまとめてから探索する (compress)。結果は全局面で計算したときと
    浮動小数の丸めの範囲で同じで、200 万局面で数十倍速い。
    """
    scores, target, w = compress(np.asarray(scores, dtype=np.float64), np.asarray(target, dtype=np.float64))
    return golden_scale(scores, target, w, lo, hi)


def parse_cuts(text: str) -> list[int]:
    try:
        cuts = [int(v) for v in text.split(",") if v.strip()]
    except ValueError:
        raise SystemExit(f"--phase-cuts は 40,100 のように手数をカンマで区切って書いてください: {text}") from None
    if any(c < 1 for c in cuts) or cuts != sorted(set(cuts)):
        raise SystemExit(f"--phase-cuts は 1 以上の手数を小さい順に書いてください: {text}")
    return cuts


def calibration_rows(scores: np.ndarray, target: np.ndarray, s: float, width: int) -> list[dict]:
    """評価値を width ごとに区切った、実際の勝率とモデルの勝率 (--report-dir の calibration.csv とグラフ用)。"""
    start = np.floor_divide(scores, width) * width
    rows = []
    for lo in np.unique(start):
        m = start == lo
        rows.append({"score_from": int(lo), "score_to": int(lo + width), "positions": int(m.sum()),
                     "mean_score": float(scores[m].mean()), "actual_winrate": float(target[m].mean()),
                     "model_winrate": float(np.mean(1.0 / (1.0 + np.exp(-scores[m] / s))))})
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:  # Excel で開けるように BOM 付き
        wr = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        wr.writeheader()
        wr.writerows(rows)


def plot_calibration(path: Path, rows: list[dict], s: float, title_extra: str) -> bool:
    """実際の勝率 (区間ごと) とモデルの曲線のグラフ。matplotlib がなければ何もしない。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
    except Exception:
        return False
    names = {f.name for f in font_manager.fontManager.ttflist}
    jp = next((n for pref in ("Yu Gothic", "Meiryo", "MS Gothic", "Hiragino Sans", "Noto Sans CJK JP",
                              "Noto Sans JP", "IPAexGothic", "IPAGothic")
               for n in names if pref.lower() in n.lower()), None)
    if jp:  # 日本語のフォントがなければ、文字化けしないように英語で書く
        plt.rcParams["font.family"] = jp
    lab = (("評価値の区間ごとの実際の勝率", f"モデル sigmoid(score / {s:.0f})", "評価値 (手番側から見た値)", "勝率", "PSV の評価値と勝率")
           if jp else ("actual win rate per score bin", f"model sigmoid(score / {s:.0f})", "score (side to move)", "win rate", "PSV score vs win rate"))
    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    xs = np.array([r["mean_score"] for r in rows])
    ys = np.array([r["actual_winrate"] for r in rows])
    ns = np.array([r["positions"] for r in rows], dtype=float)
    ax.scatter(xs, ys, s=18 + 70 * np.sqrt(ns / max(ns.max(), 1.0)), alpha=0.75, label=lab[0])
    grid = np.linspace(xs.min(), xs.max(), 500)
    ax.plot(grid, 1.0 / (1.0 + np.exp(-grid / s)), linewidth=2.0, label=lab[1])
    ax.axhline(0.5, linewidth=0.8, alpha=0.5)
    ax.axvline(0.0, linewidth=0.8, alpha=0.5)
    ax.set_xlabel(lab[2])
    ax.set_ylabel(lab[3])
    ax.set_ylim(-0.03, 1.03)
    ax.set_title(lab[4] + (f"\n{title_extra}" if title_extra else ""))
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="PSV の評価値と勝敗から勝率の係数 S を推定する (FV_SCALE の推定もできる)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("inputs", type=Path, nargs="*",
                   help="PSV ファイル (シャッフル前でも後でもよい。複数可、*.psv のようなワイルドカードも可)")
    p.add_argument("--input-list", type=Path, action="append", metavar="TXT",
                   help="入力 PSV のパスを 1 行に 1 つ書いたテキストファイル (何個でも可、複数回指定可)。"
                        "相対パスはこのファイルのあるフォルダから見た位置。例: dir /b /s *.psv > list.txt")
    p.add_argument("--sample", type=int, default=2_000_000, help="推定に使う局面数の上限 (無作為抽出)")
    p.add_argument("--memory-mib", type=int, default=4096,
                   help=f"使ってよいメモリの目安 (MiB)。抜き出す局面は 1 つ {BYTES_PER_SAMPLE} バイトほど使うので、"
                        "--sample がこれに収まらなければ収まる数に減らす (既定で約 2,800 万局面)")
    p.add_argument("--min-ply", type=int, default=1, help="gamePly がこれ未満の局面は使わない")
    p.add_argument("--max-ply", type=int, default=None, help="gamePly がこれより大きい局面は使わない (省略時は制限なし)")
    p.add_argument("--max-abs", type=int, default=SCORE_LIMIT,
                   help=f"|score| がこれ以上の局面は使わない (既定 {SCORE_LIMIT} は、詰みスコアと、"
                        "生成スクリプトが確定しない詰みなどに書く上限値を除外する)")
    p.add_argument("--draws", choices=["skip", "half"], default="skip",
                   help="引き分けの扱い。skip=勝ち・負けの局面だけで推定 (BulletOu と同じ), "
                        "half=引き分けを勝率 0.5 として含める (以前の既定)。どちらを選んでも両方の値を表示する")
    p.add_argument("--skip-draws", action="store_true",
                   help="--draws skip と同じ (互換のため残している。今は既定)")
    p.add_argument("--current-fv-scale", type=float, default=None, metavar="F",
                   help="PSV を作ったときのやねうら王の FV_SCALE。--target-scale と一緒に指定すると、FV_SCALE の推定値を出す")
    p.add_argument("--target-scale", type=float, default=None, metavar="C",
                   help="そろえたい評価値の尺度 (勝率 = sigmoid(score / C) の C)。FV_SCALE の推定値 = F × S / C")
    p.add_argument("--bootstrap", type=int, default=200, help="S の信頼区間を求める選び直しの回数 (0 で求めない)")
    p.add_argument("--block-size", type=int, default=1024,
                   help="信頼区間で、ひとまとまりとして選び直す連続した局面の数 (1 局より大きめにする)")
    p.add_argument("--ci", type=float, default=0.95, help="信頼区間の信頼水準")
    p.add_argument("--phase-cuts", default="40,100", help="手数の帯ごとの S を出すときの区切り (gamePly)。空にすると出さない")
    p.add_argument("--report-dir", type=Path, default=None,
                   help="表 (calibration.csv・phase.csv)・まとめ (summary.json)・グラフ (calibration.png) の出力先")
    p.add_argument("--bin-width", type=int, default=100, help="--report-dir の calibration.csv とグラフの評価値の区間の幅")
    p.add_argument("--seed", type=int, default=0, help="抽出と信頼区間の乱数 seed")
    args = p.parse_args(argv)
    if args.sample < 1000:
        raise SystemExit("--sample は 1000 以上を指定してください")
    if args.memory_mib < 64:
        raise SystemExit("--memory-mib は 64 以上を指定してください")
    if args.skip_draws:
        args.draws = "skip"
    if (args.current_fv_scale is None) != (args.target_scale is None):
        raise SystemExit("FV_SCALE を推定するときは、--current-fv-scale と --target-scale の両方を指定してください")
    for name in ("current_fv_scale", "target_scale"):
        v = getattr(args, name)
        if v is not None and not (np.isfinite(v) and v > 0):
            raise SystemExit(f"--{name.replace('_', '-')} は正の値を指定してください")
    if args.bootstrap < 0 or args.block_size < 1 or not 0 < args.ci < 1 or args.bin_width < 1:
        raise SystemExit("--bootstrap は 0 以上、--block-size と --bin-width は 1 以上、--ci は 0 と 1 の間を指定してください")
    if args.max_ply is not None and args.max_ply < args.min_ply:
        raise SystemExit("--max-ply は --min-ply 以上にしてください")
    cuts = parse_cuts(args.phase_cuts)

    rng = np.random.default_rng(args.seed)
    paths = collect_inputs(args.inputs, args.input_list, lambda m: print(f"注意: {m}", file=sys.stderr))
    cap = max(1000, args.memory_mib * 2**20 // BYTES_PER_SAMPLE)
    n_sample = args.sample
    if n_sample > cap:
        n_total = sum(p.stat().st_size // RECORD for p in paths)
        if n_total > cap:
            print(f"注意: --sample {n_sample:,} はメモリ (--memory-mib {args.memory_mib}) に収まらないので、"
                  f"{cap:,} 局面を一様に抜き出して推定します (S の推定にはこれで十分です。"
                  f"1 局面あたり {BYTES_PER_SAMPLE} バイトほど使います)", file=sys.stderr)
        n_sample = cap
    arr, rec_idx = load_sample(paths, n_sample, rng)
    scores = np.ascontiguousarray(arr[:, 32:34]).view("<i2").ravel().astype(np.float64)
    ply = np.ascontiguousarray(arr[:, 36:38]).view("<u2").ravel()
    raw_result = arr[:, 38].view(np.int8)
    result = raw_result.astype(np.float64)

    n_bad = int(np.count_nonzero(~np.isin(raw_result, (-1, 0, 1))))
    if n_bad:
        print(f"注意: 勝敗が -1 / 0 / 1 以外の局面が {n_bad:,} あったので除きました (PSV でないか壊れている可能性があります)",
              file=sys.stderr)
    n_mate = int(np.count_nonzero(np.abs(scores) >= VALUE_MATE_IN_MAX_PLY))
    n_limit = int(np.count_nonzero(np.abs(scores) == SCORE_LIMIT))
    n_big = int(np.count_nonzero(np.abs(scores) >= args.max_abs))
    keep = (np.abs(scores) < args.max_abs) & (ply >= args.min_ply) & np.isin(raw_result, (-1, 0, 1))
    if args.max_ply is not None:
        keep &= ply <= args.max_ply
    scores, result, ply, rec_idx = scores[keep], result[keep], ply[keep], rec_idx[keep]
    decisive = result != 0
    if int(np.count_nonzero(decisive)) < 1000:
        raise SystemExit(f"使える局面が少なすぎます (勝ち・負けの局面 {int(np.count_nonzero(decisive))})")
    target = (result + 1.0) / 2.0  # 負け 0 / 引き分け 0.5 / 勝ち 1

    s_skip = fit_scale(scores[decisive], target[decisive])
    s_half = fit_scale(scores, target)
    s = s_skip if args.draws == "skip" else s_half
    use = decisive if args.draws == "skip" else np.ones(len(scores), dtype=bool)
    print(f"使用局面 {int(use.sum()):,} (抽出 {len(arr):,})  勝ち {np.mean(result > 0):.1%}  "
          f"引き分け {np.mean(result == 0):.1%}  負け {np.mean(result < 0):.1%}")
    absq = np.percentile(np.abs(scores), [50, 90, 99])
    print(f"|score| の分布: 中央値 {absq[0]:.0f}  90% {absq[1]:.0f}  99% {absq[2]:.0f}")
    print(f"|score| >= {args.max_abs} で除外: {n_big:,} 局面 (うち詰みスコア {n_mate:,}, 上限値 ±{SCORE_LIMIT} {n_limit:,})")
    report_constant_scores(scores, result)
    print(f"\n推定した S = {s:.0f}   (引き分けの扱い: {args.draws}。score = S で勝率 73%、2S で 88%)")
    other_name, other_s = ("half (引き分けを 0.5 として含める)", s_half) if args.draws == "skip" \
        else ("skip (勝ち・負けだけ。BulletOu と同じ)", s_skip)
    print(f"  もう一方の扱い {other_name} では S = {other_s:.0f}  (差 {100 * (s_half / s_skip - 1):+.1f}%)")
    all_scores, all_draw = scores, result == 0
    scores, target, ply_u, idx_u = scores[use], target[use], ply[use], rec_idx[use]
    at_edge = s > FIT_HI * 0.99 or s < FIT_LO * 1.01
    if at_edge:
        print(f"  注意: S が探索範囲 ({FIT_LO:g}〜{FIT_HI:g}) の端に張り付いています。評価値と勝敗の関係がほとんど"
              "見られないか、評価値の符号が手番側視点になっていない可能性があります。この S は使わないでください")
    for other in (round(s * 0.7), round(s * 1.4)):
        print(f"  参考: S = {other} のときの交差エントロピー {cross_entropy(scores, target, other):.5f}"
              f"  (推定値では {cross_entropy(scores, target, s):.5f})")

    sc_u, tg_u, cnt_u, inv = compress_inverse(scores, target)
    s_off, offset = fit_scale_offset(sc_u, tg_u, cnt_u, s)
    if np.isfinite(s_off):
        print(f"  参考: offset も当てはめると S = {s_off:.0f}、offset = {offset:+.1f} "
              "(勝率 = sigmoid((score - offset) / S)。offset が 0 に近ければ片寄りはない)")

    ci_lo = ci_hi = None
    shuffled = looks_shuffled(paths)
    if args.bootstrap and not at_edge:
        boots = bootstrap_scale(sc_u, tg_u, inv, idx_u // args.block_size, args.bootstrap, rng)
        tail = (1.0 - args.ci) * 50.0
        ci_lo, ci_hi = (float(v) for v in np.percentile(boots, [tail, 100.0 - tail]))
        print(f"  S の {args.ci:.0%} 信頼区間: {ci_lo:.0f} 〜 {ci_hi:.0f}  "
              f"(連続した {args.block_size} 局面ずつ {args.bootstrap} 回選び直し)")
        if shuffled:
            print("  注意: PSV がシャッフル後のようです。同じ対局の局面のつながりを考えに入れられないので、"
                  "信頼区間は狭く出すぎます。シャッフル前の PSV で測ると正確です")

    fv_new = None
    if args.current_fv_scale is not None and not at_edge:
        f, c = args.current_fv_scale, args.target_scale
        fv_new = f * s / c
        print(f"\nFV_SCALE の推定: 今の FV_SCALE {f:g} で S = {s:.0f}。S を {c:g} にするには "
              f"FV_SCALE = {f:g} × {s:.0f} / {c:g} = {fv_new:.2f}")
        if ci_lo is not None:
            print(f"  {args.ci:.0%} 信頼区間: {f * ci_lo / c:.2f} 〜 {f * ci_hi / c:.2f}")
        print("  評価値が FV_SCALE に反比例するとみなした近似です (探索の結果も変わるため)。"
              "この FV_SCALE で生成し直して S を測り、目標に近いか確かめてください")
        print("  やねうら王の FV_SCALE は整数なので、近い整数を試します")

    # 評価値帯ごとの実際の勝率とモデルの勝率。引き分け率は引き分けを除く前の値
    edges = np.array([-np.inf, -3000, -2000, -1500, -1000, -700, -500, -300, -150, -50,
                      50, 150, 300, 500, 700, 1000, 1500, 2000, 3000, np.inf])
    print(f"\n{'score 帯':>16} {'局面数':>10} {'実際の勝率':>10} {'モデル':>8} {'引き分け率':>10}")
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (scores >= lo) & (scores < hi)
        if m.sum() < 30:
            continue
        actual = target[m].mean()
        model = np.mean(1.0 / (1.0 + np.exp(-scores[m] / s)))
        ma = (all_scores >= lo) & (all_scores < hi)
        draw_rate = all_draw[ma].mean() if ma.any() else float("nan")
        label = f"[{lo:.0f}, {hi:.0f})".replace("inf", "∞")
        print(f"{label:>16} {int(m.sum()):>10,} {actual:>10.1%} {model:>8.1%} {draw_rate:>10.1%}")
    print("\n引き分け率が評価値によらずほぼ一定なら、引き分けは形勢と関係なく (最大手数・千日手で) 起きている。"
          "その場合は --draws skip の S を使う")

    phases = []
    if cuts:
        bounds = [args.min_ply] + [c + 1 for c in cuts] + [None]
        print(f"\n{'手数':>14} {'局面数':>10} {'S':>7}" + (f" {'FV_SCALE':>9}" if fv_new is not None else ""))
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            m = (ply_u >= lo) if hi is None else (ply_u >= lo) & (ply_u < hi)
            label = f"{lo}〜" if hi is None else f"{lo}〜{hi - 1}"
            n = int(m.sum())
            row = {"ply_from": lo, "ply_to": None if hi is None else hi - 1, "positions": n}
            if n >= 1000 and 0 < target[m].mean() < 1:
                sp = fit_scale(scores[m], target[m])
                row["scale"] = sp
                extra = ""
                if fv_new is not None:
                    row["fv_scale"] = args.current_fv_scale * sp / args.target_scale
                    extra = f" {row['fv_scale']:>9.2f}"
                print(f"{label:>14} {n:>10,} {sp:>7.0f}{extra}")
            else:
                print(f"{label:>14} {n:>10,} {'(少ない)':>7}")
            phases.append(row)
        print("帯によって S が大きく違うときは、評価値の尺度が局面の進み具合で変わっている")

    if args.report_dir is not None:
        out = args.report_dir
        out.mkdir(parents=True, exist_ok=True)
        rows = calibration_rows(scores, target, s, args.bin_width)
        write_csv(out / "calibration.csv", rows)
        write_csv(out / "phase.csv", phases)
        title = f"S = {s:.0f}" + (f", FV_SCALE {args.current_fv_scale:g} → {fv_new:.2f} (C = {args.target_scale:g})"
                                  if fv_new is not None else "")
        plotted = plot_calibration(out / "calibration.png", rows, s, title)
        summary = {
            "inputs": [str(x) for x in paths], "sampled": int(len(arr)), "used": int(len(scores)),
            "draws": args.draws, "scale": s, "scale_skip": s_skip, "scale_half": s_half,
            "scale_with_offset": s_off if np.isfinite(s_off) else None,
            "offset": offset if np.isfinite(offset) else None,
            "scale_ci": None if ci_lo is None else [ci_lo, ci_hi], "ci": args.ci,
            "bootstrap": args.bootstrap, "block_size": args.block_size, "looks_shuffled": shuffled,
            "current_fv_scale": args.current_fv_scale, "target_scale": args.target_scale,
            "estimated_fv_scale": fv_new,
            "estimated_fv_scale_ci": None if fv_new is None or ci_lo is None else
            [args.current_fv_scale * ci_lo / args.target_scale, args.current_fv_scale * ci_hi / args.target_scale],
            "phases": phases,
            "filters": {"min_ply": args.min_ply, "max_ply": args.max_ply, "max_abs": args.max_abs},
        }
        with (out / "summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"\n表とまとめを {out} に書きました" + ("" if plotted else " (matplotlib がないのでグラフは書いていません)"))
    return 0


def report_constant_scores(scores: np.ndarray, result: np.ndarray, min_abs: int = 2000,
                           min_share: float = 2e-4, top: int = 5) -> None:
    """|score| が min_abs 以上の範囲で、特定の 1 つの値に局面が集中していないかを調べる。

    生成スクリプトが一定値を書いている (例: 勝率平均の上限 ±10282) と、その値の局面が多数あり、
    勝敗と矛盾するものが混ざって S の推定を引っ張る。見つかったら --max-abs でその値より下を使う。
    """
    a = np.abs(scores).astype(np.int64)
    m = a >= min_abs
    if not m.any():
        return
    vals, cnt = np.unique(a[m], return_counts=True)
    n = len(scores)
    order = np.argsort(-cnt)[:top]
    found = [(int(vals[i]), int(cnt[i])) for i in order if cnt[i] >= max(20, min_share * n)]
    # 周りの値と比べて飛び抜けて多いものだけを残す
    sus = []
    for v, c in found:
        near = (np.abs(vals - v) <= 50) & (vals != v)
        typical = float(np.median(cnt[near])) if near.any() else 0.0
        if c > 10 * max(typical, 1.0):
            sus.append((v, c))
    if not sus:
        return
    print("\n注意: 次の評価値に局面が集中しています (生成スクリプトが書いた一定値の可能性):")
    for v, c in sus:
        sel = a == v
        pos = sel & (scores > 0)
        neg = sel & (scores < 0)
        opp = int(np.count_nonzero(pos & (result < 0))) + int(np.count_nonzero(neg & (result > 0)))
        dec = int(np.count_nonzero(sel & (result != 0)))
        print(f"  |score| = {v}: {c:,} 局面 ({c / n:.3%})  評価値と勝敗が逆 {opp:,}/{dec:,}"
              f" ({opp / max(dec, 1):.1%})")
    print(f"  これらを除いて推定するなら --max-abs {min(v for v, _ in sus)} を付ける")


if __name__ == "__main__":
    sys.exit(main())
