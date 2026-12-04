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

S の探索は、同じ (評価値, 勝敗) の局面をまとめてから行う (結果は同じで、数十倍速い)。

必要なもの: Python 3.15 (3.10 以降なら動く), ``pip install numpy``
"""

from __future__ import annotations

import argparse
import glob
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


def load_sample(paths: list[Path], n: int, rng: np.random.Generator) -> np.ndarray:
    """全ファイルから一様に n 件 (以下) を抜き出す。"""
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
    idx = np.sort(rng.choice(total, size=take, replace=False))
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
    return np.concatenate(out)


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


def fit_scale(scores: np.ndarray, target: np.ndarray, lo: float = FIT_LO, hi: float = FIT_HI) -> float:
    """log(S) 上の黄金分割探索で交差エントロピー最小の S を求める。

    同じ (評価値, 目標勝率) の局面をまとめてから探索する (compress)。結果は全局面で計算したときと
    浮動小数の丸めの範囲で同じで、200 万局面で数十倍速い。
    """
    scores, target, w = compress(np.asarray(scores, dtype=np.float64), np.asarray(target, dtype=np.float64))
    a, b = np.log(lo), np.log(hi)
    g = (np.sqrt(5.0) - 1.0) / 2.0
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = cross_entropy(scores, target, np.exp(c), w), cross_entropy(scores, target, np.exp(d), w)
    for _ in range(80):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = cross_entropy(scores, target, np.exp(c), w)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = cross_entropy(scores, target, np.exp(d), w)
    return float(np.exp((a + b) / 2.0))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="PSV の評価値と勝敗から勝率の係数 S を推定する",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("inputs", type=Path, nargs="*",
                   help="PSV ファイル (シャッフル前でも後でもよい。複数可、*.psv のようなワイルドカードも可)")
    p.add_argument("--input-list", type=Path, action="append", metavar="TXT",
                   help="入力 PSV のパスを 1 行に 1 つ書いたテキストファイル (何個でも可、複数回指定可)。"
                        "相対パスはこのファイルのあるフォルダから見た位置。例: dir /b /s *.psv > list.txt")
    p.add_argument("--sample", type=int, default=2_000_000, help="推定に使う局面数の上限 (無作為抽出)")
    p.add_argument("--min-ply", type=int, default=1, help="gamePly がこれ未満の局面は使わない")
    p.add_argument("--max-abs", type=int, default=SCORE_LIMIT,
                   help=f"|score| がこれ以上の局面は使わない (既定 {SCORE_LIMIT} は、詰みスコアと、"
                        "生成スクリプトが確定しない詰みなどに書く上限値を除外する)")
    p.add_argument("--draws", choices=["skip", "half"], default="skip",
                   help="引き分けの扱い。skip=勝ち・負けの局面だけで推定 (BulletOu と同じ), "
                        "half=引き分けを勝率 0.5 として含める (以前の既定)。どちらを選んでも両方の値を表示する")
    p.add_argument("--skip-draws", action="store_true",
                   help="--draws skip と同じ (互換のため残している。今は既定)")
    p.add_argument("--seed", type=int, default=0, help="抽出の乱数 seed")
    args = p.parse_args(argv)
    if args.sample < 1000:
        raise SystemExit("--sample は 1000 以上を指定してください")
    if args.skip_draws:
        args.draws = "skip"

    rng = np.random.default_rng(args.seed)
    paths = collect_inputs(args.inputs, args.input_list, lambda m: print(f"注意: {m}", file=sys.stderr))
    arr = load_sample(paths, args.sample, rng)
    scores = np.ascontiguousarray(arr[:, 32:34]).view("<i2").ravel().astype(np.float64)
    ply = np.ascontiguousarray(arr[:, 36:38]).view("<u2").ravel()
    result = arr[:, 38].view(np.int8).astype(np.float64)

    n_mate = int(np.count_nonzero(np.abs(scores) >= VALUE_MATE_IN_MAX_PLY))
    n_limit = int(np.count_nonzero(np.abs(scores) == SCORE_LIMIT))
    n_big = int(np.count_nonzero(np.abs(scores) >= args.max_abs))
    keep = (np.abs(scores) < args.max_abs) & (ply >= args.min_ply)
    scores, result = scores[keep], result[keep]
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
    scores, target = scores[use], target[use]
    if s > FIT_HI * 0.99 or s < FIT_LO * 1.01:
        print(f"  注意: S が探索範囲 ({FIT_LO:g}〜{FIT_HI:g}) の端に張り付いています。評価値と勝敗の関係がほとんど"
              "見られないか、評価値の符号が手番側視点になっていない可能性があります。この S は使わないでください")
    for other in (round(s * 0.7), round(s * 1.4)):
        print(f"  参考: S = {other} のときの交差エントロピー {cross_entropy(scores, target, other):.5f}"
              f"  (推定値では {cross_entropy(scores, target, s):.5f})")

    # 評価値帯ごとの実際の勝率とモデルの勝率。引き分け率は引き分けを除く前の値
    all_scores = np.ascontiguousarray(arr[:, 32:34]).view("<i2").ravel().astype(np.float64)[keep]
    all_draw = (arr[:, 38].view(np.int8)[keep] == 0)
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
