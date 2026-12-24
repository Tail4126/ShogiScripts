#!/usr/bin/env python3
"""
LMR (深さを削る探索) の判断のログ (LMR_LOG ビルドのやねうら王が書く lmr_*.bin) を LightGBM で解析し、
「どの特徴量が、その手が良い手か (削ってはいけない手か) を言い当てるのに効いているか」と、
今の削減量の式 r とのずれを調べる。

ログの取り方:
  やねうら王を EXTRA_CPPFLAGS=-DLMR_LOG でビルドし、gen_logs.py で局面を探索させる。
    python gen_logs.py --engine lmr.exe --positions games.txt --go "depth 12" --log-dir lmr_logs ^
        --lmr-rate 0.02 --lmr-oracle 1 --option EvalDir=eval
  --lmr-oracle 1 にすると、記録する判断ごとに「削らずに探索したら fail high したか」も調べるので、
  削ったせいで良い手を見逃したかがわかる (既定の目的変数 oracle に必要)。
  2026-12-24 より前の追加パッチのエンジンで --lmr-oracle 1 で取ったログは、余分な記録が混ざっているので使わない
  (取り直すこと。--lmr-oracle 0 のログはそのまま使える)。

目的変数 (--target):
  oracle   削らずに (newDepth で) 探索したら fail high する手か (= 削らずに読むべき良い手か)。既定
  missed   削った (d < newDepth) 手のうち、削った探索では fail low だったのに、削らなければ fail high した手か
           (= 削ったせいで見逃した手。削減の失敗)
  reduced  削った探索が fail high したか (ORACLE なしのログでも使える。削る量そのものの影響を受ける)
  final    この手の最終的な値が alpha を超えたか

出力:
  1. 概要           記録の数、fail high の割合、削った量ごとの「良い手の割合」と「見逃し」の割合
  2. 予測の精度     今の式 (r だけ) と LightGBM (特徴量だけ / r + 特徴量) の AUC と logloss
                    (LightGBM が r よりずっと良ければ、今の式で拾えていない情報がある)
  3. 特徴の重要度   gain と SHAP (|寄与| の平均)。「r + 特徴量」のモデルで重要な特徴は、今の式に足りない情報
  4. 今の式との向きの比較   式の各項の「削る/削らない」の向きと、LightGBM で見た向きが合っているか
  5. 連続値の特徴の形       値の区間ごとの SHAP の平均 (非線形さ)
  6. 特徴のペア     木の中で親子として続けて使われた特徴の組 (組み合わせで効く特徴)
  学習用・検証用・テスト用は対局ごとに分ける (同じ対局の判断は似ているので、混ぜると良めに出る)。
  --out-dir を付けると、表を CSV、図を PNG (matplotlib があれば)、まとめを JSON で保存する。

同じフォルダに orderlib が必要。PsvTools の psvlib フォルダも使う (同じフォルダか、隣の PsvTools フォルダから探す)。
必要なもの: Python 3.15 (3.10 以降なら動く), numpy, scipy, lightgbm (pip install lightgbm。4.7 で動作確認)、
           matplotlib (図を描くときだけ)
"""

import argparse
import csv
import os
import sys
import time

from orderlib.logs import MIN_GAMES, check_output, few_games_note, file_games, find_logs, save_json
from orderlib.model import pad

import numpy as np

try:
    import lightgbm as lgb
except ImportError:
    sys.exit("error: lightgbm がありません。 pip install lightgbm でインストールしてください。")

MAGIC = 0x31524D4C  # "LMR1"
VERSION = 1

# lmr_log.h の Rec と同じ並び (little endian, 96 bytes)
REC = np.dtype([
    ("move", "<u4"), ("flags", "<u4"),
    ("depth", "<i2"), ("newDepth", "<i2"), ("extension", "<i2"), ("d", "<i2"),
    ("ply", "<i2"), ("rootDepth", "<i2"), ("moveCount", "<i2"),
    ("movedPt", "u1"), ("capturedPt", "u1"),
    ("rReduction", "<i4"), ("rStart", "<i4"), ("rFinal", "<i4"),
    ("statScore", "<i4"), ("mainHist", "<i4"), ("contHist0", "<i4"), ("contHist1", "<i4"), ("captHist", "<i4"),
    ("correction", "<i4"),
    ("eval", "<i2"), ("alpha", "<i2"), ("beta", "<i2"), ("childCutoff", "<i2"),
    ("valueReduced", "<i2"), ("valueResearch", "<i2"), ("valueOracle", "<i2"), ("valueFinal", "<i2"),
    ("researchDepth", "<i2"), ("result", "<u2"),
    ("nodesReduced", "<u4"), ("nodesOracle", "<u4"), ("nodeStart", "<u4"), ("oracleStart", "<u4"),
])
assert REC.itemsize == 96

# lmr_log.h の Flags と同じ順番
FLAG_NAMES = ["pv", "cut", "all", "ttpv", "improving", "ttmove", "is_ttmove", "ttcapture", "ttv_gt_alpha",
              "ttd_ge_d", "capture", "check", "seekmate", "excluded", "drop", "promote"]
R_REDUCED_FH, R_RESEARCHED, R_RESEARCH_FH, R_ORACLE, R_ORACLE_FH, R_FINAL_GT_A, R_STOPPED = (1 << i for i in range(7))

# PieceType (やねうら王): 1 歩 2 香 3 桂 4 銀 5 角 6 飛 7 金 8 王 9 と 10 成香 11 成桂 12 成銀 13 馬 14 龍
PT_NAMES = {0: "-", 1: "歩", 2: "香", 3: "桂", 4: "銀", 5: "角", 6: "飛", 7: "金", 8: "玉",
            9: "と", 10: "成香", 11: "成桂", 12: "成銀", 13: "馬", 14: "龍"}

# 今の式 (yaneuraou-search.cpp の Step 18) で、その特徴が「削る量 r を増やす (+) か減らす (-) か」。
# r を減らす = 良い手とみなす、なので「良い手の確率」への向きは逆になる。
FORMULA_DIRECTION = {
    "pv": ("-", "r -= 532 (PvNode) と、ttPv のとき +986"),
    "ttpv": ("-", "r += 958 (Step 14) のあと、r -= 3188 + ... (Step 18)。合わせて減らす向き"),
    "cut": ("+", "r += 4267 + 1031 * !ttMove"),
    "all": ("+", "r += r * 268 / (256 * depth + 286)"),
    "improving": ("-", "reduction() の表で、improving でないと大きい"),
    "ttmove": ("-", "cutNode で ttMove がないと +1031 (Step 19 は +1244)"),
    "is_ttmove": ("-", "r -= 1909 (子の cutoffCnt が少ないとき)"),
    "ttcapture": ("+", "r += 1057"),
    "ttv_gt_alpha": ("-", "ttPv のとき r -= 889"),
    "ttd_ge_d": ("-", "ttPv のとき r -= 834 + 933 * cutNode"),
    "childCutoff": ("+", "(ss+1)->cutoffCnt > 1 で r += 257 + 1061 * (> 2) + 1154 * allNode"),
    "statScore": ("-", "r -= statScore * 429 / 4096"),
    "moveCount": ("+", "reduction() の表で大きくなる (r -= moveCount * 70 で少し打ち消す)"),
    "depth": ("+", "reduction() の表で大きくなる"),
    "correction_abs": ("-", "r -= |correctionValue| / 25622"),
    "eval_minus_alpha": ("-", "quiet なら r += 3 * clamp(alpha - eval, -64, 96)"),
}


# ---------------------------------------------------------------------------
#  読み込み
# ---------------------------------------------------------------------------

def is_old_oracle(a):
    """2026-12-24 より前の追加パッチで、LMR_LOG_ORACLE=1 で取ったログか。
    (調べるためだけの探索の中の判断まで記録していた。nodeStart は、直したときに足した欄で、前の版では必ず 0)"""
    return bool(np.any(a["result"] & R_ORACLE)) and not np.any(a["nodeStart"])


def load(paths, use_old=False):
    """戻り値: レコード、レコードごとの対局の番号、使ったファイルの数"""
    arrs, used, broken, old = [], [], [], []
    for f in paths:
        raw = np.fromfile(f, dtype=np.uint8)
        if len(raw) < 16 + REC.itemsize:  # レコードがない
            continue
        h = raw[:16].view("<u4")
        if h[0] != MAGIC:
            broken.append(f)
            continue
        if h[1] != VERSION or h[2] != REC.itemsize:
            sys.exit(f"error: 形式の版が違います ({f}: version {h[1]}, size {h[2]})。analyze_lmr.py を新しくしてください")
        n = (len(raw) - 16) // REC.itemsize  # 強制終了で最後のレコードが欠けていたら捨てる
        a = raw[16:16 + n * REC.itemsize].view(REC)
        if is_old_oracle(a):
            old.append(f)
            if not use_old:
                continue
        arrs.append(a)
        used.append(f)
    if broken:
        print(f"warning: LMR のログではないファイル {len(broken)} 個を飛ばしました (例: {broken[0]})", file=sys.stderr)
    if old:
        print(f"warning: {len(old)} ファイルは、2026-12-24 より前の追加パッチのエンジンで --lmr-oracle 1 で取ったログです。"
              "調べるためだけの探索の中の判断が余分に混ざっています (--lmr-rate 0.02 で約 4%、0.1 で約 21%)。\n         "
              + ("--use-old-oracle が付いているので、そのまま使います" if use_old else
                 "使わずに飛ばします。新しい版のエンジンで取り直してください"), file=sys.stderr)
    if not arrs:
        sys.exit("error: 使えるレコードがありません")
    return np.concatenate(arrs), np.repeat(file_games(used), [len(a) for a in arrs]), len(used)


def split(game, test_frac, rng, n_files):
    """学習用・検証用 (early stopping)・テスト用に、対局ごとに分ける。戻り値はそれぞれのレコードの番号"""
    unit = game
    n_games = len(np.unique(game))
    if n_games < MIN_GAMES:
        print("\n  " + few_games_note(n_games, n_files))
        unit = np.arange(len(game)) // max(200, len(game) // 300)
    ids = rng.permutation(np.unique(unit))
    n_te = max(1, int(len(ids) * test_frac))
    n_va = max(1, (len(ids) - n_te) // 8)
    te, va = np.isin(unit, ids[:n_te]), np.isin(unit, ids[n_te:n_te + n_va])
    return np.flatnonzero(~te & ~va), np.flatnonzero(va), np.flatnonzero(te)


def flag(a, name):
    return ((a["flags"] >> FLAG_NAMES.index(name)) & 1).astype(np.float32)


def features(a):
    """LightGBM に渡す特徴量 (名前, 列, カテゴリか)"""
    cols = []

    def add(name, v, cat=False):
        cols.append((name, np.asarray(v, dtype=np.float32), cat))

    add("depth", a["depth"])
    add("newDepth", a["newDepth"])
    add("extension", a["extension"])
    add("ply", a["ply"])
    add("ply_ratio", a["ply"] / np.maximum(a["rootDepth"], 1))
    add("moveCount", a["moveCount"])
    for n in FLAG_NAMES:
        if n in ("seekmate",):  # ほとんど 0
            continue
        add(n, flag(a, n))
    add("movedPt", a["movedPt"], cat=True)
    add("capturedPt", a["capturedPt"], cat=True)
    add("statScore", a["statScore"])
    add("mainHist", a["mainHist"])
    add("contHist0", a["contHist0"])
    add("contHist1", a["contHist1"])
    add("captHist", a["captHist"])
    add("correction", a["correction"])
    add("correction_abs", np.abs(a["correction"].astype(np.int64)))
    add("eval_minus_alpha", np.clip(a["eval"].astype(np.int32) - a["alpha"], -3000, 3000))
    add("childCutoff", a["childCutoff"])
    return cols


def target(a, name):
    r = a["result"].astype(np.int64)
    if name == "oracle":
        return (r & R_ORACLE_FH) != 0
    if name == "missed":
        return ((r & R_ORACLE_FH) != 0) & ((r & R_REDUCED_FH) == 0)
    if name == "reduced":
        return (r & R_REDUCED_FH) != 0
    return (r & R_FINAL_GT_A) != 0


# ---------------------------------------------------------------------------
#  指標
# ---------------------------------------------------------------------------

def auc(y, s):
    """Mann-Whitney の U から AUC (同点は平均順位)"""
    y = np.asarray(y, dtype=bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    _, inv, cnt = np.unique(np.asarray(s, dtype=np.float64), return_inverse=True, return_counts=True)
    end = np.cumsum(cnt)              # 同じ値の最後の順位 (1 始まり)
    ranks = (end - (cnt - 1) / 2)[inv]  # 同じ値の平均の順位
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def logloss(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(np.where(y, np.log(p), np.log(1 - p))))


def fit_logistic_1d(x, y, iters=50):
    """p = sigmoid(a * x + b) を Newton 法で当てはめる (今の式 r だけの予測の基準)"""
    x = (x - x.mean()) / (x.std() + 1e-9)
    w = np.zeros(2)
    X = np.stack([x, np.ones_like(x)], 1)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w)))
        g = X.T @ (p - y)
        H = (X * (p * (1 - p))[:, None]).T @ X + 1e-6 * np.eye(2)
        w -= np.linalg.solve(H, g)
    return w


def predict_logistic_1d(w, x, ref):
    x = (x - ref.mean()) / (ref.std() + 1e-9)
    return 1 / (1 + np.exp(-(w[0] * x + w[1])))


# ---------------------------------------------------------------------------
#  LightGBM
# ---------------------------------------------------------------------------

def train(X_tr, y_tr, X_va, y_va, names, cats, args):
    params = dict(objective="binary", learning_rate=args.lr, num_leaves=args.leaves, min_data_in_leaf=args.min_leaf,
                  feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1,
                  num_threads=args.threads, seed=args.seed, deterministic=True)
    dtr = lgb.Dataset(X_tr, y_tr, feature_name=names, categorical_feature=cats, free_raw_data=False)
    dva = lgb.Dataset(X_va, y_va, reference=dtr, feature_name=names, categorical_feature=cats, free_raw_data=False)
    booster = lgb.train(params, dtr, num_boost_round=args.rounds, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(args.patience, verbose=False)])
    return booster


def pair_interactions(booster, names):
    """木の中で親子として続けて使われた特徴の組を、子の分割の gain で重み付けして数える"""
    pairs = {}

    def walk(node, parent):
        if "split_feature" not in node:
            return
        f = node["split_feature"]
        if parent is not None and parent != f:
            k = tuple(sorted((names[parent], names[f])))
            pairs[k] = pairs.get(k, 0.0) + node.get("split_gain", 0.0)
        walk(node["left_child"], f)
        walk(node["right_child"], f)

    for t in booster.dump_model()["tree_info"]:
        walk(t["tree_structure"], None)
    tot = sum(pairs.values()) or 1.0
    return sorted(((k, v / tot) for k, v in pairs.items()), key=lambda kv: -kv[1])


# ---------------------------------------------------------------------------
#  表示
# ---------------------------------------------------------------------------

def pct(x):
    return f"{100 * x:5.1f}%"


def summary(a):
    r = a["result"].astype(np.int64)
    red = a["newDepth"].astype(np.int32) - a["d"]
    has_oracle = (r & R_ORACLE) != 0
    print(f"  記録 {len(a):,} 判断 (削った探索の fail high {pct(np.mean((r & R_REDUCED_FH) != 0))}、"
          f"深さを戻した探索 {pct(np.mean((r & R_RESEARCHED) != 0))}、"
          f"削らない探索の結果がわかる記録 {pct(np.mean(has_oracle))})")
    if has_oracle.mean() > 0.5:
        nr = a["nodesReduced"].sum()
        no = a["nodesOracle"].sum()
        print(f"  ORACLE の探索のノード数は、記録した判断の削った探索のノード数の {no / max(nr, 1):.2f} 倍")
    rows = []
    print("\n  削った量 (newDepth - d) ごと   ※ 負は延長")
    print("    削った量      判断の数   削った探索で FH   削らなければ FH   見逃し (削ったら FL・削らなければ FH)")
    for k in range(int(red.min()), int(red.max()) + 1):
        m = red == k
        if m.sum() < 30:
            continue
        rfh = np.mean((r[m] & R_REDUCED_FH) != 0)
        ofh = np.mean((r[m] & R_ORACLE_FH) != 0) if has_oracle[m].mean() > 0.5 else float("nan")
        miss = np.mean(((r[m] & R_ORACLE_FH) != 0) & ((r[m] & R_REDUCED_FH) == 0)) if has_oracle[m].mean() > 0.5 else float("nan")
        rows.append(dict(reduction=k, n=int(m.sum()), reduced_fh=rfh, oracle_fh=ofh, missed=miss))
        print(f"    {k:6d}    {int(m.sum()):10,d}      {pct(rfh)}          {pct(ofh) if ofh == ofh else '    -'}          "
              f"{pct(miss) if miss == miss else '    -'}")
    return rows


def direction_table(shap, X, names):
    """二値の特徴: 1 のときと 0 のときの SHAP の平均の差 (logit)。連続値: 値と SHAP の相関の符号"""
    out = []
    print("\n  4. 今の式との向きの比較  (「良い手の確率」への向き。式の + は r を増やす = 良い手らしくないとみなす)")
    print("     特徴               式の向き   LightGBM の効き (logit)   一致   式の項")
    for name, (sign, desc) in FORMULA_DIRECTION.items():
        if name not in names:
            continue
        j = names.index(name)
        x = X[:, j]
        s = shap[:, j]
        if len(np.unique(x)) <= 2:
            on, off = x > 0.5, x <= 0.5
            if on.sum() < 30 or off.sum() < 30:
                continue
            eff = float(s[on].mean() - s[off].mean())
            how = f"1 のとき {eff:+.3f}"
        else:
            if np.std(x) == 0:
                continue
            c = np.corrcoef(x, s)[0, 1]
            lo, hi = np.percentile(x, [10, 90])
            eff = float(s[x >= hi].mean() - s[x <= lo].mean()) if hi > lo else 0.0
            how = f"上位10%-下位10% {eff:+.3f} (相関 {c:+.2f})"
        expect = -1 if sign == "+" else 1  # r を増やす特徴は、良い手の確率を下げるはず
        agree = "○" if np.sign(eff) == expect else ("△" if abs(eff) < 0.02 else "×")
        out.append(dict(feature=name, formula=sign, effect=eff, agree=agree, term=desc))
        print(f"     {name:18s}   r {sign}      {pad(how, 38)}  {agree}    {desc}")
    print("     (○: 向きが同じ、×: 逆、△: LightGBM ではほとんど効かない)")
    print("     ※ × は、式の間違いとは限らない。この表は「良い手かどうか」だけを見ていて、読む価値 (削って節約できるノード数や、")
    print("       間違えたときの損) は見ていない。たとえば cut ノードは、良い手の割合が高くても、今の式はわざと大きく削っている。")
    print("       式を変えるときは、必ず対局で強さを確かめること。")
    return out


def shape_table(shap, X, names, top, bins=8):
    print("\n  5. 連続値の特徴の形  (値の区間ごとの SHAP の平均。単調でなければ、今の式の 1 次の項では表せない)")
    out = {}
    for name in top:
        j = names.index(name)
        x = X[:, j]
        if len(np.unique(x)) <= 2:
            continue
        qs = np.unique(np.percentile(x, np.linspace(0, 100, bins + 1)))
        if len(qs) < 3:
            continue
        idx = np.clip(np.searchsorted(qs, x, side="right") - 1, 0, len(qs) - 2)
        cells = []
        for b in range(len(qs) - 1):
            m = idx == b
            if m.sum() == 0:
                continue
            cells.append((float(qs[b]), float(qs[b + 1]), float(shap[m, j].mean()), int(m.sum())))
        out[name] = cells
        print(f"     {name}:")
        print("       " + "  ".join(f"[{lo:.0f},{hi:.0f}) {m:+.3f}" for lo, hi, m, _ in cells))
    return out


def plots(out_dir, names, imp, shap, X, top):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib がないので図は描きません)")
        return
    order = np.argsort(imp)[::-1][:20]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh([names[i] for i in order][::-1], imp[order][::-1], color="#4C78A8")
    ax.set_xlabel("mean |SHAP| (logit)")
    ax.set_title("feature importance (SHAP)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "importance.png"), dpi=120)
    plt.close(fig)
    k = min(len(top), 6)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    rng = np.random.default_rng(0)
    for ax, name in zip(axes.flat, top[:k]):
        j = names.index(name)
        sel = rng.choice(len(X), size=min(len(X), 20000), replace=False)
        ax.scatter(X[sel, j], shap[sel, j], s=2, alpha=0.3, color="#4C78A8")
        ax.axhline(0, color="#888", lw=0.8)
        ax.set_title(name)
        ax.set_ylabel("SHAP (logit)")
    for ax in list(axes.flat)[k:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "dependence.png"), dpi=120)
    plt.close(fig)
    print(f"  図: {os.path.join(out_dir, 'importance.png')}, dependence.png")


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", help="ログファイル or ディレクトリ (lmr_*.bin)")
    ap.add_argument("--target", choices=["oracle", "missed", "reduced", "final"], default=None,
                    help="目的変数 (既定: ORACLE の記録があれば oracle、なければ reduced)")
    ap.add_argument("--min-depth", type=int, default=0, help="この depth 未満のノードの判断は使わない")
    ap.add_argument("--max-rows", type=float, default=3_000_000, help="使う判断の数の上限 (既定 300万)")
    ap.add_argument("--test-frac", type=float, default=0.2, help="テストに回す対局の割合")
    ap.add_argument("--rounds", type=int, default=2000, help="木の本数の上限 (early stopping あり)")
    ap.add_argument("--patience", type=int, default=100)
    ap.add_argument("--leaves", type=int, default=31)
    ap.add_argument("--min-leaf", type=int, default=200, help="葉の最小のデータ数")
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--threads", type=int, default=0, help="LightGBM のスレッド数 (0 なら自動)")
    ap.add_argument("--shap-rows", type=int, default=100_000, help="SHAP を計算する判断の数")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", help="表 (CSV)・図 (PNG)・まとめ (JSON) の保存先")
    ap.add_argument("--use-old-oracle", action="store_true",
                    help="2026-12-24 より前の追加パッチのエンジンで --lmr-oracle 1 で取ったログ (余分な記録が混ざっている) も使う")
    args = ap.parse_args()
    if not 0 < args.test_frac < 1:
        ap.error("--test-frac は 0 より大きく 1 より小さい値にしてください")
    if args.out_dir:  # 書けない場所なら、長い計算の前に止める
        try:
            os.makedirs(args.out_dir, exist_ok=True)
        except OSError as e:
            sys.exit(f"error: {args.out_dir} を作れません: {e.strerror}")
        check_output(os.path.join(args.out_dir, "result.json"))

    t0 = time.time()
    a, fid, n_files = load(find_logs(args.logs, "lmr"), args.use_old_oracle)
    r = a["result"].astype(np.int64)
    keep = (r & R_STOPPED) == 0
    keep &= a["depth"] >= args.min_depth
    a, fid = a[keep], fid[keep]
    if len(a) == 0:
        sys.exit("error: 条件に合う判断がありません")
    r = a["result"].astype(np.int64)
    has_oracle = float(np.mean((r & R_ORACLE) != 0))
    tname = args.target or ("oracle" if has_oracle > 0.9 else "reduced")
    if tname in ("oracle", "missed"):
        if has_oracle < 0.9:
            sys.exit("error: ORACLE の記録がありません。gen_logs.py --lmr-oracle 1 でログを取ってください")
        m = (r & R_ORACLE) != 0
        if tname == "missed":
            m &= (a["newDepth"].astype(np.int32) - a["d"]) > 0  # 実際に削った手だけ
        a, fid = a[m], fid[m]

    print(f"ログ: {n_files} files ({len(np.unique(fid))} 局), {len(a):,} 判断 (止められた探索を除く)  目的変数: {tname}")
    print("\n1. 概要")
    rows_summary = summary(a)

    rng = np.random.default_rng(args.seed)
    if len(a) > args.max_rows:
        sel = np.sort(rng.choice(len(a), size=int(args.max_rows), replace=False))
        a, fid = a[sel], fid[sel]
        print(f"\n  間引き: {len(sel):,} 判断を使います")

    y = target(a, tname).astype(np.float32)
    cols = features(a)
    names = [c[0] for c in cols]
    cats = [c[0] for c in cols if c[2]]
    X = np.stack([c[1] for c in cols], 1)
    rf = a["rFinal"].astype(np.float32)

    tr, va, te = split(fid, args.test_frac, rng, n_files)
    print(f"\n  学習 {len(tr):,} / 検証 {len(va):,} / テスト {len(te):,}   正例の割合 {pct(y.mean())}")
    if y[tr].sum() < 50 or y[te].sum() < 20 or y[va].sum() < 1:
        sys.exit("error: 正例が少なすぎます。ログを増やしてください")

    print("\n2. 予測の精度 (テストデータ)")
    w = fit_logistic_1d(rf[tr], y[tr])
    p_r = predict_logistic_1d(w, rf[te], rf[tr])
    res = {"r_only": dict(auc=auc(y[te], -rf[te]), logloss=logloss(y[te], p_r))}
    base = logloss(y[te], np.full(len(te), y[tr].mean()))

    bst = train(X[tr], y[tr], X[va], y[va], names, cats, args)
    p_f = bst.predict(X[te], num_iteration=bst.best_iteration)
    res["features"] = dict(auc=auc(y[te], p_f), logloss=logloss(y[te], p_f), trees=bst.best_iteration)

    names_r = ["rFinal"] + names
    Xr = np.concatenate([rf[:, None], X], 1)
    bst_r = train(Xr[tr], y[tr], Xr[va], y[va], names_r, cats, args)
    p_fr = bst_r.predict(Xr[te], num_iteration=bst_r.best_iteration)
    res["r_plus_features"] = dict(auc=auc(y[te], p_fr), logloss=logloss(y[te], p_fr), trees=bst_r.best_iteration)

    print(f"     定数 (正例の割合だけ)            logloss {base:.5f}")
    for k, lab in (("r_only", "今の式 r だけ (ロジスティック)"), ("features", "LightGBM 特徴量だけ"),
                   ("r_plus_features", "LightGBM r + 特徴量")):
        v = res[k]
        gain = (base - v["logloss"]) / base
        print(f"     {pad(lab, 32)} AUC {v['auc']:.4f}   logloss {v['logloss']:.5f} (定数より {pct(gain)} 良い)"
              + (f"  木 {v['trees']} 本" if "trees" in v else ""))
    print("     ※ AUC は、正例と負例をどれだけ順位で分けられるか (0.5 なら当て推量、1 なら完全)")
    print("\n     ノードの種類ごとの AUC (今の式 r は、種類によって正例の割合が違うのを考えに入れていないので、")
    print("     全体では低く出ることがある。種類の中でどれだけ分けられるかを見る)")
    ft = X[te]
    res["by_node_type"] = {}
    for nm in ("pv", "cut", "all"):
        m = ft[:, names.index(nm)] > 0.5
        if m.sum() < 100 or y[te][m].sum() < 10:
            continue
        a_r, a_f = auc(y[te][m], -rf[te][m]), auc(y[te][m], p_f[m])
        res["by_node_type"][nm] = dict(n=int(m.sum()), positive=float(y[te][m].mean()), auc_r=a_r, auc_features=a_f)
        print(f"       {nm:4s} {int(m.sum()):9,d} 判断  正例 {pct(y[te][m].mean())}   r だけ AUC {a_r:.4f}   "
              f"LightGBM AUC {a_f:.4f}")

    # SHAP
    ns = min(len(te), args.shap_rows)
    sel = np.sort(rng.choice(te, size=ns, replace=False))
    shap = bst.predict(X[sel], num_iteration=bst.best_iteration, pred_contrib=True)[:, :-1]
    imp_shap = np.abs(shap).mean(0)
    imp_gain = bst.feature_importance("gain")
    imp_gain = imp_gain / max(imp_gain.sum(), 1e-12)
    shap_r = bst_r.predict(Xr[sel], num_iteration=bst_r.best_iteration, pred_contrib=True)[:, :-1]
    imp_r = np.abs(shap_r).mean(0)

    print("\n3. 特徴の重要度")
    print("     特徴               SHAP (特徴量だけ)   gain     SHAP (r + 特徴量。r で説明できない分)")
    order = np.argsort(imp_shap)[::-1]
    imp_rows = []
    for j in order:
        jr = names_r.index(names[j])
        imp_rows.append(dict(feature=names[j], shap=float(imp_shap[j]), gain=float(imp_gain[j]),
                             shap_with_r=float(imp_r[jr])))
        if imp_shap[j] < 1e-4 and imp_r[jr] < 1e-4:
            continue
        print(f"     {names[j]:18s}   {imp_shap[j]:.4f}            {imp_gain[j]:6.1%}   {imp_r[jr]:.4f}")
    print(f"     {'rFinal':18s}   -                   -        {imp_r[0]:.4f}  (今の式の削減量)")

    dirs = direction_table(shap, X[sel], names)
    top = [names[j] for j in order[:10]]
    shapes = shape_table(shap, X[sel], names, top)

    print("\n6. 特徴のペア  (木の中で親子として続けて使われた組。gain の割合)")
    pairs = pair_interactions(bst, names)
    for (f1, f2), v in pairs[:12]:
        print(f"     {f1:16s} x {f2:16s} {pct(v)}")

    if args.out_dir:
        def write_csv(name, rows):
            if not rows:
                return
            with open(os.path.join(args.out_dir, name), "w", encoding="utf-8-sig", newline="") as fp:
                w = csv.DictWriter(fp, rows[0].keys())
                w.writeheader()
                w.writerows(rows)

        write_csv("summary_by_reduction.csv", rows_summary)
        write_csv("importance.csv", imp_rows)
        write_csv("direction.csv", dirs)
        save_json(os.path.join(args.out_dir, "result.json"),
                  dict(target=tname, n=int(len(a)), positive_rate=float(y.mean()), metrics=res,
                       importance=imp_rows, direction=dirs, shapes=shapes,
                       pairs=[dict(a=p[0][0], b=p[0][1], share=p[1]) for p in pairs[:30]]))
        bst.save_model(os.path.join(args.out_dir, "model.txt"), num_iteration=bst.best_iteration)
        plots(args.out_dir, names, imp_shap, shap, X[sel], top)
        print(f"\n保存: {args.out_dir} (summary_by_reduction.csv, importance.csv, direction.csv, result.json, model.txt)")
    print(f"\n時間 {time.time() - t0:.0f} 秒")


if __name__ == "__main__":
    main()
