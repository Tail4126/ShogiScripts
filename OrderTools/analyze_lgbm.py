#!/usr/bin/env python3
"""
指し手オーダリングのログを LightGBM (lambdarank) で解析し、
「線形の式(fit_move_order.py)に何を足せば良くなりそうか」を調べる。

出力:
  1. 伸びしろ        元の式 / 線形の学習 / LightGBM を同じ指標で比較
                     (LightGBM が線形より大きく良ければ、非線形・組み合わせに改善の余地がある)
  2. 特徴の重要度    gain ベース
  3. 特徴のペア      木の中で親子として続けて使われた特徴の組 (gain で重み付け)
  4. SHAP による形   値の大きさに対する効き方 (非線形性) / depth による効き方の変化
  5. 線形式への追加候補  1 つずつ足して学習し、検証データで選んで組み合わせ、選ぶのに使っていないテストデータで
                     本当に良くなるかを確かめる。確かめられたときだけ fit_move_order.py のオプションを示す

ログは対局 (ファイル) ごとに学習用 70%・検証用 15%・テスト用 15% に分け、誤差も対局ごとに出す。
同じ対局のノードはよく似ているので、対局が少ないと誤差が大きくなる (100 局以上を勧める)。

ログがすべて形式 v3 (本家 10.00beta 79fe676 以降に合わせたパッチ) なら、価値の低い敵駒の利き
(threat_from / threat_to) も LightGBM の特徴と線形の基準の式に入れる。

同じフォルダに orderlib が必要。PsvTools の psvlib フォルダも使う (同じフォルダか、隣の PsvTools フォルダから探す)。
必要なもの: Python 3.15 (3.10 以降なら動く), numpy, scipy, lightgbm   (pip install lightgbm。4.7 で動作確認)
"""

import argparse
import sys
import time
from types import SimpleNamespace

from orderlib import model as om  # numpy より先に読み込む (BLAS のスレッド数を設定するため)
from orderlib.logs import (C_DEPTH, C_FLAGS, C_N, C_VER, FL_CUTOFF, FL_EXPLORE, HIST_NAMES as HIST,
                           LOW_PLY_HISTORY_SIZE, THREAT_NAMES, THREAT_VER, check_output, current_score, deep_extra,
                           find_logs, load_nodes, require_nodes, save_json, scan_headers, split_by_game, thin_nodes)

import numpy as np
from scipy.optimize import minimize

try:
    import lightgbm as lgb
except ImportError:
    sys.exit("error: lightgbm がありません。 pip install lightgbm でインストールしてください。")

NODE_FEATS = ["depth", "ply", "nmoves"]  # ノード単位で一定の特徴 (他の特徴との組み合わせでだけ効く)


# ---------------------------------------------------------------------------
#  データの準備
# ---------------------------------------------------------------------------

def load_data(args):
    paths = find_logs(args.logs)
    rows = scan_headers(paths, not args.no_cache)
    flags = rows[:, C_FLAGS]
    print(f"ログ全体: {len(paths)} files, {len(rows)} nodes, {int(rows[:, C_N].sum())} moves")

    mask = (flags & FL_CUTOFF) != 0
    if np.any((flags & FL_EXPLORE) != 0):
        mask &= (flags & FL_EXPLORE) != 0
    else:
        print("warning: ランダム順探索のノードがないので、正解手が現行の並び順に偏っています", file=sys.stderr)
    mask &= rows[:, C_DEPTH] >= args.min_depth
    mask &= rows[:, C_N] >= 2
    mask &= ~deep_extra(rows, args.min_depth)
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        sys.exit("error: 条件に合うノードがありません")

    idx = thin_nodes(rows, idx, args.max_moves, args.seed)
    require_nodes(len(idx))
    rows = rows[idx]
    has_kdist = bool(np.all(rows[:, C_VER] >= 2))
    has_threat = bool(np.all(rows[:, C_VER] >= THREAT_VER))

    # train / valid (LightGBM の early stopping と追加候補の選択用) / test (全モデルの比較用) に、対局ごとに分ける
    # 読み込む前に分けて別々に読み込む (全体のコピーを持たないため)
    masks, unit, is_game = split_by_game(rows, (0.15, 0.15), args.seed)
    tr, va, te = (load_nodes(paths, rows[m]) for m in masks)
    u_va, u_te = (om.Units(unit[m], is_game) for m in masks[1:])
    print(f"学習対象: {len(rows)} nodes (平均 {rows[:, C_N].mean():.1f} 手/ノード)  "
          f"train {len(tr)} / valid {len(va)} / test {len(te)}  ({om.N_THREADS} スレッド)")
    if not has_kdist:
        print("注意: 玉との距離(ログ形式 v2)がないログが含まれるので、kdist_them / kdist_us は使いません")
    if not has_threat:
        print(f"注意: 価値の低い敵駒の利き(ログ形式 v{THREAT_VER})がないログが含まれるので、"
              "threat_from / threat_to は使いません")
    return tr, va, te, u_va, u_te, has_kdist, has_threat


def feature_names(has_kdist, has_threat=False):
    names = HIST + ["lowply", "check", "drop", "promote", "pt", "torank"]
    if has_kdist:
        names += ["kdist_them", "kdist_us"]
    if has_threat:
        names += THREAT_NAMES
    return names + ["depth", "ply", "nmoves"]


def _node_cols(d):
    """各手のノードの depth と手の数 (int16。feature_rows で使う)"""
    nc = getattr(d, "_nodecols", None)
    if nc is None:
        nc = d._nodecols = (np.repeat(d.depth.astype(np.int16), d.n), np.repeat(d.n.astype(np.int16), d.n))
    return nc


def feature_rows(d, names, a, b):
    """a..b の手の、LightGBM 用の特徴行列 (float32)"""
    depth_m, n_m = _node_cols(d)
    X = np.empty((b - a, len(names)), dtype=np.float32)
    for j, c in enumerate(names):
        if c == "lowply":
            ply = d.ply_m[a:b]
            X[:, j] = np.where(ply < LOW_PLY_HISTORY_SIZE, d.F[a:b, d.fi["lowply"]] / (1.0 + ply), 0.0)
        elif c == "depth":
            X[:, j] = depth_m[a:b]
        elif c == "ply":
            X[:, j] = d.ply_m[a:b]
        elif c == "nmoves":
            X[:, j] = n_m[a:b]
        else:
            X[:, j] = d.F[a:b, d.fi[c]]
    return X


def feature_matrix(d, has_kdist, has_threat=False):
    """LightGBM 用の特徴行列 (全手)"""
    names = feature_names(has_kdist, has_threat)
    X = np.empty((d.num_moves, len(names)), dtype=np.float32)
    step = 1 << 20
    for a in range(0, d.num_moves, step):
        b = min(a + step, d.num_moves)
        X[a:b] = feature_rows(d, names, a, b)
    return X, labels(d), names


def labels(d):
    y = np.zeros(d.num_moves, dtype=np.int32)
    y[d.lab_idx] = 1
    return y


# ---------------------------------------------------------------------------
#  LightGBM
# ---------------------------------------------------------------------------

def train_lgbm(tr, va, has_kdist, has_threat, args):
    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "eval_at": [10, 1, 3],
        "lambdarank_truncation_level": 20,
        "learning_rate": args.lr,
        "num_leaves": args.leaves,
        "min_data_in_leaf": 200,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "verbosity": -1,
        "seed": args.seed,
    }
    if args.threads:
        params["num_threads"] = args.threads
    t0 = time.time()
    # LightGBM は特徴量をビン (1 バイト) にして持つので、ビン化したら float32 の元の行列は要らない。
    # ビン化 (Dataset の構築) は min_data_in_leaf や seed も使うので、学習と同じ params を渡す。
    names = feature_names(has_kdist, has_threat)
    cat = [names.index("pt")]

    def dataset(d, ref=None):
        data = feature_matrix(d, has_kdist, has_threat)[0]
        ds = lgb.Dataset(data, labels(d), group=d.n, reference=ref, feature_name=names,
                         categorical_feature=cat, params=params, free_raw_data=True).construct()
        del data  # ビン化したら元の行列は要らない
        return ds

    dtr = dataset(tr)
    dva = dataset(va, dtr)
    booster = lgb.train(params, dtr, num_boost_round=args.rounds, valid_sets=[dva], valid_names=["valid"],
                        callbacks=[lgb.early_stopping(args.patience, first_metric_only=True, verbose=False),
                                   lgb.log_evaluation(100)])
    print(f"LightGBM: {booster.best_iteration} 本の木, {time.time() - t0:.0f}s")
    return booster, names


def pair_interactions(booster, names):
    """木の中で「親の分岐 → 子の分岐」と続けて使われた特徴の組を、子の分岐の gain で集計する"""
    acc = {}

    def walk(node, parent_feat):
        if "split_feature" not in node:
            return
        f = names[node["split_feature"]]
        if parent_feat is not None and parent_feat != f:
            key = tuple(sorted((parent_feat, f)))
            acc[key] = acc.get(key, 0.0) + float(node.get("split_gain", 0.0))
        walk(node["left_child"], f)
        walk(node["right_child"], f)

    # early stopping で採用した本数までの木だけを見る (それ以降の木は予測に使われない)
    for t in booster.dump_model(num_iteration=booster.best_iteration)["tree_info"]:
        walk(t["tree_structure"], None)
    total = sum(acc.values()) or 1.0
    return sorted(((k, v / total) for k, v in acc.items()), key=lambda kv: -kv[1])


# ---------------------------------------------------------------------------
#  線形モデル (fit_move_order.py と同じもの) と追加候補
# ---------------------------------------------------------------------------

BASE_COLS = ["main", "pawn", "ch0", "ch1", "ch2", "ch3", "ch4", "ch5", "lowply", "check"]
DEPTH_CAP = 20.0


def base_cols(has_threat):
    """線形の基準の式の列 (fit_move_order.py の既定の --features と同じ。threat はログ形式 v3 のときだけ)"""
    return BASE_COLS + (THREAT_NAMES if has_threat else [])


def node_feat(d, name):
    if name == "depth":
        return np.repeat(d.depth, d.n).astype(np.float64)
    if name == "ply":
        return d.ply_m.astype(np.float64)
    return np.repeat(d.n, d.n).astype(np.float64)


def candidate_column(d, cand):
    """候補の特徴を (正規化した) 1列として計算する"""
    kind, a, b = cand["kind"], cand.get("a"), cand.get("b")
    S = om.HIST_SCALE
    if kind == "neg":       # 負の側だけ別の傾き  : min(x, 0)
        return np.minimum(d.col(a), 0) / S
    if kind == "xdepth":    # depth で傾きが変わる : x * min(depth, 20) / 20
        x = d.col(a) / (S if a in HIST else 1.0)
        return x * np.minimum(np.repeat(d.depth, d.n), DEPTH_CAP) / DEPTH_CAP
    if kind == "prod":      # 2つの history の積
        return (d.col(a) / S) * (d.col(b) / S)
    if kind == "xnode":     # history × ノード単位の値 (ply, 手の数)
        v = node_feat(d, b)
        cap = {"ply": 40.0, "nmoves": 200.0, "depth": DEPTH_CAP}[b]
        return (d.col(a) / (S if a in HIST else 1.0)) * np.minimum(v, cap) / cap
    if kind == "checkx":    # 王手の手だけ history の傾きを変える : check * x
        return d.col("check") * (d.col(a) / S)
    if kind == "flag":
        return d.col(a).astype(np.float64)
    if kind == "near":      # 玉の近く : kdist <= 2
        return (d.col(a) <= 2).astype(np.float64)
    raise ValueError(kind)


CPP_HINT = {
    "neg": "std::min(x, 0) の項を足す (正負で傾きを変える)",
    "xdepth": "x * std::min(depth, 20) の項を足す (depth で傾きを変える)",
    "prod": "x_a * x_b の項を足す (int64 か、片方を >> 8 などしてから掛ける)",
    "xnode": "x * min(ply か 手の数, 上限) の項を足す",
    "flag": "m.is_drop() / m.is_promote() の項を足す",
    "checkx": "王手のときだけ c * x を足す (王手ボーナスを history で増減)",
    "near": "dist(to, 玉) <= 2 の項を足す",
}


def make_candidates(pairs, has_kdist, n_pairs):
    cands = []
    for h in ["main", "pawn", "ch0", "ch1", "ch2"]:
        cands.append({"name": f"{h}_neg", "kind": "neg", "a": h})
    for h in ["main", "pawn", "ch0", "ch1", "check"]:
        cands.append({"name": f"{h}_x_depth", "kind": "xdepth", "a": h})
    cands.append({"name": "drop", "kind": "flag", "a": "drop"})
    cands.append({"name": "promote", "kind": "flag", "a": "promote"})
    if has_kdist:
        cands.append({"name": "near_king_them", "kind": "near", "a": "kdist_them"})
        cands.append({"name": "near_king_us", "kind": "near", "a": "kdist_us"})
    # LightGBM が見つけた組み合わせの上位から
    seen = {c["name"] for c in cands}
    added = 0
    for (a, b), _ in pairs:
        if added >= n_pairs:
            break
        if "check" in (a, b) and (a in HIST or b in HIST):
            h = a if a in HIST else b
            c = {"name": f"check*{h}", "kind": "checkx", "a": h}
        elif a in HIST and b in HIST:
            c = {"name": f"{a}*{b}", "kind": "prod", "a": a, "b": b}
        elif (a in HIST or a == "check") and b in NODE_FEATS:
            c = {"name": f"{a}_x_{b}", "kind": "xdepth" if b == "depth" else "xnode", "a": a, "b": b}
        elif (b in HIST or b == "check") and a in NODE_FEATS:
            c = {"name": f"{b}_x_{a}", "kind": "xdepth" if a == "depth" else "xnode", "a": b, "b": a}
        else:
            continue
        if c["name"] in seen:
            continue
        seen.add(c["name"])
        c["from_pair"] = True
        cands.append(c)
        added += 1
    return cands


class ExtDesign(om.Design):
    """orderlib の Design (行列を持たない特徴量) に、候補の列を足したもの。

    基本の列 (10 列。ログ形式 v3 なら threat を足して 12 列) はブロックごとにその場で作り、
    候補の列だけを float32 の配列で持つ。
    block() は (基本の列のブロック, 候補の列のブロック) の組を返す。
    """

    def __init__(self, base, d, cands):
        self.base = base
        self.Kb = base.K
        self.E = None
        if cands:
            # 1 列ずつ計算して float32 の配列に書き込む (float64 の列を全部並べてから変換すると倍以上使う)
            self.E = np.empty((base.shape[0], len(cands)), dtype=np.float32)
            for j, c in enumerate(cands):
                self.E[:, j] = candidate_column(d, c)
        self.K = base.K + len(cands)
        self.shape = (base.shape[0], self.K)

    def block(self, a, b):
        return self.base.block(a, b), (self.E[a:b] if self.E is not None else None)

    def matvec(self, Zb, w):
        Zbase, Eb = Zb
        z = self.base.matvec(Zbase, w[:self.Kb])
        if Eb is not None:
            z += Eb @ w[self.Kb:]
        return z

    def rmatvec(self, Zb, g):
        Zbase, Eb = Zb
        out = self.base.rmatvec(Zbase, g)
        if Eb is None:
            return out
        return np.concatenate([out, g @ Eb])


SOFTMAX = SimpleNamespace(l2=1e-6, prior_l2=0.0, loss="softmax", tau=0.1)


def fit_linear(D_tr, tr, x0=None):
    """softmax で線形モデルを学習する。x0 を渡すとそこから始める (凸なので最適解は同じで、速く収束する)"""
    model = om.Model(D_tr)
    if x0 is None:
        return om.fit_model(model, tr, np.ones(len(tr)), SOFTMAX)[0]
    res = minimize(om.nll_and_grad, x0, args=(model, tr, np.ones(len(tr)), SOFTMAX.l2, 0.0),
                   jac=True, method="L-BFGS-B", options={"maxiter": 3000})
    return res.x


def score_linear(D, theta):
    return om.Model(D).z(theta)


# ---------------------------------------------------------------------------
#  モデルどうしの差
# ---------------------------------------------------------------------------

DELTA_KEYS = ("nll", "mrr", "top1")


def deltas(a, b, units):
    """node_metrics の a → b の各指標の (差, 2×標準誤差)"""
    return {k: om.paired_delta(a[k], b[k], units) for k in DELTA_KEYS}


def fmt_deltas(r):
    return "   ".join(f"Δ{k} {r[k][0]:+.4f} ±{r[k][1]:.4f}" for k in DELTA_KEYS)


def better(r, min_gain=0.0):
    """nll が誤差を超えて (しかも min_gain 以上) 良くなり、mrr は誤差を超えて悪くなっていないか"""
    return -r["nll"][0] > r["nll"][1] and -r["nll"][0] >= min_gain and not -r["mrr"][0] > r["mrr"][1]


def judge(r, min_gain):
    if not better(r, min_gain):
        return ""
    return "◎" if r["mrr"][0] > r["mrr"][1] else "○"


def hide_scale_cols(m):
    m = dict(m)
    m["good_quiet"] = m["good_all"] = float("nan")
    return m


def search_candidates(cands, bcols, tr, va, te, Dtr, Dte, th_lin, nm_lin_te, rows, u_va, u_te, args, cand_res):
    """線形の式に足す候補を検証データで選び、組み合わせをテストデータで確かめる。

    テストデータで候補を選ぶと、たまたま良く見えたものを選んでしまい、良くなった量も確かめられない。
    なので、選ぶのは検証データだけで行い、テストデータは最後に 1 回だけ使う。"""
    print(f"\n=== 5. 線形式への追加候補 ({len(cands)} 個を1つずつ足して学習し、検証データで評価) ===")
    print("  " + u_va.note())
    Dva, _ = om.make_design(va, bcols)
    nm_base = om.node_metrics(score_linear(Dva, th_lin), va)

    def fit(cs, x0):
        th = fit_linear(ExtDesign(Dtr, tr, cs), tr, x0)
        return th, om.node_metrics(score_linear(ExtDesign(Dva, va, cs), th), va)

    for c in cands:
        r = deltas(nm_base, fit([c], np.append(th_lin, 0.0))[1], u_va)  # 追加なしの解から始める
        cand_res.append((c, r))
        print(f"  {c['name']:<22} {fmt_deltas(r)}", flush=True)
    cand_res.sort(key=lambda cr: cr[1]["nll"][0])

    print("\n--- 改善の大きい順 (検証データ。± は 2×標準誤差) ---")
    print(f"  ◎: nll も mrr も誤差を超えて改善 / ○: nll が誤差を超えて改善し、mrr は悪化していない "
          f"(どちらも nll の改善が {args.min_gain:g} 以上)")
    print(f"    {'候補':<22}{'Δnll':>17}{'Δmrr':>17}{'Δtop1':>17}   C++ での実装")
    for c, r in cand_res:
        cells = "".join(f"{r[k][0]:>+9.4f}±{r[k][1]:.4f}" for k in DELTA_KEYS)
        print(f"  {om.pad(judge(r, args.min_gain), 2)}{c['name']:<22}{cells}   {CPP_HINT[c['kind']]}")
    good = [c for c, r in cand_res if judge(r, args.min_gain)]
    if not good:
        print("\n誤差を超えて改善する候補はありませんでした。")
        return None

    # 良い順に 1 つずつ足し、前の組み合わせよりさらに良くなったものだけを残す
    print("\n--- 組み合わせ (検証データ。良い順に 1 つずつ足し、さらに良くなったものだけを残す) ---")
    picked, th, nm = [], th_lin, nm_base
    for c in good:
        th2, nm2 = fit(picked + [c], np.append(th, 0.0))
        r = deltas(nm, nm2, u_va)
        ok = better(r, args.min_gain)
        print(f"  + {c['name']:<20} {fmt_deltas(r)}   {'残す' if ok else 'やめる'}", flush=True)
        if ok:
            picked, th, nm = picked + [c], th2, nm2
    names = [c["name"] for c in picked]

    s = score_linear(ExtDesign(Dte, te, picked), th)
    m = hide_scale_cols(om.ranking_metrics(s, te, np.ones(len(te))))
    r = deltas(nm_lin_te, om.node_metrics(s, te), u_te)
    print(f"\n--- 選んだ組み合わせの確認 (選ぶのに使っていないテストデータ): {', '.join(names)} ---")
    om.print_metrics_table([rows[1], ("線形 + 選んだ候補", m), rows[2]])
    print(f"\n  選んだ候補あり - 線形 (± は 2×標準誤差):  {fmt_deltas(r)}")
    g = rows[1][1]["nll"] - rows[2][1]["nll"]
    if g > 0:
        print(f"  LightGBM との nll の差のうち {100 * (rows[1][1]['nll'] - m['nll']) / g:.0f}% を回収")
    ok = better(r) and r["mrr"][0] >= 0
    # fit_move_order.py での指定 (drop / promote は追加項ではなく基本の特徴。ply・手の数との組み合わせは未対応)
    ex = [c["name"] for c in picked if c["kind"] not in ("flag", "xnode")]
    fl = [c["name"] for c in picked if c["kind"] == "flag"]
    nx = [c["name"] for c in picked if c["kind"] == "xnode"]
    opt = ([f"--features {','.join(bcols + fl)}"] if fl else []) + ([f'--extra "{",".join(ex)}"'] if ex else [])
    if not ok:
        print("  → テストデータでは、良くなったと確かめられませんでした (nll の改善が誤差の範囲か、mrr が下がっています)。\n"
              "     この組み合わせは勧めません。対局を増やしてやり直してください。")
    else:
        print("  → テストデータでも良くなりました。")
        if opt:
            print("  fit_move_order.py で試すには:  " + "  ".join(opt))
        if nx:
            print(f"  ({', '.join(nx)} は fit_move_order.py では未対応です。使うなら C++ に自分で足してください)")
    return {"names": names, "confirmed": bool(ok), "test": {k: {"delta": v[0], "margin": v[1]} for k, v in r.items()}}


# ---------------------------------------------------------------------------
#  SHAP
# ---------------------------------------------------------------------------

def shap_analysis(booster, X, names, imp_order, args):
    if len(X) > args.shap_rows:
        sel = np.sort(np.random.default_rng(args.seed).choice(len(X), args.shap_rows, replace=False))
    else:
        sel = np.arange(len(X))
    Xs = X[sel]
    contrib = booster.predict(Xs, pred_contrib=True, num_iteration=booster.best_iteration)
    depth = Xs[:, names.index("depth")]

    print("\n=== 4. SHAP による効き方の形 (値の区間ごとの平均寄与。大きいほどその手を先に試すべき) ===")
    print("R2: 寄与を値の一次式で近似したときの当てはまり (1 に近いほど線形で十分、低いほど非線形)")
    out = {}
    for f in imp_order:
        if f in NODE_FEATS or f == "pt":
            continue
        j = names.index(f)
        x, s = Xs[:, j].astype(np.float64), contrib[:, j]
        uniq = np.unique(x)
        if len(uniq) <= 12:
            groups = [(f"{u:g}", x == u) for u in uniq]
        else:
            qs = np.unique(np.quantile(x, np.linspace(0, 1, 11)))
            groups = []
            for lo, hi in zip(qs[:-1], qs[1:]):
                m = (x >= lo) & ((x < hi) if hi < qs[-1] else (x <= hi))
                groups.append((f"{lo:.0f}..{hi:.0f}", m))
        A = np.column_stack([x, np.ones_like(x)])
        coef, *_ = np.linalg.lstsq(A, s, rcond=None)
        r2 = 1 - np.sum((s - A @ coef) ** 2) / max(np.sum((s - s.mean()) ** 2), 1e-12)
        print(f"\n[{f}]  R2={r2:.2f}")
        line = []
        for label, m in groups:
            if m.sum() == 0:
                continue
            line.append(f"{label}:{s[m].mean():+.3f}")
        for k in range(0, len(line), 5):
            print("   " + "   ".join(line[k:k + 5]))
        # depth 帯ごとの傾き (history と check のみ)
        slopes = {}
        if f in HIST or f in ("lowply", "check"):
            for lo, hi in [(0, 6), (6, 10), (10, 1000)]:
                m = (depth >= lo) & (depth < hi)
                if m.sum() < 500 or np.std(x[m]) == 0:
                    continue
                c, *_ = np.linalg.lstsq(np.column_stack([x[m], np.ones(m.sum())]), s[m], rcond=None)
                slopes[f"[{lo},{hi if hi < 1000 else 'inf'})"] = float(c[0])
            if slopes:
                base = slopes.get("[0,6)") or next(iter(slopes.values()))
                txt = "   ".join(f"{k}:{v / base:.2f}" if base else f"{k}:{v:.2e}" for k, v in slopes.items())
                print(f"   depth 帯ごとの傾き (浅い帯=1): {txt}")
        out[f] = {"r2": float(r2), "depth_slopes": slopes}
    return out


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", help="ログファイル or ディレクトリ (moveorder_*.bin)")
    ap.add_argument("--max-moves", type=float, default=3_000_000, help="使う手の数の上限 (既定 300万手)")
    ap.add_argument("--min-depth", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=1000, help="木の本数の上限 (early stopping あり)")
    ap.add_argument("--patience", type=int, default=100,
                    help="valid の ndcg@10 がこの本数だけ改善しなければ打ち切る")
    ap.add_argument("--leaves", type=int, default=31, help="木の葉の数")
    ap.add_argument("--lr", type=float, default=0.05, help="学習率")
    ap.add_argument("--threads", type=int, default=0, help="LightGBM と線形モデルのスレッド数 (0 なら自動)")
    ap.add_argument("--shap-rows", type=int, default=100_000,
                    help="SHAP を計算する手の数 (区間ごとの平均を出すだけなので 10 万で十分。増やすと比例して遅くなる)")
    ap.add_argument("--pairs", type=int, default=6, help="追加候補にする特徴ペアの数")
    ap.add_argument("--no-candidates", action="store_true", help="追加候補の評価を省く")
    ap.add_argument("--min-gain", type=float, default=0.001,
                    help="追加候補を選ぶときの、nll の改善の下限 (これより小さい改善は、誤差を超えていても採らない)")
    ap.add_argument("--seed", type=int, default=0, help="間引きと分割の乱数シード")
    ap.add_argument("--no-cache", action="store_true", help="ヘッダ走査の結果を <ログ>.idx.npz に保存しない・使わない")
    ap.add_argument("--json", help="結果を JSON で保存するパス")
    args = ap.parse_args()
    if args.threads > 0:
        om.set_threads(args.threads)
    check_output(args.json)

    tr, va, te, u_va, u_te, has_kdist, has_threat = load_data(args)
    bcols = base_cols(has_threat)
    wte = np.ones(len(te))

    # --- 線形 (fit_move_order.py の既定と同じ特徴) ---
    print("\n線形モデルを学習中 ...", flush=True)
    Dtr, _ = om.make_design(tr, bcols)
    Dte, _ = om.make_design(te, bcols)
    th_lin = fit_linear(Dtr, tr)
    s_lin = score_linear(Dte, th_lin)

    # --- LightGBM ---
    print("LightGBM を学習中 ...", flush=True)
    booster, names = train_lgbm(tr, va, has_kdist, has_threat, args)
    s_gbm = np.empty(te.num_moves)
    step = 1 << 21
    for a in range(0, te.num_moves, step):  # 予測もブロックごとに (全手分の行列を作らない)
        b = min(a + step, te.num_moves)
        s_gbm[a:b] = booster.predict(feature_rows(te, names, a, b), num_iteration=booster.best_iteration)
    if te.num_moves > args.shap_rows:  # SHAP 用の行だけ取り出す
        sel = np.sort(np.random.default_rng(args.seed).choice(te.num_moves, args.shap_rows, replace=False))
        Xte = np.empty((len(sel), len(names)), dtype=np.float32)
        for a in range(0, te.num_moves, step):
            b = min(a + step, te.num_moves)
            k0, k1 = np.searchsorted(sel, [a, b])
            if k1 > k0:
                Xte[k0:k1] = feature_rows(te, names, a, b)[sel[k0:k1] - a]
    else:
        Xte = feature_matrix(te, has_kdist, has_threat)[0]

    rows = [("元の式", om.ranking_metrics(current_score(te), te, wte)),
            ("線形 (fit_move_order)", hide_scale_cols(om.ranking_metrics(s_lin, te, wte))),
            ("LightGBM", hide_scale_cols(om.ranking_metrics(s_gbm, te, wte)))]
    print("\n=== 1. 伸びしろ (テストデータ) ===")
    print("LightGBM と線形の差が、特徴の組み合わせ・非線形で取れる改善の上限の目安")
    print("(good_quiet / good_all は元の式のスケールでしか意味がないので、学習したモデルでは nan)\n")
    om.print_metrics_table(rows)
    nm_lin = om.node_metrics(s_lin, te)
    gap = deltas(nm_lin, om.node_metrics(s_gbm, te), u_te)
    print("\nLightGBM - 線形 (± は 2×標準誤差。これより小さい差は誤差と区別できない):")
    print("  " + fmt_deltas(gap))
    print("  " + u_te.note())
    if not gap["mrr"][0] > gap["mrr"][1] and not -gap["nll"][0] > gap["nll"][1]:
        print("  → 線形との差が誤差の範囲です。今のデータでは、線形の式より良くできるとは言えません。")

    # --- 重要度 ---
    gain = booster.feature_importance("gain", iteration=booster.best_iteration)
    order = np.argsort(-gain)
    tot = gain.sum() or 1.0
    print("\n=== 2. 特徴の重要度 (gain の割合) ===")
    for i in order:
        bar = "#" * int(round(40 * gain[i] / gain[order[0]])) if gain[order[0]] > 0 else ""
        print(f"  {names[i]:<12}{100 * gain[i] / tot:6.2f}%  {bar}")
    print("  (depth / ply / nmoves はノード単位で一定なので、単独では並び順を変えない。"
          "重要度が高ければ、他の特徴の効き方がそれらで変わっているということ)")

    # --- ペア ---
    pairs = pair_interactions(booster, names)
    print("\n=== 3. よく一緒に使われる特徴のペア (親子の分岐の gain の割合) ===")
    for (a, b), v in pairs[:15]:
        print(f"  {a:<12} × {b:<12}{100 * v:6.2f}%")

    # --- SHAP ---
    imp_names = [names[i] for i in order if gain[i] > 0]
    shap_out = shap_analysis(booster, Xte, names, imp_names, args)
    del Xte

    # --- 追加候補 ---
    cand_res, combo = [], None
    if not args.no_candidates:
        combo = search_candidates(make_candidates(pairs, has_kdist, args.pairs), bcols, tr, va, te, Dtr, Dte, th_lin,
                                  nm_lin, rows, u_va, u_te, args, cand_res)

    if args.json:
        out = {"metrics_test": {n: m for n, m in rows},
               "importance_gain": {names[i]: float(gain[i] / tot) for i in order},
               "pairs": [{"a": a, "b": b, "share": v} for (a, b), v in pairs[:30]],
               "shap": shap_out,
               # 差 (d_) は検証データでの値。margin_ は誤差の幅 (2×標準誤差。対局ごと)
               "candidates": [{"name": c["name"], **{f"d_{k}": v[0] for k, v in r.items()},
                               **{f"margin_{k}": v[1] for k, v in r.items()}} for c, r in cand_res],
               "selected": combo}
        save_json(args.json, out)
        print(f"\n保存しました: {args.json}")


if __name__ == "__main__":
    main()
