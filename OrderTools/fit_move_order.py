#!/usr/bin/env python3
"""
やねうら王の quiet 手のスコア (指し手の並べ替え) の係数を、MOVE_ORDER_LOG ビルドが出力したログから推定する。

モデル : score = Σ_j w_j * x_j            (x_j = 各history値など)
              [+ T1[駒][段][敵玉距離] + T2[駒][自玉距離]]   (--prior で静的な事前知識テーブルを追加)
学習   : ノードごとに「βカットした手」を正解とするランキング学習
         softmax (既定。凸) / logrank, mrr (上位重視。softmax の解から詰める)
出力   : 現行のスコアとスケールを合わせた整数係数と、そのまま貼れる C++ コード
         (--prior 指定時はテーブルのヘッダファイルも出力)
         貼る場所は、追加パッチ YaneuraOu-masterX-extra の movepick_quiets.h の score_quiets()

学習用と検証用は対局 (ログのファイル) ごとに分け、良くなったかどうかの誤差も対局ごとに出す。

既定の --features (threat_from / threat_to を含む) には、ログ形式 v3 (本家 10.00beta 79fe676 以降に合わせた
パッチのビルド) が必要。

同じフォルダに orderlib が必要。PsvTools の psvlib フォルダも使う (同じフォルダか、隣の PsvTools フォルダから探す)。
必要なもの: Python 3.15 (3.10 以降なら動く), numpy, scipy
"""

import argparse
import json
import os
import sys

from orderlib import model  # numpy より先に読み込む (BLAS のスレッド数を設定するため)
from orderlib.cpp import PASTE_FILE, PASTE_FUNC, PASTE_NOTE, emit_cpp, emit_header
from orderlib.logs import (C_DEPTH, C_FLAGS, C_N, C_VER, CHECK_SEE, CURRENT, FEAT_NAMES, FL_CUTOFF, FL_EXPLORE,
                           GOOD_QUIET_THRESHOLD, THREAT_NAMES, THREAT_VER, Nodes, check_output, current_score,
                           deep_extra, find_logs, load_nodes, require_nodes, save_json, scan_headers, split_by_game,
                           thin_nodes)
from orderlib.model import (BASE_FEATURES, NEAR_MATCH, TABLE_SPECS, Model, ScoreStats, Tables, Units, extra_hint,
                            fit_model, int_score, json_score, make_design, node_metrics, overflow_bound, pad,
                            paired_delta, parse_extra, print_metrics_table, ptidx_name, ranking_metrics, report_match,
                            set_threads, to_raw_coefs)

import numpy as np


def check_json(args, paths):
    """--check : 学習結果 (JSON) の整数の計算と、そのエンジンが記録した値が一致するか"""
    with open(args.check, encoding="utf-8") as fp:
        r = json.load(fp)
    rows = scan_headers(paths, not args.no_cache)
    tot = np.cumsum(rows[:, C_N])
    rows = rows[: max(1, int(np.searchsorted(tot, args.max_moves)))]
    d = load_nodes(paths, rows)
    bad_m = json_score(r, d) != d.value
    bad = int(np.sum(bad_m))
    print(f"{d.num_moves} 手で照合: 不一致 {bad} 手")
    ok = "  → エンジンの計算と学習結果は完全に一致しています"
    ng = f"  → 一致しません。{PASTE_FILE} に貼ったコードが、この JSON の学習結果のものか確認してください"
    if bad:
        # MLP (train_move_mlp.py) を組み込んだエンジンは、depth >= MoveMLP::MIN_DEPTH のノードのスコアを
        # MLP の値で置き換えるので、そこから先だけずれる。depth ごとの不一致の割合から、その境目を探す
        d0 = int(d.depth.min())
        dm = np.repeat(d.depth, d.n) - d0
        cnt = np.bincount(dm)
        nb = np.bincount(dm, weights=bad_m.astype(np.float64))
        rate = nb / np.maximum(cnt, 1)
        ks = np.flatnonzero(cnt)
        cum_n, cum_b = np.cumsum(cnt), np.cumsum(nb)
        for k in ks[1:]:
            n_lo, b_lo = int(cum_n[k - 1]), int(round(cum_b[k - 1]))
            if b_lo <= n_lo * NEAR_MATCH and np.all(rate[ks[ks >= k]] > 0.5):
                D = d0 + int(k)
                print(f"  → depth >= {D} のノードだけがずれています。MLP (train_move_mlp.py) を組み込んだエンジン"
                      f" (MoveMLP::MIN_DEPTH = {D}) なら、\n     MLP で置き換えた分なので正常です"
                      " (MLP の部分は train_move_mlp.py の --check で確かめられます)。")
                print(f"  depth < {D} (この JSON の式で計算するノード) の {n_lo} 手で照合: 不一致 {b_lo} 手")
                report_match(b_lo, n_lo, ok, ng)
                return
        if bad > d.num_moves * NEAR_MATCH:
            cells = [f"{d0 + k}:{100 * rate[k]:.0f}%" for k in ks]
            print("  depth ごとの不一致の割合:")
            for i in range(0, len(cells), 12):
                print("    " + "  ".join(cells[i:i + 12]))
            ng += ("\n     (MLP を組み込んだエンジンなら depth >= MoveMLP::MIN_DEPTH のノードはずれます。"
                   "その depth 未満のノードもログにあれば、ここで見分けます)")
    report_match(bad, d.num_moves, ok, ng)


def print_table_summary(tables, tvals, counts):
    """テーブルの中身を、駒の区分 x 距離 の形に周辺化して表示する (出現回数で重み付け平均)"""
    for t, spec, shape, off, size in zip(tables.names, tables.specs, tables.shapes,
                                         tables.offsets, tables.sizes):
        v = tvals[off:off + size].reshape(shape)
        c = counts[off:off + size].reshape(shape).astype(np.float64)
        # ptidx (先頭) と最後の次元 (距離) 以外を平均で潰す
        axes = tuple(range(1, len(shape) - 1))
        if axes:
            num, den = (v * c).sum(axis=axes), c.sum(axis=axes)
        else:
            num, den = v * c, c
        avg = np.where(den > 0, num / np.maximum(den, 1), np.nan)
        dname = spec[-1][0]
        print(f"\n--- {t.upper()} : 駒の区分 x {dname} の平均値 (m.value の単位。出現回数で重み付け) ---")
        print(pad("駒", 8) + "".join(f"{k:>7}" for k in range(shape[-1])) + f"{'出現数':>10}")
        tot = c.reshape(shape[0], -1).sum(axis=1)
        for i in np.argsort(-tot):
            if tot[i] < 1:
                continue
            cells = "".join(f"{'':>7}" if np.isnan(x) else f"{x:>7.0f}" for x in avg[i])
            print(pad(ptidx_name(i), 8) + cells + f"{int(tot[i]):>10}")


def normalized(coefs, cols):
    """main の係数を元の式と同じ値にそろえた表示用の値 (元の式と見比べやすくする)"""
    if "main" not in cols:
        return dict(zip(cols, coefs))
    km = coefs[cols.index("main")]
    if abs(km) < 1e-12:
        return dict(zip(cols, coefs))
    return {c: v * float(CURRENT["main"]) / km for c, v in zip(cols, coefs)}


def delta_text(a, b, units):
    """node_metrics の a → b の差の表示と、mrr の (差, 2×標準誤差)"""
    dd = {k: paired_delta(a[k], b[k], units) for k in ("nll", "mrr", "top1")}
    return "   ".join(f"Δ{k} {v[0]:+.4f} ±{v[1]:.4f}" for k, v in dd.items()), dd["mrr"]


def main(argv=None, emit=True):
    """argv を省くとコマンドラインの引数を使う。emit=False なら貼るコードの表示とヘッダの書き出しをせず、
    学習結果を dict で返す (fit_move_order_hybrid.py から使う)。"""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", help="ログファイル or ディレクトリ (moveorder_*.bin)")
    ap.add_argument("--nodes", choices=["cutoff", "all"], default="cutoff",
                    help="cutoff: βカットしたノードのみ(既定) / all: PVでalphaを更新しただけのノードも含む")
    ap.add_argument("--explore", choices=["auto", "only", "any"], default="auto",
                    help="auto: ランダム順で探索したノードがあればそれだけ使う(既定) / only / any: 区別しない")
    ap.add_argument("--min-depth", type=int, default=0, help="このdepth未満のノードを除外")
    ap.add_argument("--max-depth", type=int, default=0,
                    help="このdepth以上のノードを除外 (0 なら除外しない)。深いノードを MLP (train_move_mlp.py) に任せるとき、"
                         "線形の式を浅いノードだけで学習するのに使う")
    ap.add_argument("--min-moves", type=int, default=2, help="quiet手がこれ未満のノードを除外")
    ap.add_argument("--weight", choices=["none", "depth", "sqrtdepth"], default="none",
                    help="ノードの重み。深いノードを重視したいなら depth")
    ap.add_argument("--features", default="main,pawn,ch0,ch1,ch2,ch3,ch4,ch5,lowply,check,threat_from,threat_to",
                    help="線形部分の特徴 (カンマ区切り)。drop,promote も追加可。"
                         "threat_from,threat_to はログ形式 v3 が必要 (外すと、学習した式からその項がなくなる)")
    ap.add_argument("--extra", default="",
                    help="追加項 (カンマ区切り。analyze_lgbm.py の候補名)。例: check*main,check*pawn,ch0*main,check_x_depth")
    ap.add_argument("--l2", type=float, default=1e-6, help="線形部分の L2 正則化 (softmax のみ)")
    ap.add_argument("--loss", choices=["softmax", "logrank", "mrr"], default="softmax",
                    help="softmax: 全体の並びを合わせる(既定) / logrank: 上位重視 / mrr: より強く上位重視")
    ap.add_argument("--tau", type=float, default=0.1,
                    help="logrank/mrr の滑らかさ (標準偏差の何倍の差を順位の入れ替わりとみなすか)")
    ap.add_argument("--prior", default="",
                    help="静的な事前知識テーブル。't1' / 't2' / 't1,t2'。"
                         "t1=[駒][段][敵玉距離], t2=[駒][自玉距離] (ログ形式 v2 が必要)")
    ap.add_argument("--prior-l2", type=float, default=1e-5, help="テーブルの L2 正則化 (softmax のみ)")
    ap.add_argument("--prior-min-count", type=int, default=200,
                    help="学習データでの出現回数がこれ未満のマスは 0 に固定する")
    ap.add_argument("--header", default="movepick_prior.h", help="--prior 指定時に出力するヘッダファイル")
    ap.add_argument("--val-ratio", type=float, default=0.2, help="検証用に取り分ける割合")
    ap.add_argument("--scale", choices=["threshold", "lsq"], default="threshold",
                    help="係数の倍率の決め方。threshold: goodQuietThreshold を超える手の割合を現行に合わせる(既定)")
    ap.add_argument("--denom", type=int, default=64, help="整数係数の分母 (m.value = v / denom)")
    ap.add_argument("--depth-buckets", default="",
                    help="例 '3,6,10' : [3,6) [6,10) [10,∞) ごとに別々に学習して線形部分の係数を表示")
    ap.add_argument("--max-moves", type=float, default=10_000_000,
                    help="学習に使う手の数の上限。超える分はノード単位でランダムに間引く (既定 1000万手 ≒ 1〜2GB)")
    ap.add_argument("--seed", type=int, default=0, help="間引きと分割の乱数シード")
    ap.add_argument("--threads", type=int, default=0, help="計算に使うスレッド数 (0 なら CPU の数。最大16)")
    ap.add_argument("--no-cache", action="store_true",
                    help="ヘッダ走査の結果を <ログ>.idx.npz に保存しない・使わない")
    ap.add_argument("--json", help="結果をJSONで保存するパス")
    ap.add_argument("--check", metavar="JSON",
                    help="学習せずに、この学習結果 (--json の出力) を貼ったエンジンのログと計算が一致するか確かめる")
    args = ap.parse_args(argv)
    cmdline = "fit_move_order.py " + " ".join(sys.argv[1:] if argv is None else argv)

    paths = find_logs(args.logs)
    if args.threads > 0:
        set_threads(args.threads)
    if args.check:
        check_json(args, paths)
        return

    cols = [c.strip() for c in args.features.split(",") if c.strip()]
    for c in cols:
        if c not in BASE_FEATURES:
            try:
                is_extra = parse_extra(c) is not None
            except ValueError:
                is_extra = False
            sys.exit(f"error: 未対応の特徴 {c}" + ("  (追加項なので --extra で指定してください)" if is_extra else ""))
    base_cols = list(cols)
    extras = [c.strip() for c in args.extra.split(",") if c.strip()]
    for c in extras:
        try:
            if parse_extra(c) is None:
                raise ValueError(c)
        except ValueError:
            sys.exit(f"error: 未対応の追加項 {c}  {extra_hint(c)}")
        if c in cols:
            sys.exit(f"error: 追加項 {c} が重複しています")
        cols.append(c)
    prior_names = [t.strip() for t in args.prior.split(",") if t.strip()]
    for t in prior_names:
        if t not in TABLE_SPECS:
            sys.exit(f"error: 未対応のテーブル {t} (t1, t2 が使えます)")
    tables = Tables(prior_names) if prior_names else None
    if args.max_depth > 0 and args.max_depth <= args.min_depth:
        sys.exit("error: --max-depth は --min-depth より大きくしてください")
    if not 0 < args.val_ratio < 1:
        sys.exit("error: --val-ratio は 0 より大きく 1 より小さい値にしてください")
    check_output(args.json)
    if tables is not None and emit:
        check_output(args.header)

    rows = scan_headers(paths, not args.no_cache)
    flags = rows[:, C_FLAGS]
    print(f"ログ全体: {len(paths)} files, {len(rows)} nodes, {int(rows[:, C_N].sum())} moves")

    # フィルタ (ヘッダだけで判定できるので、読み込む前に絞る)
    mask = np.ones(len(rows), dtype=bool)
    if any(parse_extra(c) and parse_extra(c)[0] == "near" for c in cols) and tables is None:
        n_v1 = int(np.sum(rows[:, C_VER] < 2))
        if n_v1:
            print(f"注意: near_king_* には玉との距離 (ログ形式 v2) が必要なので、v1 のノード {n_v1} 個は除外します")
            mask &= rows[:, C_VER] >= 2
    if tables is not None:
        n_v1 = int(np.sum(rows[:, C_VER] < 2))
        if n_v1:
            print(f"注意: 玉との距離がない古い形式 (v1) のノード {n_v1} 個は、--prior では使えないので除外します")
            mask &= rows[:, C_VER] >= 2
    if any(c in THREAT_NAMES for c in cols):
        n_old = int(np.sum(rows[:, C_VER] < THREAT_VER))
        if n_old:
            print(f"注意: threat_from / threat_to にはログ形式 v{THREAT_VER} が必要なので、"
                  f"古い形式 (v1/v2) のノード {n_old} 個は除外します")
            mask &= rows[:, C_VER] >= THREAT_VER
            if not mask.any():
                sys.exit("error: ログ形式 v3 のノードがありません。本家 10.00beta (79fe676) 以降に合わせたパッチの "
                         "MOVE_ORDER_LOG ビルドでログを取り直すか、--features から threat_from,threat_to を外してください")
    if args.nodes == "cutoff":
        mask &= (flags & FL_CUTOFF) != 0
    n_exp = int(np.sum((flags & FL_EXPLORE) != 0))
    if args.explore == "only" or (args.explore == "auto" and n_exp > 0):
        mask &= (flags & FL_EXPLORE) != 0
    elif n_exp == 0:
        print("warning: ランダム順探索(MOVE_ORDER_LOG_EXPLORE=1)のノードがありません。"
              "正解手が現行の並び順に偏るので、学習結果は現行の式に引っ張られます。", file=sys.stderr)
    mask &= rows[:, C_DEPTH] >= args.min_depth
    if args.max_depth > 0:
        mask &= rows[:, C_DEPTH] < args.max_depth
        print(f"depth >= {args.max_depth} のノードは使いません (--max-depth)")
    mask &= rows[:, C_N] >= args.min_moves
    mask &= ~deep_extra(rows, args.min_depth)
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        sys.exit("error: 条件に合うノードがありません")

    idx = thin_nodes(rows, idx, args.max_moves, args.seed)
    require_nodes(len(idx))
    rows = rows[idx]

    # 学習/検証の分割 (対局ごと)。読み込む前に分けておき、別々に読み込む (全体のコピーを持たないため)
    G = len(rows)
    (in_train, in_valid), unit, is_game = split_by_game(rows, (args.val_ratio,), args.seed)
    depth_all, n_all = rows[:, C_DEPTH], rows[:, C_N]
    # 使う特徴量の列だけ読む (追加項・テーブルを使うときは全部)
    need = set(base_cols) | set(CURRENT)
    names = None if (extras or tables is not None) else [c for c in FEAT_NAMES if c in need]
    tr, va = (load_nodes(paths, rows[s], names) for s in (in_train, in_valid))
    units = Units(unit[in_valid], is_game)
    num_moves = tr.num_moves + va.num_moves

    # 検算 : ログに記録した value と、Python で再現した元の式のスコアが一致するか
    cur_tr_int = current_score(tr)
    mism = int(np.sum(cur_tr_int != tr.value)) + int(np.sum(current_score(va) != va.value))
    print(f"検算 (元の式の再現): 不一致 {mism} / {num_moves}")
    logged_formula_differs = mism > num_moves * NEAR_MATCH
    if logged_formula_differs:
        print("  ※ ログを取ったエンジンの式が元の式(スクリプトの CURRENT)と違います。")
        print("    学習した係数を貼ったエンジンでログを取った場合は、これで正常です。")
        print("    評価表には「ログ取り時の式」(ログに記録された value)も並べて比較します。")
    elif mism:
        print("  (pawnHistory と continuationHistory はスレッド間で共有されていて記録中に他スレッドが更新するため、"
              "Threads>1 だとわずかにずれます。問題ありません)")

    print(f"学習対象: {G} nodes (平均 {n_all.mean():.1f} 手/ノード, depth {depth_all.min()}..{depth_all.max()})")
    if G < 1000:
        print("warning: ノード数が少ないので結果は不安定です。もっとログを貯めてください。", file=sys.stderr)
    print(f"train {len(tr)} / valid {len(va)} nodes  ({model.N_THREADS} スレッド)\n")

    def weights(x):
        if args.weight == "depth":
            return x.depth.astype(np.float64)
        if args.weight == "sqrtdepth":
            return np.sqrt(x.depth.astype(np.float64))
        return np.ones(len(x))

    Ztr, scales = make_design(tr, cols)
    Zva, _ = make_design(va, cols)
    cur_tr = ScoreStats(cur_tr_int, keep_array=(args.scale == "lsq"))  # 元の式のスコアは統計だけ持つ
    del cur_tr_int, rows
    tr.value = None  # 学習用のノードの value は検算にしか使わない
    wtr, wva = weights(tr), weights(va)

    # --- 線形部分のみ ---
    print(f"学習中 (loss={args.loss}) ...", flush=True)
    m_lin_tr, m_lin_va = Model(Ztr), Model(Zva)
    th_lin, th_lin_soft = fit_model(m_lin_tr, tr, wtr, args)

    # --- テーブルあり ---
    counts = frozen = None
    if tables is not None:
        g_tr, g_va = tables.index(tr), tables.index(va)
        counts = np.zeros(tables.total, dtype=np.int64)
        for g in g_tr:
            counts += np.bincount(g, minlength=tables.total)
        frozen = counts < args.prior_min_count
        print(f"学習中 (loss={args.loss}, テーブル {','.join(prior_names)}: "
              f"{tables.total} マス中 {int((~frozen).sum())} マスを学習, "
              f"{int(frozen.sum())} マスは出現 {args.prior_min_count} 回未満なので 0 固定) ...", flush=True)
        m_tr, m_va = Model(Ztr, g_tr, tables.total), Model(Zva, g_va, tables.total)
        th, th_soft = fit_model(m_tr, tr, wtr, args, frozen)
    else:
        g_tr = g_va = None
        m_tr, m_va, th, th_soft = m_lin_tr, m_lin_va, th_lin, th_lin_soft

    raw, alpha, bias, tvals = to_raw_coefs(th, scales, m_tr, cur_tr, args.scale)
    C = [int(round(x * args.denom)) for x in raw]
    tint = np.rint(tvals).astype(np.int64) if tables is not None else None

    # --- 評価 (検証データ) ---
    def scored(m, theta):
        _, a, b, _ = to_raw_coefs(theta, scales, model_train_of[id(m)], cur_tr, args.scale)
        return m.z(theta) * a + b

    model_train_of = {id(m_lin_va): m_lin_tr, id(m_va): m_tr}
    tag = "+表" if tables is not None else ""
    rows_m = [("元の式", ranking_metrics(current_score(va), va, wva))]
    if logged_formula_differs:
        rows_m.append(("ログ取り時の式", ranking_metrics(va.value.astype(np.int64), va, wva)))
    if tables is not None:
        rows_m.append((f"学習 {args.loss} 表なし", ranking_metrics(scored(m_lin_va, th_lin), va, wva)))
    if args.loss != "softmax":
        rows_m.append((f"学習 softmax{tag}", ranking_metrics(scored(m_va, th_soft), va, wva)))
    s_base = None
    s_int = int_score(C, cols, va, args.denom, bias, tint, g_va)
    if extras:
        print(f"学習中 (比較用: 追加項なし, loss={args.loss}) ...", flush=True)
        Zb_tr, sc_b = make_design(tr, base_cols)
        Zb_va, _ = make_design(va, base_cols)
        mb_tr, mb_va = Model(Zb_tr), Model(Zb_va)
        th_b, _ = fit_model(mb_tr, tr, wtr, args)
        _, a_b, b_b, _ = to_raw_coefs(th_b, sc_b, mb_tr, cur_tr, args.scale)
        s_base = mb_va.z(th_b) * a_b + b_b
        rows_m.append((f"学習 {args.loss} 追加項なし", ranking_metrics(s_base, va, wva)))
    rows_m += [
        (f"学習 {args.loss}{tag} (実数)", ranking_metrics(scored(m_va, th), va, wva)),
        (f"学習 {args.loss}{tag} (整数/{args.denom})",
         ranking_metrics(s_int, va, wva)),
    ]
    print("=== 検証データでの評価 ===")
    print("top1/top3/top10: 正解手が上位k手に入る割合, mean_rank: 平均順位(0始まり), mrr: 平均逆順位")
    print("nll: softmax負対数尤度(温度は最適化)")
    print(f"good_quiet: 正解手が goodQuietThreshold({GOOD_QUIET_THRESHOLD}) を超える割合, "
          "good_all: 全quiet手のうち超える割合\n")
    print_metrics_table(rows_m)
    # 元の式と追加項なしの式から、どれだけ良くなったか (対局ごとの誤差つき)
    nm_cur, nm_new = node_metrics(current_score(va), va), node_metrics(s_int, va)
    print("\n学習した式 (整数) - 元の式  (± は 2×標準誤差):  " + delta_text(nm_cur, nm_new, units)[0])
    if extras:
        text, dmrr = delta_text(node_metrics(s_base, va), nm_new, units)
        print("追加項あり (整数) - 追加項なし  (± は 2×標準誤差):  " + text)
        if not dmrr[0] > dmrr[1]:
            print("  → MRR の改善が誤差の範囲です。追加項を入れる意味は薄そうです。")
    print("  " + units.note())

    print(f"\n=== 係数 (main={CURRENT['main']} にそろえた表示{'。テーブルあり' if tables else ''}) ===")
    nl = normalized(list(raw), cols)
    print(f"{'feature':<10}{pad('元の式', 10, True)}{pad('学習', 12, True)}{pad('整数係数', 10, True)}")
    for c, k in zip(cols, C):
        print(f"{c:<10}{CURRENT.get(c, 0):>10}{nl[c]:>12.3f}{k:>10}")
    print(f"(整数係数は m.value = Σ C*x / {args.denom}{f' + ({bias})' if bias else ''} の C)")

    if tables is not None:
        print(f"\n参考: 元の式のスコアの標準偏差 {cur_tr.sd:.0f} (テーブルの値はこれと同じ単位)")
        print_table_summary(tables, tvals, counts)

    bound = overflow_bound(C, cols)
    if bound >= 2**31:
        print(f"\nwarning: 最悪ケースで int32 をオーバーフローします (|v| <= {bound})。--denom を小さくしてください。")

    if args.depth_buckets:
        edges = [int(x) for x in args.depth_buckets.split(",")] + [10**9]
        print(f"\n=== depth 帯ごとの係数 (線形部分のみで学習。main={CURRENT['main']} にそろえた表示) ===")
        cw = [max(9, len(c) + 1) for c in cols]  # 長い名前の列は広げる
        print(f"{'depth':<12}{'nodes':>8}" + "".join(f"{c:>{w}}" for c, w in zip(cols, cw)))
        for lo, hi in zip(edges[:-1], edges[1:]):
            name = f"[{lo},{'inf' if hi >= 10**9 else hi})"
            n_b = int(np.sum((depth_all >= lo) & (depth_all < hi)))
            if n_b < 200:
                print(f"{name:<12}{n_b:>8}   (ノードが 200 個未満なので省略)")
                continue
            sub = Nodes.concat_subsets(tr, (tr.depth >= lo) & (tr.depth < hi),
                                       va, (va.depth >= lo) & (va.depth < hi))
            Zs, sc = make_design(sub, cols)
            ms = Model(Zs)
            ws, _ = fit_model(ms, sub, weights(sub), args)
            rs, _, _, _ = to_raw_coefs(ws, sc, ms, ScoreStats(current_score(sub), args.scale == "lsq"), args.scale)
            ns = normalized(list(rs), cols)
            print(f"{name:<12}{len(sub):>8}" + "".join(f"{ns[c]:>{w}.2f}" for c, w in zip(cols, cw)))
            del sub, Zs, ms  # 次の帯のコピーを作る前に空ける

    code1, code2 = emit_cpp(C, cols, args.denom, bias, tables)
    if emit:
        print(f"\n=== {PASTE_FILE} に貼るコード ===")
        print(f"{PASTE_FUNC} の2か所を置き換える (ほかの行はそのまま)。")
        if tables is not None:
            print(f"({PASTE_FILE} の先頭の #include 群に  #include \"{os.path.basename(args.header)}\"  を追加する)")
        print("\n--- (1) pass 1 :「int v = ... * int(mainHist[m.raw()])」から「m.value = ...;」までを置き換える ---\n")
        print(code1)
        print(f"\n--- (2) pass 2 :「if (pos.see_ge(m, {CHECK_SEE}))」の {{ }} の中身を置き換える ---\n")
        print(code2)
        print("\n" + PASTE_NOTE)

        if tables is not None:
            with open(args.header, "w", encoding="utf-8", newline="\n") as fp:
                fp.write(emit_header(tables, tint, cmdline))
            print(f"\nテーブルを書き出しました: {args.header}  ({PASTE_FILE} と同じフォルダに置いてください)")

    out = {"features": cols, "extras": extras, "int_coefs": C, "denom": args.denom, "bias": bias,
           "raw_coefs": [float(x) for x in raw],
           "metrics_valid": {name: m for name, m in rows_m},
           "nodes_train": len(tr), "nodes_valid": len(va)}
    if args.max_depth > 0:
        out["max_depth"] = args.max_depth
    if tables is not None:
        out["prior"] = {t: tint[o:o + s].reshape(sh).tolist()
                        for t, o, s, sh in zip(tables.names, tables.offsets, tables.sizes, tables.shapes)}
    if args.json:
        save_json(args.json, out)
        print(f"\n保存しました: {args.json}")
    return {"result": out, "code": (code1, code2), "tables": tables, "tint": tint, "cmdline": cmdline,
            "metrics": dict(rows_m), "loss": args.loss, "denom": args.denom, "has_tables": tables is not None,
            "valid": {"rows": va.rows, "paths": paths, "before": nm_cur, "after": nm_new}}


if __name__ == "__main__":
    main()
