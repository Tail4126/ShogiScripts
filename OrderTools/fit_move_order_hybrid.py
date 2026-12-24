#!/usr/bin/env python3
"""
浅いノードは線形の式 (fit_move_order.py)、深いノードは小型 MLP (train_move_mlp.py) で quiet 手のスコアを計算する
コードをまとめて作る。貼る場所は、追加パッチ YaneuraOu-masterX-extra の movepick_quiets.h の score_quiets()。

  depth <  D : fit_move_order.py の線形の式 (depth < D のノードだけで学習する)
  depth >= D : train_move_mlp.py の小型 MLP (depth >= D のノードだけで学習する)

D は --split-depth で決める。6,8,10 のように複数書くと、それぞれで両方を学習して、全ノードで見たときの --select の
指標で比べる。いちばん良い D との差が誤差の範囲なら、大きいほうの D を選ぶ (MLP を使うノードが減って、計算が軽い)。

出力 (--out-dir に書く):
  movepick_mlp.h          MLP の整数の重み (MoveMLP::MIN_DEPTH = D)
  movepick_prior.h        --lin-prior を使ったときの事前知識テーブル
  movepick_quiet.cpp      score_quiets() の pass 1 / pass 2 と置き換えるコード (浅いノードの線形の式と、深いノードの MLP)
  lin_d<D>.json           線形の式 (fit_move_order.py の --json と同じ形式。fit_move_order.py --check に使える)
  mlp_d<D>.json           MLP の評価 (train_move_mlp.py の --json と同じ形式)
  hybrid.json             D ごとの全ノードでの評価と、選んだ D

fit_move_order.py / train_move_mlp.py のオプションは、--lin- / --mlp- を頭に付けて渡す:
  --lin-loss mrr --lin-prior t1,t2 --lin-extra check*main   →  fit_move_order.py の --loss mrr --prior t1,t2 ...
  --mlp-hidden 32 --mlp-static full --mlp-epochs 60          →  train_move_mlp.py の --hidden 32 --static full ...
(深さの範囲・出力ファイル・比較の基準は、このスクリプトが決めるので渡せない)

学習済みのエンジン (movepick_quiet.cpp を貼ったもの) の MOVE_ORDER_LOG ビルドで取ったログを --check DIR に渡すと、
浅いノードは lin_d<D>.json、深いノードは movepick_mlp.h と、エンジンの計算が一致するか確かめる。

例:
  python fit_move_order_hybrid.py logs --split-depth 6,8,10 --out-dir hybrid
  python fit_move_order_hybrid.py logs --split-depth 8 --lin-loss mrr --mlp-hidden 32 --out-dir hybrid
  python fit_move_order_hybrid.py logs_after --check hybrid

同じフォルダに fit_move_order.py・train_move_mlp.py・orderlib が必要。
PsvTools の psvlib フォルダも使う (同じフォルダか、隣の PsvTools フォルダから探す)。
必要なもの: Python 3.15 (3.10 以降なら動く), numpy, scipy
"""

import argparse
import json
import os
import sys

import fit_move_order as fmo  # numpy より先に読み込む (BLAS のスレッド数を設定するため)
import train_move_mlp as tmm
from orderlib.cpp import PASTE_FILE, PASTE_FUNC, PASTE_NOTE, emit_header, shift_indent
from orderlib.logs import C_GAME, CHECK_SEE, check_output, save_json
from orderlib.model import margin_factor, print_metrics_table

import numpy as np

# このスクリプトが決めるので、--lin- / --mlp- で渡せないオプション
LIN_RESERVED = {"--max-depth", "--json", "--check", "--header"}
MLP_RESERVED = {"--min-depth", "--json", "--check", "--header", "--base"}
# 全ノードでの評価に使う指標 (ノードの平均。good_all だけは手の数の比)
KEYS = ["top1", "top3", "top10", "mean_rank", "mrr", "nll", "good_quiet", "good_all"]
# 小さいほど良い指標
LOWER_IS_BETTER = {"mean_rank", "nll"}
LIN_INT_PREFIX = "学習 "
MLP_INT_NAME = "MLP (整数, C++ と同じ計算)"


def split_passthrough(rest):
    """--lin-xxx / --mlp-xxx を、それぞれのスクリプトの --xxx に振り分ける (値はそのあとに続く引数)"""
    lin, mlp = [], []
    cur = None
    for tok in rest:
        for prefix, dst, reserved in (("--lin-", lin, LIN_RESERVED), ("--mlp-", mlp, MLP_RESERVED)):
            if tok.startswith(prefix):
                opt = "--" + tok[len(prefix):]
                if opt.split("=", 1)[0] in reserved:
                    sys.exit(f"error: {tok} はこのスクリプトが決めるので指定できません")
                dst.append(opt)
                cur = dst
                break
        else:
            if tok.startswith("--"):
                sys.exit(f"error: 不明なオプション {tok} (fit_move_order.py には --lin-、train_move_mlp.py には "
                         "--mlp- を付けて渡します)")
            if cur is None:
                sys.exit(f"error: どのオプションの値か分かりません: {tok}")
            cur.append(tok)
    return lin, mlp


def lin_int_row(metrics):
    """fit_move_order.py の評価表から、整数化した学習結果の行を探す"""
    for name, m in metrics.items():
        if name.startswith(LIN_INT_PREFIX) and "(整数/" in name:
            return m
    raise RuntimeError("fit_move_order.py の評価表に整数化した結果の行がありません")


def mix(shallow, deep, fn, fm):
    """浅いノードと深いノードの指標を、全ノードでの値に合わせる (good_all は手の数の割合で、ほかはノードの割合で)"""
    return {k: (1 - (fm if k == "good_all" else fn)) * shallow[k] + (fm if k == "good_all" else fn) * deep[k]
            for k in KEYS}


def game_influence(lin, mlp, key, fn):
    """全ノードでの「線形 + MLP - 元の式」の差の、対局ごとのずれ。2 乗して足すと、差の誤差の 2 乗になる。
    (浅いノードと深いノードでは同じ対局が検証用になるので、対局ごとに合わせてから誤差を出す)"""
    paths = lin["valid"]["paths"]
    out = np.zeros(len(paths))
    for part, w in ((lin["valid"], 1.0 - fn), (mlp["valid"], fn)):
        d = part["after"][key] - part["before"][key]
        out += w * np.bincount(part["rows"][:, C_GAME], weights=d - d.mean(), minlength=len(paths)) / len(d)
    return out


def margin(influence):
    """対局ごとのずれから、誤差の幅 (2×標準誤差。検証用の対局が 1 つしかなければ nan)"""
    n = int(np.count_nonzero(influence))
    return margin_factor(n) * float(np.sqrt(np.sum(influence ** 2) * n / (n - 1))) if n > 1 else float("nan")


def choose_split(results):
    """D を選ぶ。いちばん良いものとの差が誤差の範囲のものの中で、いちばん大きい D。"""
    best = max(results, key=lambda r: r["gain"])
    ok = []
    for r in results:
        se = margin(best["influence"] - r["influence"])
        if r is best or best["gain"] - r["gain"] <= se:
            ok.append(r)
    return best, max(ok, key=lambda r: r["split_depth"])


def emit_quiet_code(lin, mlp, split):
    """score_quiets() の pass 1 / pass 2 と置き換えるコード"""
    code1, code2 = lin["code"]
    use_emb = mlp["use_emb"]
    xs = ",\n".join(f"                    {expr}" for _, _, _, expr in tmm.DENSE)
    call = "MoveMLP::score(x)"
    pre = ""
    if use_emb:
        pre = "".join(f"                const int e_{n} = {expr};\n" for n, _, expr in tmm.EMBEDS)
        call = "MoveMLP::score(x, e_ptidx, e_torank, e_kdist_them, e_kdist_us)"
    return shift_indent(f"""        // quiet 手のスコア (fit_move_order_hybrid.py で生成)
        //   depth <  {split} : 線形の式 (pass 1 / pass 2)
        //   depth >= {split} : 小型 MLP (movepick_mlp.h の MoveMLP::MIN_DEPTH)
        if (depth < MoveMLP::MIN_DEPTH)
        {{
            // pass 1
            for (const Move move : ml)
            {{
                ExtMove& m = *it++;
                m          = move;

                const Square    to = m.to_sq();
                const Piece     pc = pos.moved_piece(m);
                const PieceType pt = type_of(pc);

{shift_indent(code1, 8)}
            }}

            // pass 2 : bonus for checks
            for (int i = 0; i < checkCount; ++i)
            {{
                ExtMove& m = first[checkIndex[i]];
                if (pos.see_ge(m, {CHECK_SEE}))
                {{
{shift_indent(code2, 8)}
                }}
            }}
        }}
        else
        {{
            // 深いノードは小型 MLP のスコア
            for (const Move move : ml)
            {{
                ExtMove& m = *it++;
                m          = move;

                const Square    to = m.to_sq();
                const Piece     pc = pos.moved_piece(m);
                const PieceType pt = type_of(pc);
                const int32_t   x[MoveMLP::K] = {{
{xs}}};
{pre}                m.value = {call};
            }}
        }}
""", -4)


def run_check(args):
    """--check : 学習結果を貼ったエンジンのログと、学習結果の計算が一致するか"""
    with open(os.path.join(args.check, "hybrid.json"), encoding="utf-8") as fp:
        h = json.load(fp)
    d = h["split_depth"]
    lin_json = os.path.join(args.check, f"lin_d{d}.json")
    header = os.path.join(args.check, "movepick_mlp.h")
    common = list(args.logs) + (["--threads", str(args.threads)] if args.threads else []) \
        + (["--no-cache"] if args.no_cache else [])
    print(f"=== 浅いノード (depth < {d}) : {lin_json} ===")
    fmo.main(common + ["--check", lin_json])
    print(f"\n=== 深いノード (depth >= {d}) : {header} ===")
    tmm.main(common + ["--check", header])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", help="ログファイル or ディレクトリ (moveorder_*.bin)")
    ap.add_argument("--split-depth", default="8",
                    help="この depth 以上のノードで MLP を使う。6,8,10 のように複数書くと、全ノードでいちばん良いものを選ぶ")
    ap.add_argument("--select", choices=["mrr", "nll", "top1"], default="mrr",
                    help="--split-depth を複数書いたときに比べる指標 (全ノードでの値)")
    ap.add_argument("--out-dir", default=".", help="出力先のフォルダ")
    ap.add_argument("--seed", type=int, default=0, help="間引きと分割の乱数シード (両方のスクリプトに渡す)")
    ap.add_argument("--threads", type=int, default=0, help="計算に使うスレッド数 (0 なら CPU の数。最大16)")
    ap.add_argument("--no-cache", action="store_true", help="ヘッダ走査の結果を <ログ>.idx.npz に保存しない・使わない")
    ap.add_argument("--check", metavar="DIR",
                    help="学習せずに、DIR の学習結果を貼ったエンジンのログと計算が一致するか確かめる")
    args, rest = ap.parse_known_args()
    if args.check:
        if rest:
            sys.exit(f"error: --check では使えないオプション: {' '.join(rest)}")
        run_check(args)
        return
    lin_opts, mlp_opts = split_passthrough(rest)
    try:
        splits = sorted({int(x) for x in args.split_depth.split(",") if x.strip()})
    except ValueError:
        sys.exit(f"error: --split-depth は 8 や 6,8,10 のように整数で書いてください: {args.split_depth}")
    if not splits or splits[0] < 1:
        sys.exit("error: --split-depth は 1 以上にしてください")
    try:
        os.makedirs(args.out_dir, exist_ok=True)
    except OSError as e:
        sys.exit(f"error: {args.out_dir} を作れません: {e.strerror}")
    check_output(os.path.join(args.out_dir, "hybrid.json"))
    common = list(args.logs) + ["--seed", str(args.seed)] + (["--threads", str(args.threads)] if args.threads else []) \
        + (["--no-cache"] if args.no_cache else [])

    results = []
    for d in splits:
        lin_json = os.path.join(args.out_dir, f"lin_d{d}.json")
        print(f"\n{'#' * 100}\n# D = {d} : 浅いノード (depth < {d}) の線形の式 (fit_move_order.py)\n{'#' * 100}\n", flush=True)
        lin = fmo.main(common + ["--max-depth", str(d), "--json", lin_json] + lin_opts, emit=False)
        print(f"\n{'#' * 100}\n# D = {d} : 深いノード (depth >= {d}) の小型 MLP (train_move_mlp.py)\n{'#' * 100}\n", flush=True)
        mlp = tmm.main(common + ["--min-depth", str(d), "--base", lin_json,
                                 "--json", os.path.join(args.out_dir, f"mlp_d{d}.json")] + mlp_opts, emit=False)
        fn, fm = mlp["deep_fraction_nodes"], mlp["deep_fraction_moves"]
        lm, mm = lin["metrics"], mlp["metrics"]
        base_name = next(n for n in mm if n.startswith("適用前: "))
        overall = {
            "元の式": mix(lm["元の式"], mm["元の式"], fn, fm),
            "線形だけ (浅いノードで学習した式を全部に)": mix(lin_int_row(lm), mm[base_name], fn, fm),
            f"線形 + MLP (D = {d})": mix(lin_int_row(lm), mm[MLP_INT_NAME], fn, fm),
        }
        sign = -1.0 if args.select in LOWER_IS_BETTER else 1.0
        inf = sign * game_influence(lin, mlp, args.select, fn)
        gain = sign * (overall[f"線形 + MLP (D = {d})"][args.select] - overall["元の式"][args.select])
        results.append({"split_depth": d, "deep_fraction_nodes": fn, "deep_fraction_moves": fm,
                        "overall": overall, "lin": lin, "mlp": mlp, "gain": gain, "influence": inf})

    # --- 全ノードでの評価 ---
    print(f"\n{'#' * 100}\n# 全ノードでの評価 (検証データ。浅い・深いノードの値を、一様に選んだノードの割合で合わせたもの)\n{'#' * 100}\n")
    print("深いノードの割合は、ログを --min-depth 3 で一様に取っていれば「MLP を使うノードの割合」の目安になる。\n")
    for r in results:
        d = r["split_depth"]
        print(f"--- D = {d} (MLP を使うノード {100 * r['deep_fraction_nodes']:.1f}%、"
              f"手の数で {100 * r['deep_fraction_moves']:.1f}%) ---")
        print_metrics_table(list(r["overall"].items()))
        print()
    best, chosen = choose_split(results)
    d = chosen["split_depth"]
    lin, mlp = chosen["lin"], chosen["mlp"]
    print(f"元の式からの改善 ({args.select}。正の値が改善。± は 2×標準誤差で、対局ごとに計算): "
          + "  ".join(f"D={r['split_depth']}: {r['gain']:+.4f} ±{margin(r['influence']):.4f}" for r in results))
    if len(results) > 1:
        if chosen is best:
            print(f"→ D = {d} を選びました")
        else:
            print(f"→ いちばん良いのは D = {best['split_depth']} ですが、D = {d} との差は誤差の範囲なので、"
                  f"MLP の計算が少ない D = {d} を選びました")
    n_games = int(np.count_nonzero(chosen["influence"]))
    if n_games < 20:
        print(f"注意: 検証用の対局が {n_games} 局だけなので、誤差は 2×標準誤差よりも広げてあります。対局を増やすと狭くなります")
    print()
    if not chosen["gain"] > margin(chosen["influence"]):
        print(f"warning: D = {d} でも、全ノードの {args.select} が元の式より良いとは言えません (差が誤差の範囲か、悪化)。"
              "ログを増やすか、オプションを見直してください。", file=sys.stderr)

    # --- 出力 ---
    mlp_header = os.path.join(args.out_dir, "movepick_mlp.h")
    with open(mlp_header, "w", encoding="utf-8", newline="\n") as fp:
        fp.write(tmm.emit_header(mlp["q"], mlp["args"], "fit_move_order_hybrid.py " + " ".join(sys.argv[1:])))
    headers = [mlp_header]
    if lin["has_tables"]:
        prior_header = os.path.join(args.out_dir, "movepick_prior.h")
        with open(prior_header, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(emit_header(lin["tables"], lin["tint"], "fit_move_order_hybrid.py " + " ".join(sys.argv[1:])))
        headers.insert(0, prior_header)
    code = emit_quiet_code(lin, mlp, d)
    code_path = os.path.join(args.out_dir, "movepick_quiet.cpp")
    with open(code_path, "w", encoding="utf-8", newline="\n") as fp:
        fp.write(code)
    summary = {"split_depth": d, "select": args.select, "lin_options": lin_opts, "mlp_options": mlp_opts,
               "candidates": [{"split_depth": r["split_depth"], "deep_fraction_nodes": r["deep_fraction_nodes"],
                               "deep_fraction_moves": r["deep_fraction_moves"], "overall_valid": r["overall"],
                               "gain": r["gain"], "gain_margin": margin(r["influence"])}
                              for r in results]}
    save_json(os.path.join(args.out_dir, "hybrid.json"), summary)

    print(f"=== 出力 ({args.out_dir}) ===")
    for h in headers:
        print(f"  {os.path.basename(h)}  ({PASTE_FILE} と同じフォルダに置く)")
    print(f"  {os.path.basename(code_path)}  (下の 2) で貼るコード)")
    print(f"  lin_d{d}.json / mlp_d{d}.json / hybrid.json  (学習結果と評価。--check に使う)")
    print(f"\n=== {PASTE_FILE} の変更 ===")
    print("1) 先頭の #include 群に、次を追加する:")
    for h in headers:
        print(f"     #include \"{os.path.basename(h)}\"")
    print(f"2) {PASTE_FUNC} の「// pass 1」の行から、pass 2 の for ループの終わり (最後の「return it;」の直前) までを、")
    print("   次で置き換える:\n")
    print(code)
    print("3) 前に train_move_mlp.py の出力 (pass 2 の後ろの「深いノードは小型 MLP のスコアで置き換える」) を貼っていたら、"
          "それは消す。\n")
    print(PASTE_NOTE)


if __name__ == "__main__":
    main()
