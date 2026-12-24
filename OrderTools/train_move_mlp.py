#!/usr/bin/env python3
"""
深いノード用の小型 MLP を学習し、やねうら王の quiet 手のスコアに使う整数の重み (C++ ヘッダ) を出力する。

モデル (入力 x は history 値などの整数。u = x / スケール):
    score = L・u  +  w2・clip(W1 u + b1 [+ 埋め込み], 0, 1)
      - 線形の項 L は、同じ深いノードで学習した線形モデルで初期化する
        (学習の出発点が線形の最適解なので、線形より悪くなりにくい)
      - 中間層は 0..1 でクリップする ReLU (整数化すると 0..127)
学習 : ノードごとに「βカットした手」を正解とするランキング学習 (softmax / logrank / mrr)。
       numpy で誤差逆伝播 + Adam。検証データで早期終了。
出力 : movepick_mlp.h (整数の重みと推論関数) と、追加パッチ YaneuraOu-masterX-extra の movepick_quiets.h の
       score_quiets() に貼るコード。Python で C++ と同じ整数演算を再現し、量子化による劣化も確認する。

学習用と検証用は対局 (ログのファイル) ごとに分け、「良い / 悪い」の判定に使う誤差も対局ごとに出す。
検証用は早期終了にも使うので、MLP の値はわずかに良めに出る。

入力は 14 個で、threat_from / threat_to があるので、学習にはログ形式 v3 が必要。
--check は、入力が 12 個のヘッダ (threat なし) も確かめられる。

同じフォルダに orderlib が必要。PsvTools の psvlib フォルダも使う (同じフォルダか、隣の PsvTools フォルダから探す)。
必要なもの: Python 3.15 (3.10 以降なら動く), numpy, scipy
"""

import argparse
import json
import os
import re
import sys
import time
from types import SimpleNamespace

from orderlib import model as om  # numpy より先に読み込む (BLAS のスレッド数を設定するため)
from orderlib.cpp import PASTE_FILE, PASTE_FUNC, PASTE_NOTE, shift_indent
from orderlib.logs import (C_DEPTH, C_FLAGS, C_N, C_VER, CHECK_SEE, CURRENT, FEAT_NAMES, FL_CUTOFF, FL_DEEP,
                           FL_EXPLORE, GOOD_QUIET_THRESHOLD, LOW_PLY_HISTORY_SIZE, THREAT_NAMES, THREAT_VER,
                           check_output, current_score, deep_extra, find_logs, load_nodes, require_nodes, save_json,
                           scan_headers, split_by_game, thin_nodes, trunc_div)

import numpy as np
from scipy.special import expit

# ---------------------------------------------------------------------------
#  入力
# ---------------------------------------------------------------------------

# (名前, 正規化のスケール, 取りうる絶対値の上限 (オーバーフロー判定用), C++ の式)
DENSE = [
    ("main", 8192, 32767, "int((*mainHistory)[us][m.raw()])"),
    ("pawn", 8192, 32767, "int(sharedHistory->pawn_entry(pos)[pc][to])"),
    ("ch0", 16384, 32767, "int((*continuationHistory[0])[pc][to])"),
    ("ch1", 16384, 32767, "int((*continuationHistory[1])[pc][to])"),
    ("ch2", 16384, 32767, "int((*continuationHistory[2])[pc][to])"),
    ("ch3", 16384, 32767, "int((*continuationHistory[3])[pc][to])"),
    ("ch4", 16384, 32767, "int((*continuationHistory[4])[pc][to])"),
    ("ch5", 16384, 32767, "int((*continuationHistory[5])[pc][to])"),
    ("lowply", 8192, 32767,
     "ply < LOW_PLY_HISTORY_SIZE ? int((*lowPlyHistory)[ply][m.raw()]) / (1 + ply) : 0"),
    ("check", 1, 1, f"int((pos.check_squares(pt) & to) && pos.see_ge(m, {CHECK_SEE}))"),
    ("drop", 1, 1, "int(m.is_drop())"),
    ("promote", 1, 1, "int(m.is_promote())"),
    # 価値の低い敵駒の利き (ログ形式 v3 から。score_quiets() の pass 1 と同じ判定)。値は PieceValue[pt] か 0。
    # 上限は駒の価値の最大 (竜 1395) より少し大きい値。実際の値がこれを超えたら dense_x で止める
    ("threat_from", 1024, 2047,
     "(!m.is_drop() && bool(threatByLesser[type_of(pos.piece_on(m.from_sq()))] & m.from_sq())) ? PieceValue[pt] : 0"),
    ("threat_to", 1024, 2047, "bool(threatByLesser[pt] & to) ? PieceValue[pt] : 0"),
]
# 前の版 (threat なし、入力 12 個) の入力。--check で前の版のヘッダを確かめるときに使う
DENSE_LEGACY = [x for x in DENSE if x[0] not in THREAT_NAMES]
# --static full で使う埋め込み (名前, 種類の数, C++ の式)
EMBEDS = [
    ("ptidx", 48, "m.is_drop() ? 16 + int(pt) : m.is_promote() ? 32 + int(pt) : int(pt)"),
    ("torank", 9, "int(relative_rank(us, rank_of(to)))"),
    ("kdist_them", 9, "dist(to, pos.square<KING>(~us))"),
    ("kdist_us", 9, "dist(to, pos.square<KING>(us))"),
]
QA = 127  # 中間層の整数化の上限


SCALES = np.array([s for _, s, _, _ in DENSE], dtype=np.float64)
# スケールは 2 のべき乗なので、x / スケール と x * (1 / スケール) は完全に同じ値 (掛け算のほうが速い)
assert all(float(s).is_integer() and int(s) & (int(s) - 1) == 0 for s in SCALES)
INV_SCALES = 1.0 / SCALES
MAXABS = np.array([m for _, _, m, _ in DENSE], dtype=np.int64)
STEP = 1 << 18  # 入力を作るときに、この手数ずつに分けて行う
PRED_STEP = 1 << 16  # 全データの推論・整数化の確認を、この手数ずつに分けて並列に行う (一時配列はスレッドごとに約 25MB)


def dense_x(d, dense=None):
    """C++ と同じ整数の入力 x (手の数 x K, int16。|x| <= 32767 なので int16 に収まる)。
    MLP には u = x / スケール を入れる (to_u)。スケールは 2 のべき乗なので割り算に誤差はない。
    dense を省くと DENSE (今の版の入力)。"""
    dense = DENSE if dense is None else dense
    X = np.empty((d.num_moves, len(dense)), dtype=np.int16)
    for a in range(0, d.num_moves, STEP):
        b = min(a + STEP, d.num_moves)
        for j, (name, _, mx, _) in enumerate(dense):
            x = d.F[a:b, d.fi[name]].astype(np.int32)
            if name == "lowply":
                ply = d.ply_m[a:b]
                x = np.where(ply < LOW_PLY_HISTORY_SIZE, trunc_div(x, 1 + ply), 0)
            if len(x) and int(np.abs(x).max()) > mx:  # 整数化のオーバーフロー判定 (MAXABS) の前提
                sys.exit(f"error: 入力 {name} の値 {int(np.abs(x).max())} が上限 {mx} を超えています "
                         "(train_move_mlp.py の DENSE の上限を見直してください)")
            X[a:b, j] = x
    return X


def to_u(X):
    """正規化した入力 u = x / スケール (float64)"""
    return X * INV_SCALES


def dense_names(use_emb):
    """入力を作るのに要る特徴量の列 (load_nodes の names)"""
    need = {name for name, _, _, _ in DENSE} | set(CURRENT)
    if use_emb:
        need |= {"pt", "drop", "promote", "torank", "kdist_them", "kdist_us"}
    return [c for c in FEAT_NAMES if c in need]


def embed_idx(d, use):
    """埋め込みの番号 (各 uint8。種類の数は 48 以下)"""
    if not use:
        return []
    out = []
    for name, n, _ in EMBEDS:
        x = d.col(name)
        if x.min() < 0 or x.max() >= n:
            sys.exit(f"error: {name} が範囲外です ({x.min()}..{x.max()})。"
                     "--static full にはログ形式 v2 (玉との距離あり) が必要です")
        out.append(x.astype(np.uint8))
    return out


class UDesign(om.Design):
    """int16 で持った x を、orderlib の Model からブロック単位で u = x / スケール (float64) にして使う
    (float64 の u の行列を丸ごと持つのと同じ計算結果で、メモリは 1/4)"""

    def __init__(self, X):
        self.X = X
        self.K = X.shape[1]
        self.shape = X.shape

    def block(self, a, b):
        Z = om.work_buffer(b - a, self.K, "C")  # C 順 (行優先) : float64 の行列の部分と同じ並び
        np.multiply(self.X[a:b], INV_SCALES, out=Z)
        return Z

    def matvec(self, Zb, w):
        return Zb @ w

    def rmatvec(self, Zb, g):
        return g @ Zb


# ---------------------------------------------------------------------------
#  モデル
# ---------------------------------------------------------------------------

class Params:
    def __init__(self, K, H, emb_sizes, rng, L0):
        self.L = L0.astype(np.float64).copy()
        self.W1 = rng.normal(0.0, 1.0 / np.sqrt(K), (H, K))
        self.b1 = np.full(H, 0.5)
        self.w2 = rng.normal(0.0, 0.01, H)
        self.E = [np.zeros((n, H)) for n in emb_sizes]

    def arrays(self):
        return [self.L, self.W1, self.b1, self.w2] + self.E

    def copy(self):
        p = Params.__new__(Params)
        p.L, p.W1, p.b1, p.w2 = self.L.copy(), self.W1.copy(), self.b1.copy(), self.w2.copy()
        p.E = [e.copy() for e in self.E]
        return p


def forward(p, U, eidx):
    """eidx は埋め込みの番号 (intp にしておくと速い)"""
    Hp = U @ p.W1.T
    Hp += p.b1
    if p.E:
        tmp = np.empty_like(Hp)
        for E, idx in zip(p.E, eidx):
            np.take(E, idx, axis=0, out=tmp, mode="clip")  # 番号は範囲内なので clip でも同じ (raise より速い)
            Hp += tmp
    A = np.clip(Hp, 0.0, 1.0)
    return U @ p.L + A @ p.w2, Hp, A


def backward(p, U, eidx, Hp, A, gy):
    gH = gy[:, None] * p.w2[None, :]  # dLoss/dA
    act = Hp > 0.0
    act &= Hp < 1.0
    gH *= act  # dLoss/dHp (clip の内側だけ通す)
    grads = [U.T @ gy, gH.T @ U, gH.sum(axis=0), A.T @ gy]
    if p.E:
        # 埋め込みの勾配 : (列, 番号) ごとの和を 1回の bincount で求める。
        # 同じマスに足す順は、どのやり方でも手の順なので、列ごとに bincount するのと結果は同じ。
        # (gH を転置して列ごとに連続にしておくほうが、bincount が速い)
        H = p.W1.shape[0]
        gT = np.ascontiguousarray(gH.T).ravel()
        for E, idx in zip(p.E, eidx):
            n = len(E)
            flat = (np.arange(H) * n)[:, None] + np.asarray(idx, dtype=np.intp)[None, :]
            grads.append(np.bincount(flat.ravel(), weights=gT, minlength=n * H).reshape(H, n).T)
    return grads


def predict(p, X, eidx):
    """全データの MLP の出力 (ブロックに分けて並列に計算するので、一時配列が小さい)"""
    y = np.empty(len(X))

    def f(r):
        a, b = r
        y[a:b] = forward(p, to_u(X[a:b]), [e[a:b].astype(np.intp) for e in eidx])[0]

    om.pmap(f, [(a, min(a + PRED_STEP, len(X))) for a in range(0, len(X), PRED_STEP)])
    return y


class Batch:
    """ノードの部分集合 (ランキングのグループ)"""

    def __init__(self, n, label):
        self.n = n
        self.starts = (np.cumsum(n) - n).astype(np.int64)
        self.lab_idx = self.starts + label


def loss_grad(y, b, kind, tau):
    """ノード平均の損失と dLoss/dy"""
    W = len(b.n)
    if kind == "softmax":
        lse, ez, se = om.group_logsumexp(y, b)
        loss = float(np.sum(lse - y[b.lab_idx]) / W)
        gy = ez / np.repeat(se, b.n) / W
        gy[b.lab_idx] -= 1.0 / W
        return loss, gy
    # logrank / mrr (fit_move_order.py と同じ滑らかな順位。y を標準偏差で割るので定数倍に依存しない)
    yc = y - y.mean()
    s = float(np.sqrt(np.mean(yc * yc))) + 1e-12
    u = y / s
    dl = (u - np.repeat(u[b.lab_idx], b.n)) / tau
    sig = expit(dl)
    R = np.add.reduceat(sig, b.starts) - 0.5
    if kind == "mrr":
        loss, fp = float(-np.mean(1.0 / (1.0 + R))), 1.0 / (1.0 + R) ** 2
    else:
        loss, fp = float(np.mean(np.log1p(R))), 1.0 / (1.0 + R)
    g = np.repeat(fp / W, b.n) * sig * (1.0 - sig) / tau
    g[b.lab_idx] = 0.0
    g[b.lab_idx] = -np.add.reduceat(g, b.starts)
    return loss, g / s - (g @ y) * yc / (len(y) * s ** 3)


def gather(d, node_ids):
    """ノード番号の列から、手の通し番号と Batch を作る"""
    n = d.n[node_ids]
    off = np.repeat(d.starts[node_ids] - (np.cumsum(n) - n), n)
    idx = off + np.arange(int(n.sum()))
    return idx, Batch(n, d.label[node_ids])


def train(d_tr, X_tr, E_tr, d_va, X_va, E_va, L0, args, emb_sizes, kind, lr, init=None):
    rng = np.random.default_rng(args.seed)
    K = X_tr.shape[1]
    p = init.copy() if init is not None else Params(K, args.hidden, emb_sizes, rng, L0)
    m = [np.zeros_like(a) for a in p.arrays()]
    v = [np.zeros_like(a) for a in p.arrays()]
    t = 0
    b1_, b2_, eps = 0.9, 0.999, 1e-8
    va_batch = Batch(d_va.n, d_va.label)

    def val_score(pp):
        y = predict(pp, X_va, E_va)
        if kind == "softmax":
            return loss_grad(y, va_batch, "softmax", args.tau)[0]  # NLL (小さいほど良い)
        return -om.mrr_of_score(y, d_va, np.ones(len(d_va)))  # -MRR (小さいほど良い)

    best, best_p, bad = val_score(p), p.copy(), 0
    print(f"  初期: valid {'nll' if kind == 'softmax' else '-mrr'} {best:.4f}", flush=True)
    for ep in range(args.epochs):
        t0 = time.time()
        perm = rng.permutation(len(d_tr))
        tot = 0.0
        nb = 0
        for k in range(0, len(perm), args.batch_nodes):
            ids = perm[k:k + args.batch_nodes]
            idx, b = gather(d_tr, ids)
            U = to_u(X_tr[idx])
            ei = [e[idx].astype(np.intp) for e in E_tr]
            y, Hp, A = forward(p, U, ei)
            loss, gy = loss_grad(y, b, kind, args.tau)
            grads = backward(p, U, ei, Hp, A, gy)
            t += 1
            for i, (a, g) in enumerate(zip(p.arrays(), grads)):
                if i > 0:  # 線形の項以外に weight decay
                    g = g + args.wd * a
                m[i] = b1_ * m[i] + (1 - b1_) * g
                v[i] = b2_ * v[i] + (1 - b2_) * g * g
                mh = m[i] / (1 - b1_ ** t)
                vh = v[i] / (1 - b2_ ** t)
                a -= lr * mh / (np.sqrt(vh) + eps)
            tot += loss
            nb += 1
        sc = val_score(p)
        mark = ""
        if sc < best - 1e-5:
            best, best_p, bad, mark = sc, p.copy(), 0, " *"
        else:
            bad += 1
        print(f"  epoch {ep + 1:>3}: train {tot / nb:.4f}  valid {sc:.4f}{mark}  ({time.time() - t0:.0f}s, lr {lr:.1e})",
              flush=True)
        if bad >= args.patience:
            break
        lr *= args.lr_decay
    return best_p


# ---------------------------------------------------------------------------
#  整数化
# ---------------------------------------------------------------------------

def scale_to_value(y, cur):
    """元の式のスコアと同じ単位にする倍率と bias (fit_move_order.py の threshold と同じ考え方)。
    cur は元の式のスコアの統計 (om.ScoreStats)"""
    q = cur.q
    alpha = cur.sd / max(float(y.std()), 1e-12)
    t = float(np.quantile(y, 1.0 - q)) if 0 < q < 1 else 0.0
    return alpha, GOOD_QUIET_THRESHOLD - alpha * t


def quantize(p, alpha, bias):
    """C++ で使う整数の重みを作る。int32 でオーバーフローしない範囲で、なるべく精度の高いシフト量を選ぶ"""
    H, K = p.W1.shape
    lim = 2 ** 31 - 1
    q = {}
    for S1 in range(24, 3, -1):
        A = np.rint(p.W1 * QA / SCALES[None, :] * 2 ** S1).astype(np.int64)
        B = np.rint(p.b1 * QA * 2 ** S1).astype(np.int64) + (1 << (S1 - 1))  # floor シフトを四捨五入にする
        E = [np.rint(e * QA * 2 ** S1).astype(np.int64) for e in p.E]
        worst = np.abs(A) @ MAXABS + np.abs(B) + sum(np.abs(e).max(axis=0) for e in E) if E else \
            np.abs(A) @ MAXABS + np.abs(B)
        if worst.max() < lim // 2:
            q.update(S1=S1, W1T=A.T.copy(), B1=B, E=E)
            break
    else:
        sys.exit("error: 中間層の重みが大きすぎて int32 に収まりません")
    for R in range(12, -1, -1):
        L = np.rint(alpha * p.L / SCALES * 2 ** R).astype(np.int64)
        W2 = np.rint(alpha * p.w2 / QA * 2 ** R).astype(np.int64)
        C0 = int(round(bias * 2 ** R)) + ((1 << (R - 1)) if R > 0 else 0)
        worst = np.abs(L) @ MAXABS + np.abs(W2).sum() * QA + abs(C0)
        if worst < lim // 2:
            q.update(R=R, L=L, W2=W2, C0=C0)
            break
    else:
        sys.exit("error: 出力層の重みが int32 に収まりません")
    return q


def int_forward(q, X, eidx):
    """C++ と同じ整数演算 (int64 で計算し、C++ の int32 でもあふれない範囲であることは quantize で保証)"""
    h = X @ q["W1T"] + q["B1"]
    for e, idx in zip(q["E"], eidx):
        h = h + e[idx]
    a = np.clip(h >> q["S1"], 0, QA)
    total = q["C0"] + X @ q["L"] + a @ q["W2"]
    return total >> q["R"]


def int_scores(q, X, eidx):
    """全データについて int_forward (ブロックに分けて計算する)"""
    out = np.empty(len(X), dtype=np.int64)

    def f(r):
        a, b = r
        out[a:b] = int_forward(q, X[a:b].astype(np.int64), [e[a:b] for e in eidx])

    om.pmap(f, [(a, min(a + PRED_STEP, len(X))) for a in range(0, len(X), PRED_STEP)])
    return out


def c_array(a):
    a = np.asarray(a)
    if a.ndim == 1:
        return "{" + ", ".join(str(int(x)) for x in a) + "}"
    return "{\n    " + ",\n    ".join(c_array(x) for x in a) + "}"


def emit_header(q, args, cmdline):
    H, K = args.hidden, len(DENSE)
    names = ", ".join(n for n, _, _, _ in DENSE)
    emb = bool(q["E"])
    lines = [
        "// 自動生成ファイル (train_move_mlp.py で生成。手で編集しない)",
        f"//   {cmdline}",
        "#ifndef MOVEPICK_MLP_H_INCLUDED",
        "#define MOVEPICK_MLP_H_INCLUDED",
        "",
        "#include <algorithm>",
        "#include <cstdint>",
        "",
        "namespace YaneuraOu {",
        "namespace MoveMLP {",
        "",
        f"constexpr int MIN_DEPTH = {args.min_depth};  // この depth 以上のノードで使う",
        f"constexpr int K = {K};   // 入力: {names}",
        f"constexpr int H = {H};   // 中間層",
        f"constexpr int QA = {QA}; // 中間層の上限",
        f"constexpr int S1 = {q['S1']};",
        f"constexpr int R = {q['R']};",
        f"constexpr int32_t C0 = {q['C0']};",
        "",
        f"alignas(64) constexpr int32_t W1T[K][H] = {c_array(q['W1T'])};",
        f"alignas(64) constexpr int32_t B1[H] = {c_array(q['B1'])};",
        f"alignas(64) constexpr int32_t W2[H] = {c_array(q['W2'])};",
        f"alignas(64) constexpr int32_t L[K] = {c_array(q['L'])};",
    ]
    sig = "const int32_t* x"
    add = ""
    if emb:
        for (name, n, _), e in zip(EMBEDS, q["E"]):
            lines.append(f"alignas(64) constexpr int32_t E_{name.upper()}[{n}][H] = {c_array(e)};")
        sig += ", int pti, int rank, int kthem, int kus"
        add = ("        h[j] = B1[j] + E_PTIDX[pti][j] + E_TORANK[rank][j]"
               " + E_KDIST_THEM[kthem][j] + E_KDIST_US[kus][j];")
    else:
        add = "        h[j] = B1[j];"
    lines += [
        "",
        "// m.value と同じ単位のスコアを返す",
        f"inline int score({sig}) {{",
        "    int32_t h[H];",
        "    for (int j = 0; j < H; ++j)",
        add,
        "    for (int k = 0; k < K; ++k)",
        "    {",
        "        const int32_t xk = x[k];",
        "        for (int j = 0; j < H; ++j)",
        "            h[j] += W1T[k][j] * xk;",
        "    }",
        "    int32_t total = C0;",
        "    for (int k = 0; k < K; ++k)",
        "        total += L[k] * x[k];",
        "    for (int j = 0; j < H; ++j)",
        "        total += W2[j] * std::clamp(h[j] >> S1, 0, QA);",
        "    return total >> R;",
        "}",
        "",
        "}  // namespace MoveMLP",
        "}  // namespace YaneuraOu",
        "",
        "#endif",
    ]
    return "\n".join(lines) + "\n"


def emit_snippet(emb):
    """score_quiets() の、スコアが確定した後 (pass 2 の後ろ) に入れるブロック。
    深いノードだけ、全 quiet 手のスコアを MLP の値で上書きする。"""
    xs = ",\n".join(f"                    {expr}" for _, _, _, expr in DENSE)
    call = "MoveMLP::score(x)"
    pre = ""
    if emb:
        pre = "".join(f"                const int e_{n} = {expr};\n" for n, _, expr in EMBEDS)
        call = "MoveMLP::score(x, e_ptidx, e_torank, e_kdist_them, e_kdist_us)"
    return shift_indent(f"""        // 深いノードは小型 MLP のスコアで置き換える (train_move_mlp.py で生成)
        if (depth >= MoveMLP::MIN_DEPTH)
            for (ExtMove* p = first; p != it; ++p)
            {{
                ExtMove&        m  = *p;
                const Square    to = m.to_sq();
                const Piece     pc = pos.moved_piece(m);
                const PieceType pt = type_of(pc);
                const int32_t x[MoveMLP::K] = {{
{xs}}};
{pre}                m.value = {call};
            }}
""", -4)


def parse_header(path):
    """生成したヘッダを読み込んで、整数の重みを取り出す (--check 用)"""
    txt = open(path, encoding="utf-8").read()
    consts = {k: int(v) for k, v in re.findall(r"constexpr int(?:32_t)? (\w+) = (-?\d+);", txt)}
    arrs = {}
    for name, dims, body in re.findall(r"constexpr int32_t (\w+)((?:\[\w+\])+) = (\{.*?\});", txt, re.S):
        shape = [consts[x] if x in consts else int(x) for x in re.findall(r"\[(\w+)\]", dims)]
        arrs[name] = np.array([int(v) for v in re.findall(r"-?\d+", body)], dtype=np.int64).reshape(shape)
    q = {"S1": consts["S1"], "R": consts["R"], "C0": consts["C0"], "W1T": arrs["W1T"], "B1": arrs["B1"],
         "W2": arrs["W2"], "L": arrs["L"],
         "E": [arrs[f"E_{n.upper()}"] for n, _, _ in EMBEDS] if "E_PTIDX" in arrs else []}
    return q, consts["MIN_DEPTH"]


def check_header(args):
    """MLP を組み込んだログ取り用エンジンのログで、C++ の値と Python の計算が一致するか確かめる"""
    q, min_depth = parse_header(args.check)
    K = q["W1T"].shape[0]
    if K == len(DENSE):
        dense = DENSE
    elif K == len(DENSE_LEGACY):
        dense = DENSE_LEGACY
        print(f"注意: 入力が {K} 個の前の版のヘッダ (threat_from / threat_to なし) として確かめます")
    else:
        sys.exit(f"error: ヘッダの入力の数 K={K} が、この版 ({len(DENSE)}) とも前の版 ({len(DENSE_LEGACY)}) とも違います")
    paths = find_logs(args.logs)
    rows = scan_headers(paths, not args.no_cache)
    rows = rows[rows[:, C_DEPTH] >= min_depth]
    if len(rows) == 0:
        sys.exit(f"error: depth >= {min_depth} のノードがログにありません")
    tot = np.cumsum(rows[:, C_N])
    d = load_nodes(paths, rows[: max(1, int(np.searchsorted(tot, args.max_moves)))])
    s = int_scores(q, dense_x(d, dense), embed_idx(d, bool(q["E"])))
    bad = int(np.sum(s != d.value))
    print(f"depth >= {min_depth} の {d.num_moves} 手で照合: 不一致 {bad} 手")
    om.report_match(bad, d.num_moves, "  → C++ の計算と Python の計算は完全に一致しています",
                     f"  → 一致しません。{PASTE_FILE} に貼ったコードとヘッダが、この学習結果のものか確認してください")


# ---------------------------------------------------------------------------
#  評価の補助
# ---------------------------------------------------------------------------

# 指標の向き (+1: 大きいほど良い, -1: 小さいほど良い, 0: 良し悪しではない)
METRIC_DIR = {"top1": 1, "top3": 1, "top10": 1, "mean_rank": -1, "mrr": 1, "nll": -1, "good_quiet": 1, "good_all": 0}


def print_before_after(ba, before_name, min_depth, n_nodes, fn, fm, base_is_internal, note):
    """MLP 適用前 → 適用後 の全指標の表"""
    print(f"\n=== MLP 適用前 → 適用後 (検証データ, depth >= {min_depth} の {n_nodes} nodes) ===")
    print(f"適用前: {before_name}")
    print("適用後: MLP (整数, C++ と同じ計算)\n")
    pad = om.pad
    print(" " * 12 + pad("適用前", 12, True) + pad("適用後", 12, True) + pad("差", 11, True)
          + pad("誤差(2SE)", 11, True) + pad("判定", 8, True) + pad("全ノード換算の差", 18, True))
    for k, (a, b, dlt, se) in ba.items():
        sgn = METRIC_DIR[k]
        if sgn == 0:
            judge = "-"
        elif not abs(dlt) > se:
            judge = "誤差内"
        else:
            judge = "良い" if dlt * sgn > 0 else "悪い"
        f = fm if k == "good_all" else fn
        print(f"{k:<12}{a:>12.4f}{b:>12.4f}{dlt:>+11.4f}{se:>11.4f}{pad(judge, 8, True)}{dlt * f:>+18.4f}")
    print("\n(mean_rank と nll は小さいほど良い。good_all は良し悪しではなく、goodQuietThreshold を超える quiet の割合)")
    print("(判定: 差が 2SE (標準誤差の2倍) より大きければ 良い/悪い、小さければ 誤差内)")
    print(f"({note})")
    print(f"(全ノード換算の差: MLP を使うのは depth >= {min_depth} のノードだけなので、差 × {100 * fn:.1f}%"
          f" (good_all は手の数で {100 * fm:.1f}%)。")
    print("  ログを --min-depth 3 で一様に取っていれば、depth 3 以上の全ノードでの変化の目安)")
    if base_is_internal:
        print("(--base order.json を付けると、エンジンで実際に使う fit_move_order.py の式を「適用前」にして比べます)")


# ---------------------------------------------------------------------------

def main(argv=None, emit=True):
    """argv を省くとコマンドラインの引数を使う。emit=False ならヘッダの書き出しと貼るコードの表示をせず、
    学習結果を dict で返す (fit_move_order_hybrid.py から使う)。"""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", help="ログファイル or ディレクトリ (moveorder_*.bin)")
    ap.add_argument("--min-depth", type=int, default=8, help="MLP を使う depth の下限 (このノードだけで学習する)")
    ap.add_argument("--hidden", type=int, default=16, help="中間層のユニット数")
    ap.add_argument("--static", choices=["none", "full"], default="none",
                    help="full: 駒の区分・段・玉との距離を埋め込みとして入れる (ログ形式 v2 が必要)")
    ap.add_argument("--loss", choices=["softmax", "logrank", "mrr"], default="mrr")
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5, help="valid が改善しなくなってから打ち切るまでのエポック数")
    ap.add_argument("--batch-nodes", type=int, default=256, help="1バッチのノード数")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--finetune-lr", type=float, default=0.3, help="2段目 (logrank/mrr) の学習率を何倍にするか")
    ap.add_argument("--lr-decay", type=float, default=0.9, help="エポックごとに学習率に掛ける値")
    ap.add_argument("--wd", type=float, default=1e-5, help="weight decay")
    ap.add_argument("--max-moves", type=float, default=5e6, help="使う手の数の上限")
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--header", default="movepick_mlp.h", help="出力するヘッダファイル")
    ap.add_argument("--json", help="結果を保存する JSON ファイル")
    ap.add_argument("--base", metavar="JSON",
                    help="MLP を使わないときの式 (fit_move_order.py の --json で保存したもの)。"
                         "MLP 適用前の値として、これと比べる (省略時は、このスクリプトで学習した線形と比べる)")
    ap.add_argument("--check", metavar="HEADER",
                    help="学習せずに、MLP を組み込んだエンジンのログと HEADER の計算が一致するかだけ確かめる")
    ap.add_argument("--threads", type=int, default=om.N_THREADS,
                    help=f"線形モデルの学習・全データの推論に使うスレッド数 (既定 {om.N_THREADS})")
    ap.add_argument("--no-cache", action="store_true",
                    help="ヘッダ走査の結果を <ログ>.idx.npz に保存しない・使わない")
    args = ap.parse_args(argv)
    cmdline = "train_move_mlp.py " + " ".join(sys.argv[1:] if argv is None else argv)
    om.set_threads(args.threads)
    if args.check:
        check_header(args)
        return
    if not 0 < args.val_ratio < 1:
        sys.exit("error: --val-ratio は 0 より大きく 1 より小さい値にしてください")
    if args.base:  # 長い学習の前に読んでおく
        with open(args.base, encoding="utf-8") as fp:
            base_model = json.load(fp)
    check_output(args.json)
    if emit:
        check_output(args.header)

    # --- 読み込み ---
    paths = find_logs(args.logs)
    rows = scan_headers(paths, not args.no_cache)
    flags = rows[:, C_FLAGS]
    mask = (flags & FL_CUTOFF) != 0
    if np.any((flags & FL_EXPLORE) != 0):
        mask &= (flags & FL_EXPLORE) != 0
    base = mask & (rows[:, C_N] >= 2)
    mask = base & (rows[:, C_DEPTH] >= args.min_depth)
    # 割合は、depth によらず同じ確率で選んだノード (深いノード用の追加分 FL_DEEP を除く) で数える。
    # エンジンは depth >= --min-depth の全ノードで MLP を使うので、ログ形式 (v1/v2/v3) では絞らずに数える
    uni = (flags & FL_DEEP) == 0
    n_all, n_deep = int((base & uni).sum()), int((mask & uni).sum())
    m_all, m_deep = int(rows[base & uni, C_N].sum()), int(rows[mask & uni, C_N].sum())
    print(f"ログ全体: {len(rows)} nodes / 一様に選んだノードのうち depth >= {args.min_depth}: {n_deep} nodes "
          f"({100 * n_deep / max(n_all, 1):.1f}%)")
    print("  (ログを --min-depth 3 で取っていれば、この割合が「MLP を使うノードの割合」の目安)")
    if args.static == "full":
        mask &= rows[:, C_VER] >= 2
    # 入力の threat_from / threat_to はログ形式 v3 から記録される
    n_old = int(np.sum(mask & (rows[:, C_VER] < THREAT_VER)))
    if n_old:
        print(f"注意: 入力の threat_from / threat_to にはログ形式 v{THREAT_VER} が必要なので、"
              f"古い形式 (v1/v2) のノード {n_old} 個は除外します")
        mask &= rows[:, C_VER] >= THREAT_VER
        if not mask.any():
            sys.exit("error: ログ形式 v3 のノードがありません。本家 10.00beta (79fe676) 以降に合わせたパッチの "
                     "MOVE_ORDER_LOG ビルドでログを取り直してください")
    mask &= ~deep_extra(rows, args.min_depth)
    if not mask.any():
        sys.exit(f"error: depth >= {args.min_depth} の条件に合うノードがありません"
                 + (" (--static full はログ形式 v2 のノードだけを使います)" if args.static == "full" else ""))
    if mask.sum() < 2000:
        print("warning: 深いノードが少ないので結果は不安定です。gen_logs.py の --deep-rate を上げて、"
              "深いノードを多めに取ってください。", file=sys.stderr)
    idx = np.flatnonzero(mask)
    idx = thin_nodes(rows, idx, args.max_moves, args.seed)
    require_nodes(len(idx))
    rows = rows[idx]
    n_nodes, avg_n = len(rows), float(rows[:, C_N].mean())

    # train / valid に対局ごとに分けてから読み込む (全体を読んでから分けると、一時的に2倍のメモリが要る)
    (in_train, in_valid), unit, is_game = split_by_game(rows, (args.val_ratio,), args.seed)
    use_emb = args.static == "full"
    names = dense_names(use_emb)  # 学習用は入力に要る列だけ読む (検証用は --base の式の計算にも使うので全部)
    tr = load_nodes(paths, rows[in_train], names)
    va = load_nodes(paths, rows[in_valid])
    units = om.Units(unit[in_valid], is_game)
    print(f"学習対象: {n_nodes} nodes (平均 {avg_n:.1f} 手/ノード)  train {len(tr)} / valid {len(va)}")

    emb_sizes = [n for _, n, _ in EMBEDS] if use_emb else []
    X_tr, X_va = dense_x(tr), dense_x(va)  # int16 (MLP には x / スケール を入れる)
    E_tr, E_va = embed_idx(tr, use_emb), embed_idx(va, use_emb)
    cur_tr = om.ScoreStats(current_score(tr))  # 元の式のスコアの統計 (整数化の倍率を決める)
    tr.drop_move_data()  # 学習用のノードの手ごとのデータは、もう x と埋め込みの番号だけでよい

    # --- 線形 (同じ入力・同じ深いノード) : 比較の基準。softmax の解は MLP の初期値にも使う ---
    print(f"\n線形モデルを学習中 (loss={args.loss}) ...", flush=True)
    la = SimpleNamespace(l2=1e-6, prior_l2=0.0, loss=args.loss, tau=args.tau)
    lin_tr, lin_va = om.Model(UDesign(X_tr)), om.Model(UDesign(X_va))
    L_best, L_soft = om.fit_model(lin_tr, tr, np.ones(len(tr)), la)

    # --- MLP ---
    # 1段目: softmax で中間層を育てる (mrr だけだと勾配が上位の手に集中し、中間層がほとんど育たない)
    # 2段目: --loss が logrank / mrr なら、1段目の結果から上位重視の損失で仕上げる
    print(f"MLP を学習中 (中間 {args.hidden}, 埋め込み {'あり' if use_emb else 'なし'}) ...")
    print("[1段目] softmax")
    p = train(tr, X_tr, E_tr, va, X_va, E_va, L_soft, args, emb_sizes, "softmax", args.lr)
    if args.loss != "softmax":
        print(f"[2段目] {args.loss}")
        p = train(tr, X_tr, E_tr, va, X_va, E_va, L_soft, args, emb_sizes, args.loss, args.lr * args.finetune_lr,
                  init=p)

    # --- 整数化 ---
    alpha, bias = scale_to_value(predict(p, X_tr, E_tr), cur_tr)
    q = quantize(p, alpha, bias)
    y_va = predict(p, X_va, E_va)
    s_int = int_scores(q, X_va, E_va)
    a_l, b_l = scale_to_value(lin_tr.z(L_best), cur_tr)
    s_lin = lin_va.z(L_best) * a_l + b_l

    wva = np.ones(len(va))
    cur_va = current_score(va)
    rows_m = [("元の式", om.ranking_metrics(cur_va, va, wva))]
    # ログを取ったエンジンの式が元の式と違う (学習した係数や MLP を貼ったエンジン) なら、その値も並べる。
    # Threads>1 のログは同じ式でも少しずれる (fit_move_order.py の検算と同じ判定にする)
    if np.mean(cur_va != va.value) > om.NEAR_MATCH:
        rows_m.append(("ログ取り時の式", om.ranking_metrics(va.value.astype(np.int64), va, wva)))
    del cur_va
    s_base = None
    if args.base:
        s_base = om.json_score(base_model, va)
        rows_m.append((f"適用前: {os.path.basename(args.base)}", om.ranking_metrics(s_base, va, wva)))
    rows_m += [
        (f"線形 {args.loss}", om.ranking_metrics(s_lin, va, wva)),
        ("MLP (実数)", om.ranking_metrics(y_va * alpha + bias, va, wva)),
        ("MLP (整数, C++ と同じ計算)", om.ranking_metrics(s_int, va, wva)),
    ]
    print(f"\n=== 検証データ (depth >= {args.min_depth} のノード) での評価 ===")
    print("(good_quiet / good_all は元の式の単位。MLP (整数) は元の式と同じ割合になるよう調整済み)\n")
    om.print_metrics_table(rows_m)
    nm_cur, nm_lin, nm_mlp = (om.node_metrics(s, va) for s in (current_score(va), s_lin, s_int))
    dn, dr, dt = (om.paired_delta(nm_lin[k], nm_mlp[k], units) for k in ("nll", "mrr", "top1"))
    print(f"\nMLP (整数) - 線形  (± は 2×標準誤差):  Δnll {dn[0]:+.4f} ±{dn[1]:.4f}   "
          f"Δmrr {dr[0]:+.4f} ±{dr[1]:.4f}   Δtop1 {dt[0]:+.4f} ±{dt[1]:.4f}")
    if not dr[0] > dr[1]:
        print("  → MRR の改善が誤差の範囲です。この条件では MLP を使う意味は薄そうです。")

    # --- MLP 適用前 → 適用後 (全指標) ---
    if s_base is not None:
        before_name = f"{os.path.basename(args.base)} の式 (fit_move_order.py の結果)"
        s_before = s_base
    else:
        before_name = f"線形 {args.loss} (このスクリプトで depth >= {args.min_depth} のノードだけで学習)"
        s_before = s_lin
    ba = om.metric_deltas(om.node_metrics(s_before, va), nm_mlp, va, units)
    fn, fm = n_deep / max(n_all, 1), m_deep / max(m_all, 1)
    print_before_after(ba, before_name, args.min_depth, len(va), fn, fm, s_base is None, units.note())

    print(f"\n整数化: S1={q['S1']}  R={q['R']}  (C++ の int32 であふれないことを確認済み)")
    flops = len(DENSE) * args.hidden * 2 + args.hidden * 2 + len(DENSE)
    print(f"1手あたりの演算: 掛け算 約 {flops // 2} 回 (1ノード平均 {avg_n:.0f} 手)")

    if emit:
        with open(args.header, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(emit_header(q, args, cmdline))
        print(f"\nヘッダを書き出しました: {args.header}  ({PASTE_FILE} と同じフォルダに置いてください)")
        print(f"\n=== {PASTE_FILE} の変更 ===")
        print(f"1) 先頭の #include 群に  #include \"{os.path.basename(args.header)}\"  を追加")
        print(f"2) {PASTE_FUNC} の、pass 2 の loop の後ろ (最後の「return it;」の直前) に次を入れる:\n")
        print(emit_snippet(use_emb))
        print(PASTE_NOTE)

    if args.json:
        out = {"min_depth": args.min_depth, "hidden": args.hidden, "static": args.static, "loss": args.loss,
               "metrics_valid": {n: m for n, m in rows_m},
               "mlp_minus_linear": {"nll": dn, "mrr": dr, "top1": dt},
               "before_after": {"before": before_name, "after": "MLP (整数)",
                                "deep_fraction_nodes": fn, "deep_fraction_moves": fm,
                                "metrics": {k: dict(zip(("before", "after", "delta", "se2"), v))
                                            for k, v in ba.items()}},
               "nodes_train": len(tr), "nodes_valid": len(va)}
        save_json(args.json, out)
        print(f"\n保存しました: {args.json}")
    return {"q": q, "args": args, "use_emb": use_emb, "cmdline": cmdline, "metrics": dict(rows_m),
            "deep_fraction_nodes": fn, "deep_fraction_moves": fm, "before_after": ba,
            "mlp_minus_linear": {"nll": dn, "mrr": dr, "top1": dt}, "nodes_valid": len(va),
            "valid": {"rows": va.rows, "paths": paths, "before": nm_cur, "after": nm_mlp}}


if __name__ == "__main__":
    main()
