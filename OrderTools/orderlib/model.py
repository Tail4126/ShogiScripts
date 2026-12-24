"""線形モデル (と事前知識テーブル) の学習、並び順の評価の指標、整数の係数への変換。"""

import os
import sys
import threading
import unicodedata
from concurrent.futures import ThreadPoolExecutor

from . import blas  # noqa: F401  (numpy より先に読み込む)

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, stdtrit

from .logs import (GOOD_QUIET_THRESHOLD, HIST_NAMES, LOW_PLY_HISTORY_SIZE, LOWPLY_LCM, THREAT_NAMES, THREAT_SCALE,
                   trunc_div)

HIST_SCALE = 8192.0  # history の正規化のスケール

# --features で指定できる基本の特徴
BASE_FEATURES = [*HIST_NAMES, "lowply", "check", "drop", "promote", *THREAT_NAMES]


def feat_scale(c):
    """基本の特徴の正規化のスケール"""
    if c in ("check", "drop", "promote"):
        return 1.0
    if c in THREAT_NAMES:
        return THREAT_SCALE
    return HIST_SCALE


# ---------------------------------------------------------------------------
#  追加項 (--extra)。analyze_lgbm.py の候補と同じ名前で指定する
#    check*X    : 王手のときだけ X の傾きを変える        E = chk * X
#    X*Y        : history 同士の積                       E = (X * Y) >> 14
#    X_neg      : 負の側だけ傾きを変える                 E = min(X, 0)
#    X_x_depth  : depth で傾きを変える                   E = (X * min(depth, 20)) >> 4
#    check_x_depth : 王手のボーナスを depth で変える     E = chk * min(depth, 20)
#    near_king_them / near_king_us : 玉の近く (距離2以内) E = (dist <= 2)
#  E は C++ でも同じ式で計算する整数。係数 C は v に C * E として足す。
#  (analyze_lgbm.py の候補のうち drop / promote は --features に足す。X_x_ply / X_x_nmoves は未対応)
# ---------------------------------------------------------------------------

def parse_extra(name):
    """追加項の名前を (種類, a, b) にする。基本の特徴なら None、不正なら ValueError"""
    if name in BASE_FEATURES:
        return None
    if name in ("near_king_them", "near_king_us"):
        return ("near", "kdist_" + name.split("_")[-1], None)
    if name.startswith("check*"):
        kind, a, b = "checkx", name[len("check*"):], None
    elif "*" in name:
        a, b = name.split("*", 1)
        kind = "prod"
        if b not in HIST_NAMES:
            raise ValueError(name)
    elif name.endswith("_neg"):
        kind, a, b = "neg", name[:-len("_neg")], None
    elif name.endswith("_x_depth"):
        kind, a, b = "xdepth", name[:-len("_x_depth")], None
        if a == "check":  # 王手は 0/1 なので、history 用の xdepth (>> 4 する) とは別の種類にする
            return ("checkdepth", a, b)
    else:
        raise ValueError(name)
    if a not in HIST_NAMES:
        raise ValueError(name)
    return (kind, a, b)


def extra_hint(name):
    """未対応の追加項を指定されたときの説明"""
    if name in ("drop", "promote"):
        return (f"({name} は追加項ではなく基本の特徴です。--features に足してください。"
                f"例: --features main,pawn,ch0,ch1,ch2,ch3,ch4,ch5,lowply,check,{name})")
    if name in BASE_FEATURES:
        return f"({name} は基本の特徴なので --features で指定します)"
    if name.endswith("_x_ply") or name.endswith("_x_nmoves"):
        return "(ply・手の数との組み合わせは fit_move_order.py では未対応です)"
    return "(例: check*main, ch0*main, main_neg, main_x_depth, check_x_depth, near_king_them)"


# 正規化のスケールと、|E| の上限 (オーバーフロー判定用)
EXTRA_SCALE = {"checkx": 8192.0, "prod": 4096.0, "neg": 8192.0, "xdepth": 10240.0, "checkdepth": 16.0,
               "near": 1.0}
EXTRA_MAX = {"checkx": 32767, "prod": (32767 * 32767) >> 14, "neg": 32767, "xdepth": (32767 * 20) >> 4,
             "checkdepth": 20, "near": 1}


def extra_int(d, name):
    kind, a, b = parse_extra(name)
    if kind == "near":
        return (d.col(a) <= 2).astype(np.int64)
    x = d.col(a)
    if kind == "checkx":
        return d.col("check") * x
    if kind == "prod":
        return (x * d.col(b)) >> 14
    if kind == "neg":
        return np.minimum(x, 0)
    dep = np.minimum(np.repeat(d.depth, d.n), 20)
    if kind == "checkdepth":  # check_x_depth : 王手 (0/1) × depth。シフトすると depth < 16 で 0 になってしまう
        return x * dep
    return (x * dep) >> 4  # xdepth


# ---------------------------------------------------------------------------
#  静的な事前知識テーブル
#
#  駒の区分 (ptidx, 48通り) :
#      盤上の移動 = pt            (pt は移動後の駒種。type_of(pos.moved_piece(m)))
#      駒打ち     = 16 + pt
#      成る手     = 32 + pt       (pt は成った後の駒種)
# ---------------------------------------------------------------------------

PTIDX_NB = 48
TABLE_SPECS = {
    # 攻めの手 : どの駒を、どの段へ、敵玉からどれだけの距離に動かす(打つ)か
    "t1": [("ptidx", PTIDX_NB), ("torank", 9), ("kdist_them", 9)],
    # 守りの手 : どの駒を、自玉からどれだけの距離に動かす(打つ)か
    "t2": [("ptidx", PTIDX_NB), ("kdist_us", 9)],
}
TABLE_DOC = {
    "t1": "T1[駒の区分][移動先の段 relative_rank(0=敵陣の奥)][移動先と敵玉の距離]",
    "t2": "T2[駒の区分][移動先と自玉の距離]",
}
PT_NAMES = ["", "歩", "香", "桂", "銀", "角", "飛", "金", "玉", "と", "杏", "圭", "全", "馬", "龍", "?"]


def ptidx_name(i):
    if i < 16:
        return PT_NAMES[i]
    if i < 32:
        return PT_NAMES[i - 16] + "打"
    pt = i - 32
    return (PT_NAMES[pt - 8] if pt > 8 else PT_NAMES[pt]) + "成"


# ---------------------------------------------------------------------------
#  ブロック単位の並列計算
#
#  1000万手 × 10 列の行列を毎回なめるとメモリの読み書きが律速になるので、
#  手を CHUNK_MOVES 個くらいのブロック (ノードの境界で切る) に分けて計算する。
#  ブロック内の一時配列は CPU のキャッシュに収まり、numpy は計算中に GIL を外すので
#  ブロックをスレッドに配れば並列に進む。
# ---------------------------------------------------------------------------

_TLS = threading.local()  # スレッドごとの作業用バッファ
# Python 3.13 以降は os.process_cpu_count (このプロセスに割り当てられた CPU の数) を使う
N_THREADS = max(1, min(getattr(os, "process_cpu_count", os.cpu_count)() or 1, 16))
# 小さくするとブロックが CPU のキャッシュに収まって1スレッドでは速くなるが、ブロックごとの Python の処理
# (GIL を持つ) の割合が増えて、スレッドが多いと逆に遅くなる。結果もわずかに変わるので 6万5千手のままにする
CHUNK_MOVES = 1 << 16
_POOL = None


def set_threads(n):
    global N_THREADS, _POOL
    N_THREADS = max(1, int(n))
    _POOL = None


def pmap(fn, items):
    """fn を items の各要素に適用する (結果の順は items と同じ)。
    ブロックは小さいので、1つずつではなく連続するブロックをまとめてスレッドに渡す。"""
    global _POOL
    if N_THREADS <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    if _POOL is None:
        _POOL = ThreadPoolExecutor(N_THREADS)
    nb = min(len(items), N_THREADS * 4)
    cuts = [len(items) * i // nb for i in range(nb + 1)]
    parts = _POOL.map(lambda k: [fn(x) for x in items[cuts[k]:cuts[k + 1]]], range(nb))
    return [r for part in parts for r in part]


class Chunk:
    __slots__ = ("g0", "g1", "m0", "m1", "starts", "rep", "lab")


def get_chunks(d):
    """ノードの境界で切ったブロックのリスト (d にキャッシュする)"""
    cks = getattr(d, "_chunks", None)
    if cks is not None:
        return cks
    cks = []
    G = len(d.n)
    ends = d.starts + d.n
    g0 = 0
    while g0 < G:
        m0 = int(d.starts[g0])
        g1 = int(np.searchsorted(ends, m0 + CHUNK_MOVES, side="right"))
        g1 = min(max(g1, g0 + 1), G)
        ck = Chunk()
        ck.g0, ck.g1, ck.m0, ck.m1 = g0, g1, m0, int(ends[g1 - 1])
        ck.starts = (d.starts[g0:g1] - m0).astype(np.int64)
        # 各手が属するノードの番号 (ブロック内のノードはふつう 65536 個以下なので uint16 で足りる)
        ck.rep = np.repeat(np.arange(g1 - g0, dtype=np.uint16 if g1 - g0 <= 65536 else np.int32), d.n[g0:g1])
        ck.lab = (d.lab_idx[g0:g1] - m0).astype(np.int64)
        cks.append(ck)
        g0 = g1
    d._chunks = cks
    return cks


def move_ranges(m, step=CHUNK_MOVES * 4):
    """手の通し番号を、ノードの境界を気にせず等分した範囲のリスト"""
    return [(a, min(a + step, m)) for a in range(0, m, step)]


def work_buffer(rows, cols, order):
    """ブロックの作業用の配列 (float64)。
    毎回 数MB を確保し直すと OS からページをもらい直すのが遅いので、CHUNK_MOVES 行までは
    スレッドごとのバッファを使い回す (返した配列は、同じスレッドが次のブロックを作るまで有効)。
    それより大きいブロック (1回きりの計算や、とても手の多いノード) は、その場で確保して使い捨てる
    (スレッドの数だけ大きなバッファが残り続けないように)。"""
    if rows > CHUNK_MOVES:
        return np.empty((rows, cols), order=order)
    key = "buf_" + order
    buf = getattr(_TLS, key, None)
    # (C 順は列を切り出すと行の間隔が変わるので、列の数がちょうど同じときだけ使い回す)
    if buf is None or buf.shape[1] < cols or (order == "C" and buf.shape[1] != cols):
        buf = np.empty((CHUNK_MOVES, cols), order=order)
        setattr(_TLS, key, buf)
    return buf[:rows, :cols]


# ---------------------------------------------------------------------------
#  モデル : z = Z @ w + Σ_t T_t[idx_t]
# ---------------------------------------------------------------------------

class Design:
    """線形部分の行列 Z (手の数 × 特徴。正規化済み) を、メモリに持たずにブロック単位で作る。

    history などの基本の特徴は、読み込んだ int16 の配列 (d.F) からその場で取り出す。
    lowply と追加項だけは int32 の列として持つ (1列あたり 4 バイト/手)。
    正規化 (1/スケール) は行列に掛けず、重みの側に掛けて計算する。
    """

    def __init__(self, d, cols):
        self.F = d.F
        self.K = len(cols)
        self.shape = (d.num_moves, self.K)
        fidx, fpos, xcols, xpos, scales = [], [], [], [], np.empty(self.K)
        for j, c in enumerate(cols):
            ex = parse_extra(c)
            if ex is not None:
                xcols.append(extra_int(d, c).astype(np.int32))
                xpos.append(j)
                scales[j] = EXTRA_SCALE[ex[0]]
            elif c == "lowply":
                # lowPly / (1+ply) を整数で持つ : L = 1..LOW_PLY_HISTORY_SIZE の最小公倍数 (SIZE=5 なら 60) は
                # 1+ply (ply < SIZE) のどれでも割り切れるので、lowPly * (L / (1+ply)) / L と書ける。
                # 掛ける数 q = L / (1+ply) (ply >= SIZE なら 0) だけを持ち、ブロックを作るときに掛ける
                L = LOWPLY_LCM
                q = np.where(d.ply_m < LOW_PLY_HISTORY_SIZE,
                             L // (1 + np.minimum(d.ply_m, LOW_PLY_HISTORY_SIZE - 1)), 0)
                xcols.append((d.fi["lowply"], q.astype(np.int8 if L <= 127 else np.int32)))
                xpos.append(j)
                scales[j] = HIST_SCALE * L
            else:
                fidx.append(d.fi[c])
                fpos.append(j)
                scales[j] = feat_scale(c)
        self.fidx = np.array(fidx, dtype=np.int64)
        self.xcols = xcols  # int32 の列、または lowply の (F の列, q)
        self.perm = np.array(fpos + xpos, dtype=np.int64)  # ブロック内の列 → cols の番号
        self.cinv = 1.0 / scales[self.perm]
        # d.F 上で連続している列はまとめてコピーする : (ブロック側の開始列, F 側の開始列, 列数)
        self.runs = []
        for k, f in enumerate(fidx):
            if self.runs and self.runs[-1][1] + self.runs[-1][2] == f:
                self.runs[-1][2] += 1
            else:
                self.runs.append([k, f, 1])

    def block(self, a, b):
        """a..b の手の、正規化前の値の行列 (float64)。列の順は [基本の特徴..., lowply・追加項...]"""
        nb = len(self.fidx)
        Z = work_buffer(b - a, self.K, "F")
        for k, f, n in self.runs:
            Z[:, k:k + n] = self.F[a:b, f:f + n]
        for j, x in enumerate(self.xcols):
            if isinstance(x, tuple):  # lowply
                f, q = x
                Z[:, nb + j] = self.F[a:b, f]
                Z[:, nb + j] *= q[a:b]  # 整数の積 (|lowPly * q| < 2^53) なので float64 でも誤差なし
            else:
                Z[:, nb + j] = x[a:b]
        return Z

    def matvec(self, Zb, w):
        return Zb @ (w[self.perm] * self.cinv)

    def rmatvec(self, Zb, g):
        out = np.empty(self.K)
        out[self.perm] = (g @ Zb) * self.cinv
        return out


def make_design(d, cols):
    """線形部分の行列 Z の代わりになる Design と、各列の正規化スケールを返す。"""
    scales = np.array([EXTRA_SCALE[parse_extra(c)[0]] if parse_extra(c) is not None
                       else feat_scale(c) for c in cols])
    return Design(d, cols), scales


class Tables:
    """事前知識テーブルの定義 (全テーブルを1本のパラメータ配列に並べる)"""

    def __init__(self, names):
        self.names = names
        self.specs = [TABLE_SPECS[t] for t in names]
        self.shapes = [tuple(sz for _, sz in spec) for spec in self.specs]
        self.sizes = [int(np.prod(s)) for s in self.shapes]
        self.offsets = np.concatenate([[0], np.cumsum(self.sizes)[:-1]]).astype(np.int64)
        self.total = int(sum(self.sizes))

    def index(self, d):
        """各手が各テーブルのどのマスを引くか (パラメータ配列上の通し番号) のリスト"""
        out = []
        for spec, off in zip(self.specs, self.offsets):
            flat = np.zeros(d.num_moves, dtype=np.int64)
            for name, sz in spec:
                x = d.col(name)
                if x.min() < 0 or x.max() >= sz:
                    if name.startswith("kdist") and x.min() < 0:
                        sys.exit("error: 玉との距離はログ形式 v2 から記録されます。新しい movepick_log.h で"
                                 "ビルドしたエンジンでログを取り直してください。")
                    sys.exit(f"error: {name} が範囲外です ({x.min()}..{x.max()}, 上限 {sz})")
                flat = flat * sz + x
            out.append(off + flat)
        return out


class Model:
    """z = Z @ w + Σ_t T_t[idx_t]。Z は ndarray (float64) でも Design でもよい。"""

    def __init__(self, Z, gidx=None, n_table=0):
        self.Z = Z
        self.K = Z.shape[1]
        self.M = Z.shape[0]
        self.gidx = gidx or []
        self.T = n_table
        self.lazy = isinstance(Z, Design)

    # --- ブロック単位 ---
    def block(self, a, b):
        return self.Z.block(a, b) if self.lazy else self.Z[a:b]

    def zb(self, Zb, theta, a, b):
        w = theta[:self.K]
        z = self.Z.matvec(Zb, w) if self.lazy else Zb @ w
        if self.T:
            t = theta[self.K:]
            for g in self.gidx:
                z += t[g[a:b]]
        return z

    def gb(self, Zb, gz, a, b):
        gw = self.Z.rmatvec(Zb, gz) if self.lazy else gz @ Zb
        if not self.T:
            return gw
        gt = np.zeros(self.T)
        for g in self.gidx:
            gt += np.bincount(g[a:b], weights=gz, minlength=self.T)
        return np.concatenate([gw, gt])

    # --- 全体 (ブロックに分けて並列に計算する) ---
    def z(self, theta):
        out = np.empty(self.M)

        def f(r):
            out[r[0]:r[1]] = self.zb(self.block(*r), theta, *r)

        pmap(f, move_ranges(self.M, CHUNK_MOVES))  # 手ごとに独立な計算なので、区切り方で値は変わらない
        return out

    def grad(self, gz):
        return sum(pmap(lambda r: self.gb(self.block(*r), gz[r[0]:r[1]], *r), move_ranges(self.M)))

    def colsum(self):
        """Z^T 1 (定数なので最初の1回だけ計算する)"""
        if getattr(self, "_colsum", None) is None:
            self._colsum = sum(pmap(lambda r: self.gb(self.block(*r), np.ones(r[1] - r[0]), *r),
                                    move_ranges(self.M)))
        return self._colsum


# ---------------------------------------------------------------------------
#  損失
# ---------------------------------------------------------------------------

def group_logsumexp(z, d):
    gmax = np.maximum.reduceat(z, d.starts)
    ez = np.exp(z - np.repeat(gmax, d.n))
    se = np.add.reduceat(ez, d.starts)
    return gmax + np.log(se), ez, se


def nll_and_grad(theta, model, d, wt, l2, l2t):
    """softmax listwise loss (凸)"""

    def f(ck):
        a, b = ck.m0, ck.m1
        Zb = model.block(a, b)
        z = model.zb(Zb, theta, a, b)
        z -= np.maximum.reduceat(z, ck.starts)[ck.rep]  # ノード内の最大値を引く
        zl = z[ck.lab]
        np.exp(z, out=z)
        se = np.add.reduceat(z, ck.starts)
        w = wt[ck.g0:ck.g1]
        loss = float(np.sum(w * (np.log(se) - zl)))
        z *= (w / se)[ck.rep]  # ここから z は dLoss/dz
        z[ck.lab] -= w
        return loss, model.gb(Zb, z, a, b)

    res = pmap(f, get_chunks(d))
    W = wt.sum()
    nll = sum(r[0] for r in res) / W
    g = sum(r[1] for r in res) / W
    K = model.K
    reg = l2 * (theta[:K] @ theta[:K]) + l2t * (theta[K:] @ theta[K:])
    g[:K] += 2 * l2 * theta[:K]
    g[K:] += 2 * l2t * theta[K:]
    return nll + reg, g


# 上位重視の損失 (滑らかな順位)
#
#  ノードごとに、正解手 l より上にある手の数(順位)を sigmoid で滑らかにした
#      R = Σ_{j≠l} σ((u_j - u_l) / tau)        u = z / std(z)
#  を作り、
#      logrank : log(1 + R)       (勾配 ∝ 1/(1+R)   : DCG 的。やや上位重視)
#      mrr     : -1 / (1 + R)     (勾配 ∝ 1/(1+R)^2 : MRR の近似。強く上位重視)
#  を最小化する。正解手がすでに下位に沈んでいるノード(R が大きい)は勾配が小さくなり、
#  「2〜3位を1位にする」ことに学習が集中する。
#  u は z を全体の標準偏差で割った値なので損失はパラメータの定数倍に依存しない
#  (tau は「標準偏差の何倍の差で順位が入れ替わったとみなすか」)。
#  非凸なので softmax の解を初期値にして L-BFGS で詰める。
#
#  標準偏差 s は全体の値なので、2 回に分けて計算する。
#    1 回目: z と、s を求めるための和、Z^T z を求める
#    2 回目: s を使って g = dLoss/du と Z^T g を求める
#  勾配は  Z^T g / s - (g・z) / (N s^3) * Z^T (z - mean)  (s が z に依存する分の補正)

def smooth_rank_loss_and_grad(theta, model, d, wt, tau, kind):
    cks = get_chunks(d)
    N = d.num_moves
    z = np.empty(N)

    def p1(ck):
        a, b = ck.m0, ck.m1
        Zb = model.block(a, b)
        zz = model.zb(Zb, theta, a, b)
        z[a:b] = zz
        return float(zz.sum()), float(zz @ zz), model.gb(Zb, zz, a, b)

    r1 = pmap(p1, cks)
    mean = sum(r[0] for r in r1) / N
    s = float(np.sqrt(max(sum(r[1] for r in r1) / N - mean * mean, 0.0))) + 1e-12
    Ztzc = sum(r[2] for r in r1) - mean * model.colsum()  # Z^T (z - mean)

    def p2(ck):
        a, b = ck.m0, ck.m1
        zz = z[a:b]
        u = zz / s
        u -= u[ck.lab][ck.rep]
        u /= tau
        sig = expit(u)
        R = np.add.reduceat(sig, ck.starts) - 0.5  # 正解手自身の σ(0)=0.5 を除く
        w = wt[ck.g0:ck.g1]
        if kind == "mrr":
            loss = -float(np.sum(w / (1.0 + R)))
            fp = 1.0 / (1.0 + R) ** 2
        else:  # logrank
            loss = float(np.sum(w * np.log1p(R)))
            fp = 1.0 / (1.0 + R)
        g = sig * (1.0 - sig)
        g *= (w * fp / tau)[ck.rep]
        g[ck.lab] = 0.0
        g[ck.lab] = -np.add.reduceat(g, ck.starts)
        return loss, model.gb(model.block(a, b), g, a, b), float(g @ zz)

    r2 = pmap(p2, cks)
    W = wt.sum()
    loss = sum(r[0] for r in r2) / W
    A = sum(r[1] for r in r2)
    gz_dot = sum(r[2] for r in r2)
    return loss, A / (s * W) - gz_dot / (W * N * s ** 3) * Ztzc


def fit_model(model, d, wt, args, frozen=None, x0=None):
    """--loss に応じて学習する。frozen: 0 に固定するテーブルのマス (bool 配列)。
    x0: softmax の学習の初期値 (省略時は 0)。
    戻り値: (最終のパラメータ, softmax のパラメータ)"""
    n = model.K + model.T
    bounds = None
    if model.T and frozen is not None:
        bounds = [(None, None)] * model.K + [(0.0, 0.0) if f else (None, None) for f in frozen]
    res = minimize(nll_and_grad, np.zeros(n) if x0 is None else np.asarray(x0, dtype=np.float64),
                   args=(model, d, wt, args.l2, args.prior_l2),
                   jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 3000})
    if not res.success:
        print(f"warning: 最適化が収束しませんでした: {res.message}", file=sys.stderr)
    th_soft = res.x
    if args.loss == "softmax":
        return th_soft, th_soft
    res = minimize(smooth_rank_loss_and_grad, th_soft, args=(model, d, wt, args.tau, args.loss),
                   jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 1000})
    if not res.success and res.nit < 5:
        print(f"warning: {args.loss} の最適化がうまく進みませんでした: {res.message}", file=sys.stderr)
    return res.x, th_soft


# ---------------------------------------------------------------------------
#  評価
# ---------------------------------------------------------------------------

def _node_nll(s, d, scale, wt=None):
    """スコア s を scale 倍して softmax にかけたときの、ノードごとの NLL (wt があれば重み付きの和)"""

    def f(ck):
        z = s[ck.m0:ck.m1] * scale
        z -= np.maximum.reduceat(z, ck.starts)[ck.rep]
        zl = z[ck.lab]
        np.exp(z, out=z)
        v = np.log(np.add.reduceat(z, ck.starts)) - zl
        return float(np.sum(wt[ck.g0:ck.g1] * v)) if wt is not None else v

    res = pmap(f, get_chunks(d))
    return sum(res) if wt is not None else np.concatenate(res)


def _best_temperature(s, d, wt):
    """NLL が最小になる倍率 (log) を探す。戻り値: (log 倍率, そのときの NLL の重み付き平均)"""
    sd = float(s.std()) or 1.0
    W = float(wt.sum())
    r = minimize_scalar(lambda lt: _node_nll(s, d, np.exp(lt) / sd, wt) / W, bounds=(-8, 8),
                        method="bounded", options={"xatol": 1e-4})
    return r.x, sd, r.fun


def nll_of_score(score, d, wt):
    """スケールが任意のスコアについて、温度だけ最適化したときの NLL"""
    return _best_temperature(np.asarray(score, dtype=np.float64), d, wt)[2]


def _node_ranks(score, d):
    """ノードごとの (正解手より上の手の数, 正解手と同点の手の数)"""

    def f(ck):
        sc = score[ck.m0:ck.m1]
        r = sc[ck.lab][ck.rep]
        gt = np.add.reduceat((sc > r).astype(np.int32), ck.starts)
        eq = np.add.reduceat((sc == r).astype(np.int32), ck.starts) - 1
        return gt, eq

    res = pmap(f, get_chunks(d))
    return np.concatenate([r[0] for r in res]).astype(np.int64), np.concatenate([r[1] for r in res]).astype(np.int64)


def mrr_of_score(score, d, wt):
    """ranking_metrics の mrr だけを計算する (NLL の温度の最適化をしないぶん速い)"""
    gt, eq = _node_ranks(score, d)
    rank = gt + 0.5 * eq
    return float(np.sum(wt / (rank + 1)) / wt.sum())


def ranking_metrics(score, d, wt):
    """正解手(βカットした手)が何番目に並ぶか。同点は平均順位で扱う。"""
    gt, eq = _node_ranks(score, d)
    rank = gt + 0.5 * eq  # 0始まり
    W = wt.sum()
    top1 = np.where(gt == 0, 1.0 / (eq + 1), 0.0)
    return {
        "top1": float(np.sum(wt * top1) / W),
        "top3": float(np.sum(wt * (rank < 3)) / W),
        "top10": float(np.sum(wt * (rank < 10)) / W),
        "mean_rank": float(np.sum(wt * rank) / W),
        "mrr": float(np.sum(wt / (rank + 1)) / W),
        "nll": float(nll_of_score(score, d, wt)),
        "good_quiet": float(np.sum(wt * (score[d.lab_idx] > GOOD_QUIET_THRESHOLD)) / W),
        "good_all": float(np.mean(score > GOOD_QUIET_THRESHOLD)),
    }


def node_metrics(score, d):
    """ノードごとの各指標 (nll は、全体で温度を最適化してから計算する)。ranking_metrics の値は、これのノード平均になる。
    good_all だけは手の数の比なので、ノードごとの「超えた手の数」(good_cnt) を返す。"""
    s = np.asarray(score, dtype=np.float64)
    gt, eq = _node_ranks(score, d)
    rank = gt + 0.5 * eq
    lt, sd, _ = _best_temperature(s, d, np.ones(len(d.n)))
    above = np.asarray(score) > GOOD_QUIET_THRESHOLD
    return {
        "top1": np.where(gt == 0, 1.0 / (eq + 1), 0.0),
        "top3": (rank < 3).astype(np.float64),
        "top10": (rank < 10).astype(np.float64),
        "mean_rank": rank.astype(np.float64),
        "mrr": 1.0 / (rank + 1),
        "nll": _node_nll(s, d, np.exp(lt) / sd),
        "good_quiet": above[d.lab_idx].astype(np.float64),
        "good_cnt": np.add.reduceat(above.astype(np.int64), d.starts).astype(np.float64),
    }


# --- 誤差 (対局ごと) ---

def margin_factor(n):
    """「誤差の範囲」を標準誤差の何倍とみなすか。ふつうは 2 倍。標準誤差そのものが不確かになる、対局の数 n が少ないときは、
    その分だけ広げる (t 分布の 95% の幅)。"""
    return max(2.0, float(stdtrit(n - 1, 0.975))) if n > 1 else float("nan")


class Units:
    """誤差を出す単位。unit はノードごとの単位の番号、is_game は単位が対局か (どちらも split_by_game の戻り値)。"""

    def __init__(self, unit, is_game):
        self.is_game = is_game
        _, self.inv = np.unique(unit, return_inverse=True)
        self.n = int(self.inv.max()) + 1

    def margin(self, resid):
        """ノードごとの残差 (平均 0) の和の誤差の幅 (2×標準誤差)。同じ対局のノードは似ていて独立とみなせないので、
        対局ごとに足してから出す。"""
        if self.n < 2:
            return float("nan")
        s = np.bincount(self.inv, weights=resid, minlength=self.n)
        return margin_factor(self.n) * float(np.sqrt(np.sum(s * s) * self.n / (self.n - 1)))

    def note(self):
        text = f"誤差は{'対局' if self.is_game else '続いたノードのまとまり'}ごとに出しています ({self.n} 個)。"
        return text + ("数が少ないので、2×標準誤差よりも広げてあります。対局を増やすと狭くなります" if self.n < 20 else "")


def paired_delta(a, b, units):
    """ノードごとの値の差 b - a の平均と、誤差の幅 (2×標準誤差)"""
    diff = np.asarray(b, dtype=np.float64) - a
    m = float(diff.mean())
    return m, units.margin(diff - m) / len(diff)


def metric_deltas(a, b, d, units):
    """node_metrics の a → b の変化。各指標の (a の値, b の値, 差, 誤差の幅 (2×標準誤差))。
    ノードごとの対応のある差で標準誤差を出す (同じノードで比べるので、別々に測るより誤差が小さい)。"""
    out = {k: (float(a[k].mean()), float(b[k].mean()), *paired_delta(a[k], b[k], units))
           for k in ("top1", "top3", "top10", "mean_rank", "mrr", "nll", "good_quiet")}
    n = d.n.astype(np.float64)
    tot = float(n.sum())
    diff = b["good_cnt"] - a["good_cnt"]
    dg = float(diff.sum() / tot)
    out["good_all"] = (float(a["good_cnt"].sum() / tot), float(b["good_cnt"].sum() / tot), dg,
                       units.margin(diff - dg * n) / tot)
    return out


# スレッド間で共有される history (pawnHistory と continuationHistory) は、スコアを計算してから
# ログに記録するまでの間に他のスレッドが更新することがあるので、Threads>1 のログは少しずれる。
# (Threads=8 で数 0.1% 程度。式そのものが違えば、ほぼ全部の手がずれる)
NEAR_MATCH = 0.05


def report_match(bad, n, ok_msg, ng_msg):
    """照合結果の表示 (--check 用)"""
    if bad == 0:
        print(ok_msg)
    elif bad <= n * NEAR_MATCH:
        print(f"  → ほぼ一致 ({100 * bad / n:.2f}% の手がずれています)。Threads>1 で取ったログなら正常です\n"
              "     (pawnHistory と continuationHistory はスレッド間で共有されていて、記録の途中で他のスレッドが"
              "更新するため)。\n     Threads=1 で取ったログでずれるなら、式の一部 (lowply など) が違います")
    else:
        print(ng_msg)


def dwidth(text):
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def pad(text, width, right=False):
    """全角文字を2桁として幅をそろえる"""
    sp = " " * max(0, width - dwidth(text))
    return sp + text if right else text + sp


def print_metrics_table(rows):
    keys = ["top1", "top3", "top10", "mean_rank", "mrr", "nll", "good_quiet", "good_all"]
    print(" " * 28 + "".join(f"{k:>11}" for k in keys))
    for name, m in rows:
        print(pad(name, 28) + "".join(f"{m[k]:>11.4f}" for k in keys))


# ---------------------------------------------------------------------------
#  係数の変換 (整数で計算したときのスコア)
# ---------------------------------------------------------------------------

class ScoreStats:
    """to_raw_coefs が使う、元の式のスコアの統計 (goodQuietThreshold を超える割合と標準偏差)。
    スコアの配列そのもの (8 バイト/手) は、--scale lsq などで必要なときだけ持つ。"""

    def __init__(self, cur, keep_array=False):
        c = np.asarray(cur).astype(np.float64)
        self.q = float(np.mean(c > GOOD_QUIET_THRESHOLD))
        self.sd = float(c.std())
        self.arr = c if keep_array or not (0.0 < self.q < 1.0) else None


def to_raw_coefs(theta, scales, model, cur_score, mode="threshold"):
    """学習したパラメータを、現行スコアと同じスケールに変換する。

    並び順は定数倍で変わらないが、goodQuietThreshold や
    partial_insertion_sort のしきい値 (係数 * depth) は絶対値で効くので倍率を決める必要がある。
      threshold : 値のばらつき(標準偏差)を現行に合わせ、さらに定数 bias を足して
                  goodQuietThreshold を超える quiet 手の割合が現行と同じになるようにする (既定)
                  (bias はノード内の並び順を変えないが、GOOD/BAD QUIET の境界を決める)
      lsq       : 現行スコアとの二乗誤差が最小になる倍率 (bias なし)
    cur_score は元の式のスコアの配列か ScoreStats。
    戻り値: (線形部分の係数, 倍率, bias, テーブルの値(現行スコアの単位))
    """
    st = cur_score if isinstance(cur_score, ScoreStats) else ScoreStats(cur_score, keep_array=True)
    z = model.z(theta)
    K = model.K
    alpha, bias = None, 0
    if mode == "threshold":
        q = st.q
        sz = float(z.std())
        if 0.0 < q < 1.0 and sz > 0:
            alpha = st.sd / sz
            t = float(np.quantile(z, 1.0 - q))  # z > t となる割合が q
            bias = int(round(GOOD_QUIET_THRESHOLD - alpha * t))
    if alpha is None:
        if st.arr is None:
            sys.exit("error: 学習したスコアがすべて同じ値になりました (倍率を決められません)")
        alpha = float(z @ st.arr) / float(z @ z)
    return alpha * theta[:K] / scales, alpha, bias, alpha * theta[K:]


def int_score(C, cols, d, denom, bias=0, tint=None, gidx=None):
    """整数化した係数で C++ と同じ計算をしたときのスコア"""
    v = np.zeros(d.num_moves, dtype=np.int64)
    for c, k in zip(cols, C):
        if c == "lowply":
            lp = trunc_div(k * d.col("lowply"), 1 + d.ply_m)
            v += np.where(d.ply_m < LOW_PLY_HISTORY_SIZE, lp, 0)
        elif parse_extra(c) is not None:
            v += k * extra_int(d, c)
        else:
            v += k * d.col(c)
    v = trunc_div(v, denom) + bias
    if tint is not None:
        for g in gidx:
            v = v + tint[g]
    return v


def json_score(r, d):
    """学習結果 (--json で保存したもの) を貼ったエンジンが計算するスコア (C++ と同じ整数の計算)"""
    cols, C, denom, bias = r["features"], r["int_coefs"], r["denom"], r["bias"]
    tint = gidx = None
    if r.get("prior"):
        tables = Tables(list(r["prior"]))
        tint = np.concatenate([np.array(r["prior"][t]).ravel() for t in tables.names])
        gidx = tables.index(d)
    return int_score(C, cols, d, denom, bias, tint, gidx)


def overflow_bound(C, cols):
    def mx(c):
        ex = parse_extra(c)
        if ex is not None:
            return EXTRA_MAX[ex[0]]
        return 1 if c in ("check", "drop", "promote") else 32767
    return sum(abs(k) * mx(c) for c, k in zip(cols, C))
