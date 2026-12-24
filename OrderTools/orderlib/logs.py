"""指し手の並べ替えのログ (MOVE_ORDER_LOG ビルドのやねうら王が書く moveorder_*.bin) の読み込み。"""

import functools
import glob
import json
import math
import mmap
import os
import re
import struct
import sys
import time
from array import array

from . import blas  # noqa: F401  (numpy より先に読み込む)

import numpy as np

from psvlib.psv_common import json_clean

# ---------------------------------------------------------------------------
#  ログ形式 (movepick_log.h と一致させること)
#    v1 "MOL1" : 特徴 14 個 (MoveRec 36 bytes)
#    v2 "MOL2" : 特徴 16 個 (MoveRec 40 bytes)  玉との距離を追加
#    v3 "MOL3" : 特徴 18 個 (MoveRec 44 bytes)  価値の低い敵駒の利き (threat_from / threat_to) を追加
#                (本家 10.00beta 79fe676 の quiet の式に入った項。値は PieceValue[pt] か 0)
# ---------------------------------------------------------------------------

FEAT_NAMES = ["main", "pawn", "ch0", "ch1", "ch2", "ch3", "ch4", "ch5",
              "lowply", "check", "drop", "promote", "pt", "torank",
              "kdist_them", "kdist_us", "threat_from", "threat_to"]
NF = len(FEAT_NAMES)
HIST_NAMES = FEAT_NAMES[:8]
FI = {name: i for i, name in enumerate(FEAT_NAMES)}

HDR = struct.Struct("<IHhhhHH")  # magic, n, label, depth, ply, moveCount, flags
FORMATS = {  # magic -> (version, 特徴の数, レコードの dtype)
    0x314C4F4D: (1, 14, np.dtype([("move", "<u4"), ("value", "<i4"), ("f", "<i2", (14,))])),
    0x324C4F4D: (2, 16, np.dtype([("move", "<u4"), ("value", "<i4"), ("f", "<i2", (16,))])),
    0x334C4F4D: (3, 18, np.dtype([("move", "<u4"), ("value", "<i4"), ("f", "<i2", (18,))])),
}
assert HDR.size == 16
assert FORMATS[0x314C4F4D][2].itemsize == 36 and FORMATS[0x324C4F4D][2].itemsize == 40
assert FORMATS[0x334C4F4D][2].itemsize == 44
assert max(nf for _, nf, _ in FORMATS.values()) == len(FEAT_NAMES)
# 価値の低い敵駒の利き (ログ形式 v3 から)。v2 以前のログでは 0 として読む
# (v2 以前のエンジンの式にはこの項がないので、0 なら元の式の検算もそのまま合う)
THREAT_NAMES = ["threat_from", "threat_to"]
THREAT_VER = 3
THREAT_SCALE = 1024.0  # 正規化のスケール (値は PieceValue[pt] で、最大は竜の 1395)

FL_CUTOFF, FL_PV, FL_EXPLORE, FL_DEEP = 1, 2, 4, 8  # FL_DEEP : 深いノード用の追加の抽選で選ばれた
LOW_PLY_HISTORY_SIZE = 5
# 1..LOW_PLY_HISTORY_SIZE の最小公倍数 (Design の lowply の列で使う。SIZE=5 なら 60)
LOWPLY_LCM = functools.reduce(lambda a, b: a * b // math.gcd(a, b), range(1, LOW_PLY_HISTORY_SIZE + 1), 1)
# movepick.cpp のしきい値 (やねうら王のソースに合わせること。いまは本家 10.00beta (78a977e) と同じ値)
GOOD_QUIET_THRESHOLD = -14000  # next_move() の goodQuietThreshold
PARTIAL_SORT_COEF = -3560      # partial_insertion_sort(cur, endCur, -3560 * depth)
CHECK_SEE = -75                # 王手ボーナスの条件 pos.see_ge(m, -75) (学習用ログの check も同じ条件で記録する)

# 元の quiet 手のスコアの係数 (検算・比較用)。本家 10.00beta (78a977e) の式 (Q8 の 512 / 256 を整数に直したもの)
#   2*main + 2*pawn + ch0 + ch1 + ch2 + ch3 + ch5 + 16384*(王手 && see_ge(-75))
#   + 20*(threat_from - threat_to) + 8*lowPly/(1+ply)
#   threat_from / threat_to は「移動元 / 移動先が、動かす駒より価値の低い敵駒の利きにあれば PieceValue[pt]」
#   (v2 以前のログは threat を 0 として読むので、threat の項がなかったころの式の検算も合う)
CURRENT = {"main": 2, "pawn": 2, "ch0": 1, "ch1": 1, "ch2": 1, "ch3": 1, "ch4": 0, "ch5": 1,
           "lowply": 8, "check": 16384, "threat_from": 20, "threat_to": -20}

# ---------------------------------------------------------------------------
#  ログの読み込み
# ---------------------------------------------------------------------------

# ノードのヘッダ情報の列 (scan_headers の戻り値)
C_FILE, C_OFS, C_N, C_LABEL, C_DEPTH, C_PLY, C_MC, C_FLAGS, C_VER, C_GAME = range(10)


def _scan_one(path):
    """1ファイルのノードヘッダを走査する。戻り値: (version, [ofs, n, label, depth, ply, mc, flags] の配列)

    ヘッダの位置は前のノードの手の数で決まるので 1 つずつたどるしかないが、たどるときは手の数 (2 バイト) だけを
    読み、ヘッダの各欄はあとで numpy でまとめて取り出す。ノードの位置は 4 の倍数 (ヘッダ 16 バイト +
    手 36 / 40 / 44 バイト × n) なので、ファイルを 2 バイト・4 バイトの整数の並びとして見て取り出せる。
    """
    size = os.path.getsize(path)
    ver = 0
    if size < HDR.size:
        return ver, np.zeros((0, 7), dtype=np.int64)
    with open(path, "rb") as fp, mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        magic0 = HDR.unpack_from(mm, 0)[0]
        fmt = FORMATS.get(magic0)
        if fmt is None:
            print(f"\nwarning: {path}: 未知の形式なので無視します", file=sys.stderr)
            return ver, np.zeros((0, 7), dtype=np.int64)
        ver, rsize = fmt[0], fmt[2].itemsize
        hsize = HDR.size
        m0 = magic0 & 0xFF  # 形式の先頭 1 バイト ('M')。崩れた所で早めに止まるよう、たどりながら見る
        offs = array("q")
        append = offs.append
        pos, last = 0, size - hsize
        while pos <= last and mm[pos] == m0:
            end = pos + hsize + (mm[pos + 4] | (mm[pos + 5] << 8)) * rsize
            if end > size:  # 書き込み途中で終了したファイルの末尾
                break
            append(pos)
            pos = end
        P = np.frombuffer(offs, dtype=np.int64)
        u16 = np.frombuffer(mm, dtype="<u2", count=size // 2)
        u32 = np.frombuffer(mm, dtype="<u4", count=size // 4)
        # 形式の印 (4 バイト) がすべてのノードで正しいか。崩れていたら、そのノードから後ろは使わない
        bad = np.flatnonzero(u32[P >> 2] != magic0)
        broken = None
        if len(bad):
            broken = int(P[bad[0]])
            P = P[:bad[0]]
        elif pos <= last and HDR.unpack_from(mm, pos)[0] != magic0:
            broken = pos
        if broken is not None:
            print(f"\nwarning: {path}: offset {broken} で形式が崩れているので以降を無視します", file=sys.stderr)
        q = P >> 1  # 2 バイト単位の位置
        data = np.empty((len(P), 7), dtype=np.int64)
        data[:, 0] = P
        data[:, 1] = u16[q + 2]                    # n
        data[:, 2] = u16[q + 3].view(np.int16)     # label
        data[:, 3] = u16[q + 4].view(np.int16)     # depth
        data[:, 4] = u16[q + 5].view(np.int16)     # ply
        data[:, 5] = u16[q + 6]                    # moveCount
        data[:, 6] = u16[q + 7]                    # flags
        del u16, u32, P, q  # mmap を閉じる前に参照を消す
    return ver, data


def find_logs(specs, prefix="moveorder"):
    """コマンドラインのログの指定 (ファイル・フォルダ・ワイルドカード) をファイルのリストにする。
    prefix は、フォルダを指定したときに読むファイルの名前の先頭。
    同じファイルを重ねて指定しても1回だけ使う (2回読むと、同じノードが学習用と検証用の両方に入る)。
    ワイルドカードに一致したヘッダのキャッシュ (.idx.npz) は除く。"""
    paths, seen = [], set()
    for p in specs:
        found = sorted(glob.glob(os.path.join(p, f"{prefix}_*.bin"))) if os.path.isdir(p) else sorted(glob.glob(p))
        found = [f for f in found if not f.endswith(".idx.npz")]
        if not found:
            print(f"warning: {p} にログファイルがありません", file=sys.stderr)
        for f in found:
            key = os.path.normcase(os.path.realpath(f))
            if key not in seen:
                seen.add(key)
                paths.append(f)
    if not paths:
        sys.exit(f"error: ログ ({prefix}_*.bin) が見つかりません")
    return paths


MIN_NODES = 20  # 学習用と検証用 (analyze_lgbm.py はテスト用も) に分けるのに要るノードの数の下限


LOG_NAME = re.compile(r"_(\d+)_(\d+)_\d+\.bin$")  # <種類>_<開いた時刻 (ミリ秒)>_<プロセス ID>_<通し番号>.bin


def file_games(paths):
    """ログのファイルごとの、対局の番号 (0 から)。同じ対局を探索した別のスレッドのファイルは、同じ番号にする。

    ログはスレッドごとに 1 ファイルで、どれも次の isready (次の対局の始め) で閉じる。なので、同じプロセスのファイルのうち、
    開いた時刻 (ファイル名) から最後に書いた時刻 (更新日時) までが重なるものが、同じ対局になる。"""
    procs = {}
    for i, p in enumerate(paths):
        m = LOG_NAME.search(os.path.basename(p))
        key = (os.path.dirname(os.path.abspath(p)), m[2]) if m else i  # 名前を変えたファイルは、1 つで 1 局とみなす
        procs.setdefault(key, []).append((int(m[1]) if m else 0, os.stat(p).st_mtime_ns / 1e6, i))
    game = np.empty(len(paths), dtype=np.int64)
    n = 0
    for spans in procs.values():
        end = None
        for a, b, i in sorted(spans):
            if end is None or a >= end:
                n += 1
                end = b
            game[i] = n - 1
            end = max(end, b)
    return game


def few_games_note(n_games, n_files):
    """対局が少なくて、対局ごとに分けられないときの説明"""
    text = f"注意: ログが {n_games} 局分しかないので、対局ごとではなく、続いた記録のまとまりごとに分けます (検証の値は良めに、誤差は小さめに出ます)"
    if n_files >= 4 * MIN_GAMES:
        text += (f"\n      (ファイルは {n_files} 個あります。コピーなどでファイルの更新日時が変わると、対局を見分けられません。"
                 "元のフォルダのログを使うか、更新日時を保ってコピーしてください)")
    return text


def require_nodes(n):
    """間引いたあとのノードが少なすぎて、学習用と検証用に分けられないときは止める"""
    if n < MIN_NODES:
        sys.exit(f"error: 使えるノードが {n} 個しかありません。学習用と検証用に分けるには {MIN_NODES} 個以上必要です"
                 " (--max-moves や --min-depth などの条件を確認してください)")


def scan_headers(paths, use_cache=True):
    """全ファイルのノードヘッダだけを走査する。

    mmap で開くので、ファイルの中身(手のレコード)はメモリに読み込まない。
    走査結果は <ログファイル>.idx.npz に保存し、ファイルのサイズと更新時刻が同じなら次回はそれを使う。
    戻り値: (ノード数 x 10) の int64 配列 [file, offset, n, label, depth, ply, moveCount, flags, version, game]
    """
    games = file_games(paths)
    parts = []
    t0 = time.time()
    total = n_cached = 0
    for fi, path in enumerate(paths):
        st = os.stat(path)
        cache = path + ".idx.npz"
        ver = data = None
        if use_cache and os.path.exists(cache):
            try:
                with np.load(cache) as z:
                    if int(z["size"]) == st.st_size and int(z["mtime"]) == st.st_mtime_ns:
                        ver, data = int(z["ver"]), z["data"]
                        n_cached += 1
            except Exception:
                ver = data = None
        if data is None:
            ver, data = _scan_one(path)
            if use_cache and len(data):
                try:
                    np.savez(cache, size=st.st_size, mtime=st.st_mtime_ns, ver=ver, data=data)
                except OSError:
                    pass  # 書き込めないフォルダなら、キャッシュなしで続ける
        if len(data):
            part = np.empty((len(data), 10), dtype=np.int64)
            part[:, 0] = fi
            part[:, 1:8] = data
            part[:, 8] = ver
            part[:, 9] = games[fi]
            parts.append(part)
            total += len(data)
        print(f"\rヘッダ走査: {fi + 1}/{len(paths)} files, {total} nodes, "
              f"{time.time() - t0:.0f}s", end="", flush=True)
    print(f"  (うち {n_cached} files はキャッシュ)" if n_cached else "")
    if not parts:
        sys.exit("error: 読み込めるノードがありません。ログのパスを確認してください。")
    return np.concatenate(parts)


def load_records(paths, rows, names=None):
    """選んだノードの手のレコードだけを読み込む (特徴量は int16 のまま保持)。
    names を指定すると、その特徴量の列だけを読む (メモリの節約。Nodes にも同じ names を渡す)。
    v1 形式のログには玉との距離がないので -1 を入れる。
    v2 以前のログには価値の低い敵駒の利き (threat_from / threat_to) がないので 0 を入れる
    (その版のエンジンの式にはこの項がないので、0 にしておけば元の式の検算がそのまま合う)。"""
    total = int(rows[:, C_N].sum())
    sel = None if names is None else np.array([FI[c] for c in names], dtype=np.int64)
    ncol = NF if sel is None else len(sel)
    # 列優先 (Fortran order) で持つ : 1つの特徴量が連続して並ぶので、列単位の取り出しや変換が速い
    F = np.full((total, ncol), -1, dtype=np.int16, order="F")
    V = np.empty(total, dtype=np.int32)
    col_feat = np.arange(NF) if sel is None else sel  # F の各列が FEAT_NAMES の何番目か
    threat_cols = np.flatnonzero(np.isin(col_feat, [FI[c] for c in THREAT_NAMES]))
    p = 0
    t0 = time.time()
    order = np.lexsort((rows[:, C_OFS], rows[:, C_FILE]))
    assert np.all(order == np.arange(len(rows))), "rows は (file, offset) 順に並べておくこと"
    for fi in np.unique(rows[:, C_FILE]):
        part = rows[rows[:, C_FILE] == fi]
        with open(paths[fi], "rb") as fp, mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            _, nf, rec_t = FORMATS[HDR.unpack_from(mm, 0)[0]]
            sz = rec_t.itemsize
            if sel is not None:
                # このファイルの形式にある列だけ読む (v1 にない列は -1 のまま)
                dst = np.flatnonzero(sel < nf)
                src = sel[dst]
            buf = np.frombuffer(mm, dtype=np.uint8)
            # ノードのレコードはファイル内で連続しているので、選んだノードの分をつなげて1つのレコード配列にし、
            # まとめて列に振り分ける (ノードごとに numpy の処理をするより速い)。100万手ずつ区切る。
            ofs_l, n_l = (part[:, C_OFS] + HDR.size).tolist(), part[:, C_N].tolist()
            i = 0
            while i < len(ofs_l):
                j, m = i, 0
                while j < len(ofs_l) and (m == 0 or m + n_l[j] <= 1 << 20):
                    m += n_l[j]
                    j += 1
                pieces = [buf[o:o + n * sz] for o, n in zip(ofs_l[i:j], n_l[i:j])]
                rec = np.concatenate(pieces).view(rec_t)  # コピー (mmap は参照しない)
                del pieces
                if sel is None:
                    F[p:p + m, :nf] = rec["f"]
                else:
                    F[p:p + m, dst] = rec["f"][:, src]
                for tc in threat_cols:
                    if col_feat[tc] >= nf:  # この形式にない threat の列は 0
                        F[p:p + m, tc] = 0
                V[p:p + m] = rec["value"]
                p += m
                i = j
            del buf  # mmap を閉じる前に参照を消す
        print(f"\rレコード読み込み: {p}/{total} moves, {time.time() - t0:.0f}s", end="", flush=True)
    print()
    return F, V


class Nodes:
    """ノード(=1つのランキング問題)の集合"""

    def __init__(self, rows, F, V, names=None):
        self.rows = rows
        self.n = rows[:, C_N]
        self.label = rows[:, C_LABEL]
        self.depth = rows[:, C_DEPTH]
        self.ply = rows[:, C_PLY]
        self.flags = rows[:, C_FLAGS]
        self.starts = np.concatenate([[0], np.cumsum(self.n)[:-1]]).astype(np.int64)
        self.lab_idx = self.starts + self.label
        self.F = np.asfortranarray(F)  # int16 (手の数 x 列の数)。列優先
        self.names = list(FEAT_NAMES if names is None else names)  # F の各列の特徴量の名前
        self.fi = {c: j for j, c in enumerate(self.names)}
        self.value = V  # int32 (使い終わったら None にしてメモリを空けてよい)
        self.ply_m = np.repeat(self.ply.astype(np.int16), self.n)  # 手数は 32767 を超えない
        self._num_moves = len(F)

    def drop_move_data(self):
        """手ごとのデータ (F, value, ply_m) を捨ててメモリを空ける (ノードの情報と手の数は残る)"""
        self.F = self.value = self.ply_m = None

    def __len__(self):
        return len(self.rows)

    @property
    def num_moves(self):
        return self._num_moves

    def col(self, name):
        """特徴量1列を int64 で取り出す (int16 のまま計算するとオーバーフローするため)"""
        if name == "ptidx":
            pt = self.col("pt")
            return np.where(self.col("drop") != 0, 16 + pt, np.where(self.col("promote") != 0, 32 + pt, pt))
        return self.F[:, self.fi[name]].astype(np.int64)

    @staticmethod
    def concat_subsets(a, mask_a, b, mask_b):
        """a と b からそれぞれ mask のノードを取り出してつなげる (途中のコピーを作らない)"""
        ia = np.flatnonzero(np.repeat(mask_a, a.n))
        ib = np.flatnonzero(np.repeat(mask_b, b.n))
        assert a.names == b.names
        F = np.empty((len(ia) + len(ib), a.F.shape[1]), dtype=np.int16, order="F")
        for j in range(F.shape[1]):
            F[:len(ia), j] = a.F[:, j][ia]
            F[len(ia):, j] = b.F[:, j][ib]
        V = None if a.value is None or b.value is None else np.concatenate([a.value[ia], b.value[ib]])
        return Nodes(np.concatenate([a.rows[mask_a], b.rows[mask_b]]), F, V, a.names)


def deep_extra(rows, min_depth):
    """深いノード用の追加の抽選 (gen_logs.py の --deep-depth / --deep-rate) で選ばれたノード (FL_DEEP) を
    使うかどうか決めて、使わないノードの bool 配列を返す。

    FL_DEEP のないノードは depth によらず同じ確率で選ばれているが、FL_DEEP のノードは深いノードだけにある。
    なので混ぜると深いノードの割合が増えて偏る。ただし --min-depth が追加の抽選の depth 以上なら、
    使うノードはどれも同じ確率で選ばれているので偏らない (そのときは全部使う)。"""
    is_deep = (rows[:, C_FLAGS] & FL_DEEP) != 0
    n = int(is_deep.sum())
    if n == 0:
        return is_deep
    dmin = int(rows[is_deep, C_DEPTH].min())  # 追加の抽選をした depth の下限 (の推定)
    if min_depth >= dmin:
        print(f"深いノードの追加分 (FL_DEEP, depth >= {dmin}): {n} nodes も使います "
              f"(--min-depth {min_depth} >= {dmin} なので偏りません)")
        return np.zeros(len(rows), dtype=bool)
    print(f"深いノードの追加分 (FL_DEEP, depth >= {dmin}): {n} nodes は使いません "
          f"(depth の分布が偏るため。--min-depth {dmin} 以上なら使います)")
    return is_deep


# ---------------------------------------------------------------------------
#  学習用と検証用の分割 (対局ごと)
#
#  同じ対局のノードはよく似ているので、対局の途中で分けると、検証用の値が良めに出る。また、ノードを 1 つずつ独立と
#  みなして誤差を出すと、小さすぎる。どちらも対局を単位にする。
# ---------------------------------------------------------------------------

MIN_GAMES = 10  # 対局がこれより少なければ、続いたノードのまとまりを単位にする


def game_units(rows):
    """分割と誤差の単位の番号 (ノードごと) と、それが対局かどうか。"""
    games = rows[:, C_GAME]
    if len(np.unique(games)) >= MIN_GAMES:
        return games, True
    n = len(rows)
    size = int(min(1000, max(50, n // 300)))  # ブロックが少ないと分割の比率がぶれるので、300個以上にする
    return np.arange(n) // size, False


def split_by_game(rows, ratios, seed):
    """ノードを対局ごとに分ける。ratios は 2 番目以降の組のノードの割合 (例: (0.2,) なら学習用 8 割と検証用 2 割)。
    戻り値: (組ごとの bool 配列のリスト (はじめが学習用), ノードごとの単位の番号, 単位が対局か)。

    対局の順番は seed とログの一覧だけで決めるので、depth の範囲などの条件を変えても、ほぼ同じ対局が検証用になる。"""
    unit, is_game = game_units(rows)
    ids, inv, cnt = np.unique(unit, return_inverse=True, return_counts=True)
    order = np.argsort(np.random.default_rng([seed, 1]).random(int(ids.max()) + 1)[ids], kind="stable")
    group = np.zeros(len(ids), dtype=np.int64)
    pos = 0
    for k, ratio in enumerate(ratios, 1):
        left = len(ids) - pos - 2 * (len(ratios) - k) - 2  # 残りの組 (と学習用) にも 2 つずつは残す
        want, got, took = ratio * len(rows), 0, 0
        while took < max(left, 1) and (took < 2 or got < want) and pos < len(ids) - 1:
            group[order[pos]] = k
            got += int(cnt[order[pos]])
            pos += 1
            took += 1
    g = group[inv]
    masks = [g == k for k in range(len(ratios) + 1)]
    if min(int(m.sum()) for m in masks) == 0:
        sys.exit("error: ノードが少なすぎて、学習用と検証用に分けられません。ログを増やしてください")
    if not is_game:
        print(few_games_note(len(np.unique(rows[:, C_GAME])), len(np.unique(rows[:, C_FILE]))))
    return masks, unit, is_game


def thin_nodes(rows, idx, max_moves, seed):
    """手の数が上限を超えるなら、ノード単位で一様にランダムに選ぶ。idx は使うノードの番号。"""
    total = int(rows[idx, C_N].sum())
    if total <= max_moves:
        return idx
    perm = np.random.default_rng(seed).permutation(idx)
    keep = np.cumsum(rows[perm, C_N]) <= max_moves
    idx = np.sort(perm[keep])
    print(f"間引き: 条件に合う {total} moves から {int(rows[idx, C_N].sum())} moves ({len(idx)} nodes) をランダムに選びました")
    return idx


def load_nodes(paths, rows, names=None):
    """選んだノードを読み込んで Nodes にする。"""
    return Nodes(rows, *load_records(paths, rows, names), names)


# ---------------------------------------------------------------------------
#  そのほか
# ---------------------------------------------------------------------------

def check_output(path):
    """結果を書く場所を、長い計算の前に確かめる。"""
    if not path:
        return
    new = not os.path.exists(path)
    try:
        with open(path, "a", encoding="utf-8"):
            pass
    except OSError as e:
        sys.exit(f"error: {path} に書けません: {e.strerror}")
    if new:
        os.unlink(path)


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(json_clean(obj), fp, ensure_ascii=False, indent=2, allow_nan=False)


def trunc_div(a, b):
    """C++ の整数除算 (0方向への切り捨て)"""
    q = np.abs(a) // np.abs(b)
    return np.where((a < 0) ^ (b < 0), -q, q)


def current_score(d):
    """元の式のスコアを再現する (ログの value との検算用)"""
    v = np.zeros(d.num_moves, dtype=np.int32)  # 値は ±30万程度なので int32 で足りる
    step = 1 << 21  # 一時配列が大きくならないよう、200万手ずつ計算する
    for a in range(0, d.num_moves, step):
        b = min(a + step, d.num_moves)
        acc = v[a:b]
        for k, c in CURRENT.items():  # (CURRENT を書き換えても、係数 0 以外の項は全部入る)
            if k == "lowply" or c == 0:
                continue
            acc += np.int32(c) * d.F[a:b, d.fi[k]].astype(np.int32)
        ply = d.ply_m[a:b]
        lp = trunc_div(np.int32(CURRENT["lowply"]) * d.F[a:b, d.fi["lowply"]].astype(np.int32), 1 + ply)
        acc += np.where(ply < LOW_PLY_HISTORY_SIZE, lp, 0).astype(np.int32)
    return v
