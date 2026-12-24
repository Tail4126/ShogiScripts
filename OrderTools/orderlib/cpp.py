"""学習結果を、追加パッチ YaneuraOu-masterX-extra の movepick_quiets.h に貼る C++ コードにする。"""

from . import blas  # noqa: F401  (numpy より先に読み込む)

import numpy as np

from .logs import THREAT_NAMES
from .model import TABLE_DOC, parse_extra

# 貼る場所の説明 (quiet 手の採点は、2026-12-24 に movepick.cpp から movepick_quiets.h の score_quiets() に移った)
PASTE_FILE = "movepick_quiets.h"
PASTE_FUNC = "score_quiets()"
PASTE_NOTE = (f"※ quiet 手の採点は {PASTE_FILE} の {PASTE_FUNC} にあります。movepick.cpp にも本家の式が残っていますが、通常の\n"
              "  ビルドでは使われないので、そちらを書き換えても何も変わりません。\n"
              "※ 本家と違う式になるので、確認用の -DQUIET_SCORE_CHECK を付けたビルドは使えなくなります (エラーで終了します)。\n"
              "※ 貼ったあとは、MOVE_ORDER_LOG ビルドで少しログを取り、--check で計算が一致するか確かめてください。")

CPP_INDEX = {
    "ptidx": "pti",
    "torank": "relative_rank(us, rank_of(to))",
    "kdist_them": "dist(to, pos.square<KING>(~us))",
    "kdist_us": "dist(to, pos.square<KING>(us))",
}

# threat_from / threat_to を使うときに pass 1 の先頭に置く定義 (元のソースの pass 1 と同じ判定)
CPP_THREAT_DEF = {
    "threat_from": ("const bool fromThreatened =",
                    "  !m.is_drop() && bool(threatByLesser[type_of(pos.piece_on(m.from_sq()))] & m.from_sq());"),
    "threat_to": ("const bool toThreatened = bool(threatByLesser[pt] & to);",),
}


# movepick_quiets.h の score_quiets() の中で使えるローカル変数での書き方
#   (pass 1 の loop の前で mainHist, pawnHist, contHist0..3,5 などが取り出してある)
CPP_LOCAL = {
    "main": "int(mainHist[m.raw()])",
    "pawn": "int(pawnHist[pc][to])",
    "ch0": "int(contHist0[pc][to])",
    "ch1": "int(contHist1[pc][to])",
    "ch2": "int(contHist2[pc][to])",
    "ch3": "int(contHist3[pc][to])",
    "ch4": "int((*continuationHistory[4])[pc][to])",  # ソース側にローカル変数がないので直接引く
    "ch5": "int(contHist5[pc][to])",
    "drop": "int(m.is_drop())",
    "promote": "int(m.is_promote())",
    "threat_from": "(fromThreatened ? PieceValue[pt] : 0)",
    "threat_to": "(toThreatened ? PieceValue[pt] : 0)",
}


def shift_indent(code, n):
    """各行の字下げを n 文字ぶん増やす (負なら減らす)。空行はそのまま"""
    return "\n".join((" " * n + x if n > 0 else x[-n:]) if x.strip() else "" for x in code.split("\n"))


def _term_cpp(c):
    """(pass 2 に置く項か, C++ の式)。pass 2 は「王手になる手」だけで計算される。"""
    ex = parse_extra(c)
    if ex is None:
        return (True, "1") if c == "check" else (False, CPP_LOCAL[c])
    kind, a, b = ex
    if kind == "checkx":
        return True, CPP_LOCAL[a]
    if kind == "near":
        return False, f"int(dist(to, pos.square<KING>({'~us' if a == 'kdist_them' else 'us'})) <= 2)"
    if kind == "prod":
        return False, f"(({CPP_LOCAL[a]} * {CPP_LOCAL[b]}) >> 14)"
    if kind == "neg":
        return False, f"std::min({CPP_LOCAL[a]}, 0)"
    if kind == "checkdepth":  # check_x_depth (pass 2 は王手の手だけなので、王手の 0/1 は掛けなくてよい)
        return True, "std::min(int(depth), 20)"
    return False, f"(({CPP_LOCAL[a]} * std::min(int(depth), 20)) >> 4)"


def emit_cpp(C, cols, denom, bias=0, tables=None):
    """score_quiets() の2段階のスコア計算に合わせたコード。戻り値: (pass 1 用, pass 2 用)

    pass 1 : history だけで決まる項。王手になる升への移動は候補として控える (元のソースと同じ)
    pass 2 : see_ge() を通った王手にだけ足す項 (王手ボーナスと、王手に関係する追加項)
    どちらも最後に v / denom + bias をするので、Python の int_score と同じ値になる。
    """
    head = "学習した係数" + (" + 事前知識テーブル" if tables else "")
    p1, p2 = [], []
    for c, k in zip(cols, C):
        if c == "lowply" or k == 0:
            continue
        in_p2, expr = _term_cpp(c)
        (p2 if in_p2 else p1).append((k, expr))
    klp = C[cols.index("lowply")] if "lowply" in cols else 0
    tail = f"v / {denom}"
    if bias:
        tail += f" {'+' if bias > 0 else '-'} {abs(bias)}"
    tab = []
    if tables:
        for t, spec in zip(tables.names, tables.specs):
            tab.append(f"MovePrior::{t.upper()}" + "".join(f"[{CPP_INDEX[name]}]" for name, _ in spec))

    def assign(ind):
        if not tab:
            return [f"{ind}m.value = {tail};"]
        out = [f"{ind}const int pti = MovePrior::pt_index(m.is_drop(), m.is_promote(), pt);", f"{ind}m.value = {tail}"]
        out += [f"{ind}        + {x}" for x in tab]
        out[-1] += ";"
        return out

    def lowply(ind):
        return [f"{ind}if (useLowPly)", f"{ind}    v += {klp} * lowPlyHist[m.raw()] / lowPlyDiv;", ""] if klp else []

    # ---- pass 1 ----
    a = [f"            // {head} (fit_move_order.py で生成) : pass 1"]
    for c in THREAT_NAMES:  # 価値の低い敵駒の利き (係数が 0 でなければ、使う前に判定する)
        if c in cols and C[cols.index(c)] != 0:
            a += [f"            {x}" for x in CPP_THREAT_DEF[c]]
    if p1:
        for n, (k, expr) in enumerate(p1):
            a.append(f"            {'int v = ' if n == 0 else '      + '}{k:>6} * {expr}")
        a[-1] += ";"
    else:
        a.append("            int v = 0;")
    a += ["",
          "            // 王手になる升への移動なら、あとでsee_ge()を調べる。",
          "            if (pos.check_squares(pt) & to)",
          "            {",
          "                checkIndex[checkCount] = u16(&m - first);",
          "                checkRaw[checkCount]   = v;",
          "                ++checkCount;",
          "            }",
          ""]
    a += lowply("            ")
    a += assign("            ")

    # ---- pass 2 ----
    b = [f"                // {head} (fit_move_order.py で生成) : pass 2"]
    need = any("pc" in e or "to" in e for _, e in p2) or bool(tab)
    if need:
        b += ["                const Square    to = m.to_sq();",
              "                const Piece     pc = pos.moved_piece(m);"]
    if tab:
        b.append("                const PieceType pt = type_of(pc);")
    b.append("                int v = checkRaw[i]")
    for k, expr in p2:
        b.append(f"                      + {k:>6} * {expr}" if expr != "1" else f"                      + {k:>6}")
    b[-1] += ";"
    b += lowply("                ")
    b += assign("                ")
    while b and b[-1] == "":
        b.pop()
    return shift_indent("\n".join(a), -4), shift_indent("\n".join(b), -4)  # score_quiets() の字下げに合わせる


def _c_array(a):
    if a.ndim == 1:
        return "{" + ",".join(str(int(x)) for x in a) + "}"
    return "{" + ",".join(_c_array(x) for x in a) + "}"


def emit_header(tables, tint, cmdline):
    lines = [
        "// 自動生成ファイル (fit_move_order.py で生成。手で編集しない)",
        f"//   {cmdline}",
        "//",
        "// 指し手オーダリング用の静的な事前知識テーブル。値は quiet 手の m.value と同じ単位。",
        "#ifndef MOVEPICK_PRIOR_H_INCLUDED",
        "#define MOVEPICK_PRIOR_H_INCLUDED",
        "",
        "#include <cstdint>",
        "",
        "namespace YaneuraOu {",
        "namespace MovePrior {",
        "",
        "// 駒の区分: 盤上の移動 = pt (移動後の駒種), 駒打ち = 16 + pt, 成る手 = 32 + pt (成った後の駒種)",
        "constexpr int pt_index(bool drop, bool promote, int pt) {",
        "    return drop ? 16 + pt : promote ? 32 + pt : pt;",
        "}",
        "",
    ]
    for t, shape, off, size in zip(tables.names, tables.shapes, tables.offsets, tables.sizes):
        vals = tint[off:off + size].reshape(shape)
        ctype = "int16_t" if np.abs(vals).max() <= 32767 else "int32_t"
        dims = "".join(f"[{s}]" for s in shape)
        lines.append(f"// {TABLE_DOC[t]}")
        lines.append(f"alignas(64) constexpr {ctype} {t.upper()}{dims} = {_c_array(vals)};")
        lines.append("")
    lines += ["}  // namespace MovePrior", "}  // namespace YaneuraOu", "", "#endif"]
    return "\n".join(lines) + "\n"
