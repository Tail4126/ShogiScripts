#!/usr/bin/env python3
"""将棋の盤面 (これだけを実行しても何もしない)。

yo_selfplay_psv.py が読み込む。

  Position         純 Python の盤面 (CPU の命令セットに依存する拡張モジュールを使わない)
  CshogiPosition   cshogi の盤面を、Position と同じ使い方にしたもの (約 50 倍速い)
  make_board       どちらかを作る

どちらも同じ合法手・PackedSfen・HuffmanCodedPos になる (tests/test_selfplay.py で確かめている)。
"""

from __future__ import annotations

try:  # 入っていれば使う (なくても Position は動く)
    import cshogi
    import numpy as np
except ImportError:
    cshogi = None

# ---------------------------------------------------------------------------
# 純 Python の盤面
# ---------------------------------------------------------------------------
# 駒種・駒・升の番号は やねうら王と同じ:
#   駒種 PAWN=1 LANCE=2 KNIGHT=3 SILVER=4 BISHOP=5 ROOK=6 GOLD=7 KING=8,
#        成駒 = 元の駒種 + 8 (PRO_PAWN=9 ... HORSE=13 DRAGON=14), 後手の駒 = 駒種 + 16
#   升   sq = (筋 - 1) * 9 + (段 - 1)   (1一 = 0, 1九 = 8, 9九 = 80)

BLACK, WHITE = 0, 1
PAWN, LANCE, KNIGHT, SILVER, BISHOP, ROOK, GOLD, KING = range(1, 9)
PROMOTE = 8
HORSE, DRAGON = BISHOP + PROMOTE, ROOK + PROMOTE

SFEN_PIECE = {"P": PAWN, "L": LANCE, "N": KNIGHT, "S": SILVER, "B": BISHOP, "R": ROOK, "G": GOLD, "K": KING}
PIECE_SFEN = {v: k for k, v in SFEN_PIECE.items()}
START_SFEN = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1"

_DIAG = ((-1, -1), (1, -1), (-1, 1), (1, 1))
_ORTHO = ((0, -1), (-1, 0), (1, 0), (0, 1))
_KING8 = _DIAG + _ORTHO
_GOLD6 = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (0, 1))
_SILVER5 = ((-1, -1), (0, -1), (1, -1), (-1, 1), (1, 1))
# 先手から見た方向 (筋の増減, 段の増減)。段 -1 が前。
_STEP_B = {PAWN: ((0, -1),), LANCE: (), KNIGHT: (), SILVER: _SILVER5, BISHOP: (), ROOK: (),
           GOLD: _GOLD6, KING: _KING8, PAWN + PROMOTE: _GOLD6, LANCE + PROMOTE: _GOLD6,
           KNIGHT + PROMOTE: _GOLD6, SILVER + PROMOTE: _GOLD6, HORSE: _ORTHO, DRAGON: _DIAG}
_SLIDE_B = {LANCE: ((0, -1),), BISHOP: _DIAG, ROOK: _ORTHO, HORSE: _DIAG, DRAGON: _ORTHO}
_JUMP_B = {KNIGHT: ((-1, -2), (1, -2))}


def _flip(dirs: tuple) -> tuple:
    return tuple((-df, -dr) for df, dr in dirs)


def _build_tables():
    nxt: dict[tuple[int, int], list[int]] = {}
    rays: dict[tuple[int, int], list[tuple[int, ...]]] = {}
    for d in _KING8 + ((-1, -2), (1, -2), (-1, 2), (1, 2)):
        nxt[d] = []
        rays[d] = []
        for sq in range(81):
            f, r = divmod(sq, 9)
            ray = []
            nf, nr = f + d[0], r + d[1]
            while 0 <= nf < 9 and 0 <= nr < 9:
                ray.append(nf * 9 + nr)
                nf, nr = nf + d[0], nr + d[1]
            nxt[d].append(ray[0] if ray else -1)
            rays[d].append(tuple(ray))
    step, slide, jump = {}, {}, {}
    for pt in range(1, 15):
        for c in (BLACK, WHITE):
            pc = pt | (c << 4)
            fl = (lambda x: x) if c == BLACK else _flip
            step[pc] = fl(_STEP_B.get(pt, ()))
            slide[pc] = fl(_SLIDE_B.get(pt, ()))
            jump[pc] = fl(_JUMP_B.get(pt, ()))
    return nxt, rays, step, slide, jump


_NEXT, _RAYS, _STEP, _SLIDE, _JUMP = _build_tables()
_STEP_SET = {pc: frozenset(v) for pc, v in _STEP.items()}
_SLIDE_SET = {pc: frozenset(v) for pc, v in _SLIDE.items()}

# 着手の内部表現: (from, to, promote, drop_piece_type)  駒打ちは from = -1
Move = tuple[int, int, bool, int]


def sq_to_usi(sq: int) -> str:
    return f"{sq // 9 + 1}{chr(ord('a') + sq % 9)}"


def usi_to_sq(f: str, r: str) -> int:
    fi, ri = ord(f) - ord("1"), ord(r) - ord("a")
    if not (0 <= fi < 9 and 0 <= ri < 9):
        raise ValueError
    return fi * 9 + ri


def move_to_usi(m: Move) -> str:
    frm, to, promote, drop = m
    if frm < 0:
        return f"{PIECE_SFEN[drop]}*{sq_to_usi(to)}"
    return sq_to_usi(frm) + sq_to_usi(to) + ("+" if promote else "")


def move_from_usi(s: str) -> Move | None:
    try:
        if len(s) == 4 and s[1] == "*":
            pt = SFEN_PIECE.get(s[0])
            if pt is None or pt == KING:
                return None
            return (-1, usi_to_sq(s[2], s[3]), False, pt)
        if len(s) in (4, 5) and (len(s) == 4 or s[4] == "+"):
            return (usi_to_sq(s[0], s[1]), usi_to_sq(s[2], s[3]), len(s) == 5, 0)
    except ValueError:
        return None
    return None


def move16(m: Move) -> int:
    """やねうら王の Move16 (PSV の move 欄)。"""
    frm, to, promote, drop = m
    if frm < 0:
        return to + (drop << 7) + (1 << 14)
    return to + (frm << 7) + ((1 << 15) if promote else 0)


class BitWriter:
    __slots__ = ("data", "cursor")

    def __init__(self) -> None:
        self.data = bytearray(32)
        self.cursor = 0

    def bits(self, value: int, n: int) -> None:
        for i in range(n):
            if value & (1 << i):
                self.data[self.cursor >> 3] |= 1 << (self.cursor & 7)
            self.cursor += 1


# やねうら王 extra/sfen_packer.cpp の符号表 (code, bits)
_HUFF = {0: (0x00, 1), PAWN: (0x01, 2), LANCE: (0x03, 4), KNIGHT: (0x0B, 4), SILVER: (0x07, 4),
         BISHOP: (0x1F, 6), ROOK: (0x3F, 6), GOLD: (0x0F, 5)}
_HUFF_BOX = {PAWN: (0x02, 2), LANCE: (0x09, 4), KNIGHT: (0x0D, 4), SILVER: (0x0B, 4),
             BISHOP: (0x2F, 6), ROOK: (0x3F, 6), GOLD: (0x1B, 5)}
_HAND_ORDER = (PAWN, LANCE, KNIGHT, SILVER, GOLD, BISHOP, ROOK)  # Apery の手駒順
_TOTAL = {PAWN: 18, LANCE: 4, KNIGHT: 4, SILVER: 4, BISHOP: 2, ROOK: 2, GOLD: 4}


class Position:
    """合法手生成・王手判定・千日手用キー・PackedSfen 出力ができる最小限の将棋盤。"""

    __slots__ = ("board", "hands", "turn", "ply", "king")

    def __init__(self, sfen: str = START_SFEN) -> None:
        self.set_sfen(sfen)

    # ---- SFEN ----
    def set_sfen(self, sfen: str) -> None:
        toks = sfen.split()
        if len(toks) < 3:
            raise ValueError(f"不正な sfen: {sfen!r}")
        rows = toks[0].split("/")
        if len(rows) != 9:
            raise ValueError(f"不正な sfen: {sfen!r}")
        self.board = [0] * 81
        self.king = [-1, -1]
        for r, row in enumerate(rows):
            f = 8
            promoted = False
            for ch in row:
                if ch.isdigit():
                    f -= int(ch)
                elif ch == "+":
                    promoted = True
                else:
                    pt = SFEN_PIECE.get(ch.upper())
                    if pt is None or f < 0:
                        raise ValueError(f"不正な sfen: {sfen!r}")
                    if promoted:
                        pt += PROMOTE
                    c = BLACK if ch.isupper() else WHITE
                    sq = f * 9 + r
                    self.board[sq] = pt | (c << 4)
                    if pt == KING:
                        self.king[c] = sq
                    f -= 1
                    promoted = False
            if f != -1:
                raise ValueError(f"不正な sfen: {sfen!r}")
        if toks[1] not in ("b", "w"):
            raise ValueError(f"不正な sfen: {sfen!r}")
        self.turn = BLACK if toks[1] == "b" else WHITE
        self.hands = [[0] * 8, [0] * 8]
        if toks[2] != "-":
            n = 0
            for ch in toks[2]:
                if ch.isdigit():
                    n = n * 10 + int(ch)
                    continue
                pt = SFEN_PIECE.get(ch.upper())
                if pt is None or pt == KING:
                    raise ValueError(f"不正な sfen: {sfen!r}")
                self.hands[BLACK if ch.isupper() else WHITE][pt] += n or 1
                n = 0
        self.ply = int(toks[3]) if len(toks) > 3 else 1

    def sfen(self) -> str:
        rows = []
        for r in range(9):
            row, empty = "", 0
            for f in range(8, -1, -1):
                pc = self.board[f * 9 + r]
                if not pc:
                    empty += 1
                    continue
                if empty:
                    row += str(empty)
                    empty = 0
                pt = pc & 15
                s = ("+" + PIECE_SFEN[pt - PROMOTE]) if pt > KING else PIECE_SFEN[pt]
                row += s if pc >> 4 == BLACK else s.lower()
            rows.append(row + (str(empty) if empty else ""))
        hand = ""
        for c in (BLACK, WHITE):
            for pt in (ROOK, BISHOP, GOLD, SILVER, KNIGHT, LANCE, PAWN):
                n = self.hands[c][pt]
                if n:
                    s = PIECE_SFEN[pt] if c == BLACK else PIECE_SFEN[pt].lower()
                    hand += (str(n) if n > 1 else "") + s
        return f"{'/'.join(rows)} {'bw'[self.turn]} {hand or '-'} {self.ply}"

    # ---- 利き ----
    def attacked(self, sq: int, by: int) -> bool:
        """升 sq に手番 by の駒が利いているか。"""
        if sq < 0:
            return False
        board = self.board
        for d in _KING8:
            back = (-d[0], -d[1])
            first = True
            for s in _RAYS[d][sq]:
                pc = board[s]
                if pc:
                    if pc >> 4 == by and ((first and back in _STEP_SET[pc]) or back in _SLIDE_SET[pc]):
                        return True
                    break
                first = False
        knight = KNIGHT | (by << 4)
        for df, dr in _JUMP[knight]:
            s = _NEXT[(-df, -dr)][sq]
            if s >= 0 and board[s] == knight:
                return True
        return False

    def in_check(self) -> bool:
        return self.attacked(self.king[self.turn], self.turn ^ 1)

    # ---- 指し手の実行 ----
    def do_move(self, m: Move) -> int:
        frm, to, promote, drop = m
        c = self.turn
        board = self.board
        captured = 0
        if frm < 0:
            board[to] = drop | (c << 4)
            self.hands[c][drop] -= 1
        else:
            pc = board[frm]
            captured = board[to]
            if captured:
                cpt = captured & 15
                self.hands[c][cpt - PROMOTE if cpt > KING else cpt] += 1
            board[to] = pc + PROMOTE if promote else pc
            board[frm] = 0
            if pc & 15 == KING:
                self.king[c] = to
        self.turn ^= 1
        self.ply += 1
        return captured

    def undo_move(self, m: Move, captured: int) -> None:
        frm, to, promote, drop = m
        self.turn ^= 1
        self.ply -= 1
        c = self.turn
        board = self.board
        if frm < 0:
            board[to] = 0
            self.hands[c][drop] += 1
        else:
            pc = board[to]
            board[frm] = pc - PROMOTE if promote else pc
            board[to] = captured
            if captured:
                cpt = captured & 15
                self.hands[c][cpt - PROMOTE if cpt > KING else cpt] -= 1
            if pc & 15 == KING:
                self.king[c] = frm

    # ---- 合法手 ----
    def _pseudo_moves(self):
        c = self.turn
        board = self.board
        for frm in range(81):
            pc = board[frm]
            if not pc or pc >> 4 != c:
                continue
            pt = pc & 15
            targets = []
            for d in _STEP[pc]:
                to = _NEXT[d][frm]
                if to >= 0:
                    targets.append(to)
            for d in _JUMP[pc]:
                to = _NEXT[d][frm]
                if to >= 0:
                    targets.append(to)
            for d in _SLIDE[pc]:
                for to in _RAYS[d][frm]:
                    targets.append(to)
                    if board[to]:
                        break
            for to in targets:
                t = board[to]
                if t and t >> 4 == c:
                    continue
                if pt <= ROOK:  # 成れる駒
                    r_to = to % 9 if c == BLACK else 8 - to % 9  # 手番側から見た段 (0 = 一段目)
                    r_frm = frm % 9 if c == BLACK else 8 - frm % 9
                    if r_to <= 2 or r_frm <= 2:
                        yield (frm, to, True, 0)
                    if (pt in (PAWN, LANCE) and r_to == 0) or (pt == KNIGHT and r_to <= 1):
                        continue  # 行き所のない駒
                yield (frm, to, False, 0)
        hand = self.hands[c]
        if any(hand[1:8]):
            pawn_files = set()
            if hand[PAWN]:
                own_pawn = PAWN | (c << 4)
                pawn_files = {sq // 9 for sq in range(81) if board[sq] == own_pawn}
            for pt in range(PAWN, KING):
                if not hand[pt]:
                    continue
                for to in range(81):
                    if board[to]:
                        continue
                    r = to % 9 if c == BLACK else 8 - to % 9
                    if (pt in (PAWN, LANCE) and r == 0) or (pt == KNIGHT and r <= 1):
                        continue
                    if pt == PAWN and to // 9 in pawn_files:
                        continue  # 二歩
                    yield (-1, to, False, pt)

    def _is_legal_pseudo(self, m: Move) -> bool:
        c = self.turn
        captured = self.do_move(m)
        try:
            if self.attacked(self.king[c], c ^ 1):
                return False
            if m[0] < 0 and m[3] == PAWN:
                # 打ち歩詰め: 打った歩で王手になり、相手に合法手がなければ反則
                front = _NEXT[(0, -1) if c == BLACK else (0, 1)][m[1]]
                if front >= 0 and front == self.king[c ^ 1] and not self.has_legal_move():
                    return False
            return True
        finally:
            self.undo_move(m, captured)

    def legal_moves(self) -> list[Move]:
        return [m for m in self._pseudo_moves() if self._is_legal_pseudo(m)]

    def has_legal_move(self) -> bool:
        return any(self._is_legal_pseudo(m) for m in self._pseudo_moves())

    # ---- USI 表記での操作 (CshogiPosition と共通) ----
    def piece_at(self, sq: int) -> int:
        """升 sq の駒 (駒種 | 手番 << 4、空なら 0)。cshogi と同じ番号付け。"""
        return self.board[sq]

    def legal_usi(self) -> list[str]:
        return [move_to_usi(m) for m in self.legal_moves()]

    def push_usi(self, usi: str) -> int | None:
        """合法手なら指して Move16 を返す。非合法なら盤面を変えずに None。"""
        m = move_from_usi(usi)
        if m is None or not self.is_legal(m):
            return None
        self.do_move(m)
        return move16(m)

    def is_legal(self, m: Move) -> bool:
        return m in set(self._pseudo_moves()) and self._is_legal_pseudo(m)

    # ---- その他 ----
    def king_sq(self, c: int) -> int:
        """手番 c の玉の升 (玉がなければ -1)。"""
        return self.king[c]

    def key(self) -> bytes:
        """千日手判定用の局面キー (盤面・持ち駒・手番)。"""
        return bytes(self.board) + bytes(self.hands[0]) + bytes(self.hands[1]) + bytes((self.turn,))

    def pack(self) -> bytes:
        """やねうら王 SfenPacker::pack() と同じ 32 bytes の PackedSfen。"""
        w = BitWriter()
        w.bits(self.turn, 1)
        w.bits(self.king[BLACK] if self.king[BLACK] >= 0 else 81, 7)
        w.bits(self.king[WHITE] if self.king[WHITE] >= 0 else 81, 7)
        box = dict(_TOTAL)
        for pc in self.board:
            pt = pc & 15
            if pt == KING:
                continue
            raw = pt - PROMOTE if pt > KING else pt
            code, n = _HUFF[raw]
            w.bits(code, n)
            if not pc:
                continue
            if raw != GOLD:
                w.bits(1 if pt > KING else 0, 1)
            w.bits(pc >> 4, 1)
            box[raw] -= 1
        for c in (BLACK, WHITE):
            for pt in _HAND_ORDER:
                code, n = _HUFF[pt]
                for _ in range(self.hands[c][pt]):
                    w.bits(code >> 1, n - 1)
                    if pt != GOLD:
                        w.bits(0, 1)
                    w.bits(c, 1)
                box[pt] -= self.hands[c][pt]
        for pt in _HAND_ORDER:
            code, n = _HUFF_BOX[pt]
            for _ in range(max(0, box[pt])):
                w.bits(code, n)
                if pt != GOLD:
                    w.bits(0, 1)
        if w.cursor != 256:
            raise ValueError(f"PackedSfen が 256 bit になりません ({w.cursor} bit): {self.sfen()}")
        return bytes(w.data)


# ---------------------------------------------------------------------------
# HuffmanCodedPos (cshogi / Apery の局面の形式。.pack で使う) と、cshogi の指し手
# ---------------------------------------------------------------------------

# HCP の符号表 (code, bits)。BulletOu の shogipack.rs (cshogi と同じ) に合わせる。
# 盤上の駒は 符号 → 先後 1 bit → 成り 1 bit (金は成りの bit なし)。PackedSfen とは符号も bit の順も違う。
_HCP_BOARD = {0: (0x00, 1), PAWN: (0x01, 2), LANCE: (0x03, 4), KNIGHT: (0x07, 4), SILVER: (0x0B, 4),
              BISHOP: (0x1F, 6), ROOK: (0x3F, 6), GOLD: (0x0F, 5)}
_HCP_HAND = (
    {PAWN: (0x00, 3), LANCE: (0x01, 5), KNIGHT: (0x03, 5), SILVER: (0x05, 5), GOLD: (0x07, 5),
     BISHOP: (0x1F, 7), ROOK: (0x3F, 7)},  # 先手
    {PAWN: (0x04, 3), LANCE: (0x11, 5), KNIGHT: (0x13, 5), SILVER: (0x15, 5), GOLD: (0x17, 5),
     BISHOP: (0x5F, 7), ROOK: (0x7F, 7)},  # 後手
)
_HCP_BOX = {PAWN: (0x02, 3), LANCE: (0x09, 5), KNIGHT: (0x0B, 5), SILVER: (0x0D, 5), GOLD: (0x1D, 5),
            BISHOP: (0x0F, 7), ROOK: (0x2F, 7)}


def position_hcp(pos: "Position") -> bytes:
    """純 Python の Position の HuffmanCodedPos (32 bytes)。cshogi の Board.to_hcp と同じ局面を表す。"""
    if pos.king[BLACK] < 0 or pos.king[WHITE] < 0:
        raise ValueError(f"玉のない局面は HuffmanCodedPos にできません: {pos.sfen()}")
    w = BitWriter()
    w.bits(pos.turn, 1)
    w.bits(pos.king[BLACK], 7)
    w.bits(pos.king[WHITE], 7)
    box = dict(_TOTAL)
    for pc in pos.board:
        pt = pc & 15
        if pt == KING:
            continue
        raw = pt - PROMOTE if pt > KING else pt
        code, n = _HCP_BOARD[raw]
        w.bits(code, n)
        if not pc:
            continue
        w.bits(pc >> 4, 1)
        if raw != GOLD:
            w.bits(1 if pt > KING else 0, 1)
        box[raw] -= 1
    for c in (BLACK, WHITE):
        for pt in _HAND_ORDER:
            code, n = _HCP_HAND[c][pt]
            for _ in range(pos.hands[c][pt]):
                w.bits(code, n)
            box[pt] -= pos.hands[c][pt]
    for pt in _HAND_ORDER:
        code, n = _HCP_BOX[pt]
        for _ in range(max(0, box[pt])):
            w.bits(code, n)
    if w.cursor != 256:
        raise ValueError(f"HuffmanCodedPos が 256 bit になりません ({w.cursor} bit): {pos.sfen()}")
    return bytes(w.data)


def move16_to_cshogi(m: int) -> int:
    """やねうら王の Move16 (PSV の move 欄) を cshogi の move16 にする (cshogi.move16_from_psv と同じ)。

    やねうら王: bit 0-6 = 移動先, bit 7-13 = 移動元 (駒打ちは駒種 1..7), bit 14 = 駒打ち, bit 15 = 成り
    cshogi   : bit 0-6 = 移動先, bit 7-13 = 移動元 (駒打ちは 81 + 駒種 - 1), bit 14 = 成り
    (駒種の順は どちらも 歩 香 桂 銀 角 飛 金)
    """
    to = m & 0x7F
    frm = (m >> 7) & 0x7F
    if m & 0x4000:
        return to | ((80 + frm) << 7)
    return to | (frm << 7) | (0x4000 if m & 0x8000 else 0)


# ---------------------------------------------------------------------------
# cshogi の盤面
# ---------------------------------------------------------------------------

_DROP_LETTERS = frozenset("PLNSGBR")


def cshogi_legal_usi(b, usi: str) -> int:
    """USI の指し手が cshogi の盤 b の合法手 (legal_moves = LegalAll) なら cshogi の指し手、そうでなければ 0。

    cshogi の move_from_usi / is_legal は、升の範囲・駒の有無・利き・自玉の安全・二歩・打ち歩詰め・王手の回避は
    調べるが、行き所のない駒の不成 (1 段目への歩の不成など)・行き所のない駒打ち・成れない成り (金や成駒の成り、
    敵陣に関係しない成り) は調べない。それらをここで調べる。
    legal_moves から Python の集合を作って調べるのと同じ判定を、約 1/10 の時間で行う。
    """
    n = len(usi)
    if n == 4 and usi[1] == "*":
        if usi[0] not in _DROP_LETTERS:  # 玉は打てない (cshogi に渡さない)
            return 0
    elif not (n == 4 or (n == 5 and usi[4] == "+")):
        return 0
    m = b.move_from_usi(usi)
    if not m:
        return 0
    to = m & 0x7F
    frm = (m >> 7) & 0x7F
    turn = b.turn
    rt = to % 9 if turn == 0 else 8 - to % 9  # 手番側から見た段 (0 = 敵陣の一番奥)
    if frm >= 81:  # 駒打ち (cshogi では from = 81 + 駒種 - 1)
        pt = frm - 80
        return 0 if (pt <= 2 and rt == 0) or (pt == 3 and rt <= 1) else m
    p = b.piece(frm)
    if p == 0 or (p >> 4) != turn:
        return 0
    pt = p & 15
    if m & 0x4000:  # 成り: 成れる駒 (歩〜飛) で、移動元か移動先が敵陣
        if pt > ROOK or (rt > 2 and (frm % 9 if turn == 0 else 8 - frm % 9) > 2):
            return 0
    elif (pt <= LANCE and rt == 0) or (pt == KNIGHT and rt <= 1):  # 行き所のない駒の不成
        return 0
    return m


class CshogiPosition:
    """cshogi の Board を Position と同じ使い方にする薄いラッパー。

    cshogi の is_legal は行き所のない駒の不成 (1 段目への歩の不成など) を合法と判定するため、
    指し手の合法判定は cshogi_legal_usi で行う (合法手生成 legal_moves に含まれるかと同じ結果になる)。
    """

    __slots__ = ("b", "_buf")

    def __init__(self, sfen: str = START_SFEN) -> None:
        self.b = cshogi.Board(sfen)
        self._buf = np.zeros(32, dtype=np.uint8)

    @property
    def turn(self) -> int:
        return self.b.turn

    @property
    def ply(self) -> int:
        return self.b.move_number

    def sfen(self) -> str:
        return self.b.sfen()

    def in_check(self) -> bool:
        return self.b.is_check()

    def has_legal_move(self) -> bool:
        return not self.b.is_game_over()

    def piece_at(self, sq: int) -> int:
        return self.b.piece(sq)

    def legal_usi(self) -> list[str]:
        return [cshogi.move_to_usi(m) for m in self.b.legal_moves]

    def push_usi(self, usi: str) -> int | None:
        m = cshogi_legal_usi(self.b, usi)
        if m == 0:
            return None
        mv16 = cshogi.move16_to_psv(cshogi.move16(m))
        self.b.push(m)
        return mv16

    def king_sq(self, c: int) -> int:
        sq = self.b.king_square(c)
        return sq if 0 <= sq < 81 else -1

    def key(self) -> int:
        return self.b.zobrist_hash()

    def pack(self) -> bytes:
        self.b.to_psfen(self._buf)
        return self._buf.tobytes()


Board = Position | CshogiPosition


def make_board(base: str, impl: str = "python") -> Board:
    sfen = START_SFEN if base == "startpos" else base.removeprefix("sfen ")
    return CshogiPosition(sfen) if impl == "cshogi" else Position(sfen)


def board_hcp(board: "Board") -> bytes:
    """局面の HuffmanCodedPos (32 bytes)。"""
    if isinstance(board, CshogiPosition):
        buf = np.zeros(1, dtype=cshogi.HuffmanCodedPos)
        board.b.to_hcp(buf)
        return buf.tobytes()
    return position_hcp(board)
