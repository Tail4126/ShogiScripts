#!/usr/bin/env python3
"""
USI エンジン同士の対局 (自己対局) を行い、勝率・Elo・SPRT を出す。

  - 開始局面ファイル (--openings) の各局面を、先後を入れ替えて2局ずつ指す (ペアで評価するので偏りが出にくい)
  - 複数の対局を並列に実行できる (--concurrency)
  - 持ち時間 : --nodes (ノード数固定) / --byoyomi / --time + --byoyomi / --time + --inc
  - 終局判定 (cshogi を使用):
      投了, 詰み, 反則手, 入玉宣言 (bestmove win。条件を満たさなければ反則負け),
      千日手 (同一局面4回。連続王手の千日手は王手をかけ続けた側の負け), 最大手数, 時間切れ
      最大手数 (--max-plies) は、エンジンにも MaxMovesToDraw で伝える (そのオプションがあり、--option で指定していないとき)
  - 結果 : エンジン1から見た勝敗・先後別の成績・Elo と 95% 信頼区間・LOS・SPRT (任意)
  - 棋譜 : floodgate と同じ形の CSA で1局1ファイル (--kifu-dir。指した側の評価値は「'** 評価値 読み筋」(先手から見た値)、
          詰みは floodgate と同じく %TORYO)
  - 1局終わるごとの行に、残り時間と終了予定時刻の目安を出す (全スレッドが1局ずつ終えてから。
    SPRT で打ち切ったときは、それより早く終わる)

同じ棋譜になった対局
  --nodes で Threads=1 なら、エンジンは同じ局面でいつも同じ手を指すので、開始局面が足りないと同じ対局の繰り返しになる。
  数えると、信頼区間や SPRT が実際より確かに見えてしまうので、同じ棋譜 (エンジン1の先後も同じもの) は2局目から集計に入れない。
  同じ棋譜が続いたら、そこで止める。

中断と再開
  結果のファイル (--json。省略すると --kifu-dir の中の match.json) に、数秒ごとに途中の結果を保存する。同じコマンドで
  もう一度実行すると、残りの対局だけを指して、前の分と合わせて集計する。--games を増やせば、続きを指せる。
  エンジン・評価関数・思考量・開始局面などが前回と違うときは、違う条件の対局が混ざらないように止める。
  最初からやり直すときは --restart (前の結果と、その棋譜を消す)。Ctrl+C を押すと、指している対局は捨てて、すぐに止まる。

必要なもの: Python 3.15 (3.10 以降なら動く), cshogi, numpy。共通の部品のフォルダ psvlib を、同じフォルダに置いて使う
"""

import argparse
import datetime
import hashlib
import json
import logging
import math
import queue
import random
import sys
import threading
import time
import traceback
from pathlib import Path

from psvlib import kifu_formats as kf
from psvlib.psv_common import CtrlC, fmt_clock, fmt_dur, json_clean, save_json
from psvlib.usi_engine import READY_TIMEOUT, EngineError, EngineTimeout, UsiEngine, check_engine, parse_options

try:
    import cshogi
except ImportError:  # main で知らせる
    cshogi = None

BLACK, WHITE = 0, 1  # cshogi の番号と同じ


# ---------------------------------------------------------------------------
#  エンジン
# ---------------------------------------------------------------------------

GO_GRACE = 30.0  # 持ち時間を使い切ってから、応答しなくなったとみなすまでの秒数
MATE_SCORE = 100000  # 評価値による判定 (--adj-score) で使う、詰みの値

ALL_ENGINES = set()
ALL_ENGINES_LOCK = threading.Lock()
INTERRUPTED = threading.Event()  # Ctrl+C で中断した (そのとき指していた対局は集計しない。エンジンも再起動しない)


class EngineSpec:
    """--engine1 / --engine2 の指定。"""

    def __init__(self, path, options, cwd, name):
        self.path = Path(path).resolve()
        if not self.path.is_file():
            raise SystemExit(f"エンジンが見つかりません: {path}")
        self.cwd = Path(cwd).resolve() if cwd else self.path.parent
        if not self.cwd.is_dir():
            raise SystemExit(f"エンジンを起動するフォルダがありません: {cwd}")
        self.options = parse_options(options)
        self.name = name

    def prepare(self, max_plies):
        """--option の名前を確かめ、最大手数を伝えるオプションを足す。"""
        names = check_engine(self.path, self.cwd, self.options)
        if "MaxMovesToDraw" in names and "maxmovestodraw" not in {k.lower() for k in self.options}:
            self.options["MaxMovesToDraw"] = str(max_plies)

    def settings(self):
        """再開のときに、前回と同じエンジンかを確かめるための記録。実行ファイルと評価関数は、大きさと日時で見分ける。"""
        opts = {k.lower(): v for k, v in self.options.items()}
        files = [self.path]
        for base in (self.cwd, self.path.parent):
            if (folder := base / opts.get("evaldir", "eval")).is_dir():
                files += sorted(f for f in folder.iterdir() if f.is_file())
                break
        return {"path": str(self.path), "cwd": str(self.cwd), "options": [f"{k}={v}" for k, v in self.options.items()],
                "files": [f"{f.name} ({f.stat().st_size:,} バイト, {datetime.datetime.fromtimestamp(int(f.stat().st_mtime))})"
                          for f in files]}


class Engine:
    """対局に使うエンジン。止まったら起動し直せる。"""

    def __init__(self, spec):
        self.spec = spec
        self.usi = None
        self.start()
        self.name = spec.name or self.usi.id_name or spec.path.name

    def start(self):
        # 起動と ALL_ENGINES への登録は、中断の処理 (interrupt) と同じロックの中で行う
        # (中断のあとに起動したり、起動したのに中断の処理で止められなかったりしないように)
        with ALL_ENGINES_LOCK:
            if INTERRUPTED.is_set():
                raise EngineError("中断したので起動しません")
            self.usi = UsiEngine(self.spec.path, self.spec.cwd, list(self.spec.options.items()),
                                 self.spec.name or self.spec.path.name, timeout=GO_GRACE, prefer_exact=True)
            ALL_ENGINES.add(self)

    def isready(self):
        self.usi.send("isready")
        self.usi.wait_for("readyok", READY_TIMEOUT)

    def new_game(self):
        self.isready()
        self.usi.send("usinewgame")

    def go(self, position, go_args, extra_wait):
        """(bestmove, 評価値 (cp。詰みは ±MATE_SCORE。なければ None), 経過時間 (ms),
        (棋譜用の評価値 (USI の「cp 12」「mate 5」など), 読み筋 (bestmove から)))"""
        r = self.usi.go(f"position {position}", go_args, extra_wait)
        ms = int(r.elapsed * 1000)
        if r.score is None:
            return r.bestmove, None, ms, (None, [])
        if r.score.kind == "mate":
            value = -MATE_SCORE if r.score.raw.startswith("-") else MATE_SCORE
        else:
            value = int(r.score.raw)
        toks = r.line.split()
        return r.bestmove, value, ms, (str(r.score), toks[toks.index("pv") + 1:] if "pv" in toks else [])

    def gameover(self, result):
        try:
            self.usi.send(f"gameover {result}")
        except EngineError:
            pass

    def quit(self, force=False):
        with ALL_ENGINES_LOCK:
            ALL_ENGINES.discard(self)
        self.usi.quit(force)

    def restart(self):
        self.quit(force=True)
        self.start()


def interrupt():
    """指している対局をやめて、すべてのエンジンを止める。"""
    with ALL_ENGINES_LOCK:
        INTERRUPTED.set()
        for e in ALL_ENGINES:
            try:
                e.usi.proc.kill()
            except OSError:
                pass


# ---------------------------------------------------------------------------
#  開始局面
# ---------------------------------------------------------------------------

SFEN_TERMINAL = ("resign", "win", "draw", "rep_draw", "timeout")


def parse_opening(line):
    """'startpos moves ...' / 'sfen ... moves ...' を (初期局面の sfen, 指し手リスト) にする"""
    line = line.strip()
    if line.startswith("position "):
        line = line[len("position "):]
    moves = []
    if " moves " in line:
        line, mv = line.split(" moves ", 1)
        moves = mv.split()
        while moves and moves[-1] in SFEN_TERMINAL:  # ShogiGUI の sfen は最後に「resign」などを付ける
            moves.pop()
    elif line.endswith(" moves"):
        line = line[:-len(" moves")]
    line = line.strip()
    if line == "startpos":
        sfen = cshogi.STARTING_SFEN
    elif line.startswith("sfen "):
        sfen = line[len("sfen "):].strip()
    else:
        sfen = line  # sfen 文字列だけの行
    return sfen, moves


def start_plies(sfen):
    """開始局面までに指した手数 (sfen の最後の欄 - 1)"""
    toks = sfen.split()
    return max(0, int(toks[3]) - 1) if len(toks) >= 4 and toks[3].isdigit() else 0


def load_openings(path, shuffle, seed):
    if not path:
        return [(cshogi.STARTING_SFEN, [])]
    try:
        with open(path, encoding="utf-8-sig") as fp:
            ops = [parse_opening(ln) for ln in fp if ln.strip() and not ln.lstrip().startswith("#")]
    except (OSError, UnicodeDecodeError) as e:
        raise SystemExit(f"開始局面ファイルを読めません: {e}") from None
    # 合法か確かめる
    good = []
    for sfen, moves in ops:
        try:
            b = cshogi.Board(sfen=sfen)
        except Exception:  # 読めない sfen (cshogi は RuntimeError を出す)
            continue
        ok = True
        for u in moves:
            m = b.move_from_usi(u)
            if not m or not b.is_legal(m):
                ok = False
                break
            b.push(m)
        if ok and not b.is_game_over():
            good.append((sfen, moves))
    if len(good) < len(ops):
        print(f"注意: 開始局面 {len(ops) - len(good)} 個は不正なので除外しました", file=sys.stderr)
    if not good:
        raise SystemExit("使える開始局面がありません")
    if shuffle:
        random.Random(seed).shuffle(good)
    return good


# ---------------------------------------------------------------------------
#  1局
# ---------------------------------------------------------------------------

class Clock:
    def __init__(self, args):
        self.nodes = args.nodes
        self.time = args.time
        self.byoyomi = args.byoyomi
        self.inc = args.inc
        self.margin = args.time_margin
        self.rest = [args.time, args.time]

    def go_args(self):
        if self.nodes:
            return f"nodes {self.nodes}"
        s = f"btime {self.rest[0]} wtime {self.rest[1]}"
        if self.inc:
            return s + f" binc {self.inc} winc {self.inc}"
        return s + f" byoyomi {self.byoyomi}"

    def extra_wait(self, color):
        """この手に使ってよい秒数 (これに GO_GRACE を足した時間たっても返事がなければ、応答しなくなったとみなす)"""
        if self.nodes:
            return 3600 - GO_GRACE
        return (self.rest[color] + self.byoyomi + self.inc + self.margin) / 1000

    def consume(self, color, elapsed):
        """時間を減らす。時間切れなら False"""
        if self.nodes:
            return True
        allowed = self.rest[color] + self.byoyomi + self.inc + self.margin
        if elapsed > allowed:
            return False
        if self.inc:
            self.rest[color] = max(0, self.rest[color] + self.inc - elapsed)
        else:
            self.rest[color] = max(0, self.rest[color] - elapsed)
        return True


def adjudicate(scores, args):
    """両エンジンの評価値が一致して大差なら勝ち (手番側から見た評価値の列)。勝つ側の色を返す"""
    n = args.adj_moves
    if not args.adj_score or len(scores) < 2 * n:
        return None
    recent = scores[-2 * n:]
    if any(s is None for _, s in recent):
        return None
    # 先手から見た評価値に直す
    sb = [s if c == BLACK else -s for c, s in recent]
    if all(s >= args.adj_score for s in sb):
        return BLACK
    if all(s <= -args.adj_score for s in sb):
        return WHITE
    return None


class RepetitionChecker:
    """千日手の判定 : 同一局面 (手番・持ち駒込み) が4回目かと、連続王手か"""

    def __init__(self, board):
        self.seen = {board.zobrist_hash(): [0]}  # 局面のハッシュ → 出現した手数のリスト
        self.gave_check = []  # 各手が王手だったか

    def push(self, board):
        """1手指した後の局面を足す。4回目なら (勝者, 理由)、そうでなければ None"""
        self.gave_check.append(board.is_check())
        ply = len(self.gave_check)
        occ = self.seen.setdefault(board.zobrist_hash(), [])
        occ.append(ply)
        if len(occ) < 4:
            return None
        # 最初に現れた局面から今までの手のうち、片方の手番の手だけがすべて王手なら連続王手
        mover = 1 - board.turn  # 最後の手を指した側
        last, other = (all(self.gave_check[i] for i in range(ply - 1 - k, occ[0] - 1, -2)) for k in (0, 1))
        if last != other:
            return (1 - mover if last else mover), "連続王手の千日手"
        return None, "千日手"


def play_game(eng_black, eng_white, opening, args):
    """1局指す。戻り値: dict(winner=BLACK/WHITE/None, reason=..., record=[(指し手, usi, ms, 評価値, (USI の評価値, 読み筋))], ...)"""
    sfen, op_moves = opening
    board = cshogi.Board(sfen=sfen)
    for u in op_moves:
        board.push_usi(u)
    position = "startpos" if sfen == cshogi.STARTING_SFEN else f"sfen {sfen}"
    first = board.sfen().rsplit(" ", 1)[0]  # 指し始めの局面 (同じ棋譜かどうかの判定用)
    usi_moves = list(op_moves)
    engines = {BLACK: eng_black, WHITE: eng_white}
    clock = Clock(args)
    record = []
    scores = []  # (手番, 評価値)
    repetition = RepetitionChecker(board)
    plies = start_plies(sfen) + len(op_moves)

    for e in (eng_black, eng_white):
        e.new_game()

    start_time = datetime.datetime.now()
    while True:
        turn = board.turn
        if board.is_game_over():  # 合法手がない = 詰み
            winner, reason = 1 - turn, "詰み"
            break
        if plies >= args.max_plies:
            winner, reason = None, "最大手数"
            break
        eng = engines[turn]
        try:
            bm, score, ms, info = eng.go(position + (" moves " + " ".join(usi_moves) if usi_moves else ""),
                                         clock.go_args(), clock.extra_wait(turn))
        except EngineError as ex:
            if INTERRUPTED.is_set():  # 中断なら、この対局は集計しない
                raise
            print(f"\nerror: {ex}", file=sys.stderr)
            winner, reason = 1 - turn, "エンジン異常 (" + ("応答なし" if isinstance(ex, EngineTimeout) else "終了") + ")"
            try:
                eng.restart()
            except EngineError:
                pass  # 次の対局の isready でもう一度エラーになる
            break
        scores.append((turn, score))
        m = None
        if not clock.consume(turn, ms):
            winner, reason = 1 - turn, "時間切れ"
        elif bm == "resign":
            winner, reason = 1 - turn, "投了"
        elif bm == "win":
            winner, reason = (turn, "入玉宣言") if board.is_nyugyoku() else (1 - turn, "入玉宣言の反則")
        else:
            m = board.move_from_usi(bm)
            if not m or not board.is_legal(m):
                m = None
                winner, reason = 1 - turn, f"反則手 ({bm})"
        record.append((m, bm, ms, score, info))
        if m is None:
            break
        board.push(m)
        usi_moves.append(bm)
        plies += 1
        if (end := repetition.push(board)) is not None:
            winner, reason = end
            break
        if (w := adjudicate(scores, args)) is not None:
            winner, reason = w, "評価値による判定"
            break

    for c, e in engines.items():
        e.gameover("draw" if winner is None else ("win" if winner == c else "lose"))
    return {"winner": winner, "reason": reason, "record": record, "sfen": sfen, "op_moves": op_moves, "first": first,
            "plies": plies, "start": start_time, "end": datetime.datetime.now()}


def game_digest(game, e1_color):
    """同じ棋譜かどうかを比べる値 (エンジン1の先後・指し始めの局面・そこからの指し手)"""
    text = f"{e1_color} {game['first']} " + " ".join(u for m, u, *_ in game["record"] if m is not None)
    return hashlib.blake2b(text.encode(), digest_size=12).hexdigest()


KIFU_REASON = {"投了": "resign", "詰み": "mate", "時間切れ": "time_loss", "入玉宣言": "declaration",
               "入玉宣言の反則": "illegal", "千日手": "repetition", "連続王手の千日手": "perpetual_check",
               "最大手数": "max_moves"}


def save_kifu(path, game, names, info):
    """棋譜を floodgate と同じ形の CSA で書く (kifu_convert.py の CSA と同じ書き方)。"""
    sfen = game["sfen"] if len(game["sfen"].split()) >= 4 else game["sfen"] + " 1"
    g = kf.KGame(source=str(path), sfen=sfen)
    g.names = list(names)
    fmt = "%Y/%m/%d %H:%M:%S"
    g.headers = [(kf.CSA_TO_KIF.get(k, "$" + k), v) for k, v in info.items()]
    g.headers += [("開始日時", game["start"].strftime(fmt)), ("終了日時", game["end"].strftime(fmt))]
    moves = list(game["op_moves"])
    for k in range(len(moves)):
        g.times[k] = 0
        g.comments[k + 1] = ["opening"]
    for m, u, ms, _score, (usi, pv) in game["record"]:
        k = len(moves)
        g.times[k] = ms
        if usi:
            # エンジンの評価値は手番側から見た値。CSA には floodgate と同じく先手から見た値で書く
            g.extra[k] = {"play": usi, "play_info": {"pv": pv}} if pv else {"play": usi}
        if m is not None:
            moves.append(u)
    g.moves = moves
    r, w = game["reason"], game["winner"]
    if r.startswith("反則手"):
        reason = "illegal"
    elif r in KIFU_REASON:
        reason = KIFU_REASON[r]
    else:  # 評価値による判定・エンジン異常: 中断として書き、理由と勝敗をコメントに残す
        reason = "abort"
        g.end_comments.append(f"{r}: " + ("引き分け" if w is None else f"{'先手' if w == 0 else '後手'}の勝ち"))
    kf.set_result(g, w if reason != "abort" else None, reason, draw=w is None and reason != "abort")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(kf.game_to_csa(g)) + "\n")


# ---------------------------------------------------------------------------
#  統計
# ---------------------------------------------------------------------------

def estimate_rest(durations, running, n_queued, n_workers, now):
    """残り時間の見込み (秒)。
    durations : 終わった対局にかかった時間, running : 指している対局を始めた時刻, n_queued : まだ始めていない対局の数,
    n_workers : 対局しているスレッドの数。
    1局の時間を終わった対局の平均とみなし、残りの仕事 (まだの対局 + 指している対局の残り) を
    スレッドで分ける。最後のほうは、指している対局のうち一番長くかかるものが終わるまで。"""
    d = sum(durations) / len(durations)
    rest_run = [max(d - (now - t), 0.0) for t in running]
    work = n_queued * d + sum(rest_run)
    return max(work / max(n_workers, 1), max(rest_run, default=0.0))


def score_to_elo(s):
    s = min(max(s, 1e-6), 1 - 1e-6)
    return -400.0 * math.log10(1.0 / s - 1.0)


def elo_to_score(e):
    return 1.0 / (1.0 + 10 ** (-e / 400.0))


def phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


class Stats:
    """エンジン1から見た成績。ペア(同じ開始局面で先後を入れ替えた2局)単位でも集計する。"""

    def __init__(self, sprt):
        self.w = self.d = self.l = 0
        self.by_color = {BLACK: [0, 0, 0], WHITE: [0, 0, 0]}  # W D L
        self.pairs = {}
        self.reasons = {}
        self.sprt = sprt

    def add(self, pair_id, e1_color, result, reason):
        """result はエンジン1から見た "win" / "draw" / "lose" """
        i = ("win", "draw", "lose").index(result)
        self.w, self.d, self.l = self.w + (i == 0), self.d + (i == 1), self.l + (i == 2)
        self.by_color[e1_color][i] += 1
        self.pairs.setdefault(pair_id, []).append((1.0, 0.5, 0.0)[i])
        key = reason.split(" (")[0]
        self.reasons[key] = self.reasons.get(key, 0) + 1

    @property
    def n(self):
        return self.w + self.d + self.l

    def summary(self):
        """(勝率, Elo, Elo の 95% 区間の半幅, LOS, LLR)"""
        n = self.n
        if n == 0:
            return None
        s = (self.w + 0.5 * self.d) / n
        # 誤差 : 両方終わったペアが5組以上あればペア単位 (pentanomial)、なければ1局単位 (trinomial)
        full = [sum(v) / 2 for v in self.pairs.values() if len(v) == 2]
        if len(full) >= 5:
            mu = sum(full) / len(full)
            v = sum((x - mu) ** 2 for x in full) / (len(full) - 1)
            N, m_llr = len(full), mu
            # ペアの平均 (2局分) の分散が v なので、1局あたりの分散は 2v。全 n 局の平均の標準誤差は sqrt(2v/n)
            se = math.sqrt(2 * v / n) if v > 0 else 0.0
        else:
            res = [1.0] * self.w + [0.5] * self.d + [0.0] * self.l
            v = sum((x - s) ** 2 for x in res) / max(n - 1, 1)
            N, m_llr = n, s
            se = math.sqrt(v / n) if v > 0 else 0.0
        m = s
        elo = score_to_elo(m)
        if se > 0:
            lo, hi = score_to_elo(m - 1.96 * se), score_to_elo(m + 1.96 * se)
            err = (hi - lo) / 2
            los = phi((m - 0.5) / se)
        else:
            err, los = float("inf"), float("nan")
        llr = None
        if self.sprt and v > 0:
            s0, s1 = elo_to_score(self.sprt[0]), elo_to_score(self.sprt[1])
            llr = N * (s1 - s0) * (2 * m_llr - s0 - s1) / (2 * v)
        return s, elo, err, los, llr


# ---------------------------------------------------------------------------
#  結果 (集計・表示・保存)
# ---------------------------------------------------------------------------

RESULT_VERSION = 2
MAX_REPEATS = 20  # 同じ棋譜がこれだけ続いたら止める
MAX_ERRORS = 3  # 対局を始められないことがこれだけ続いたら止める
SAVE_SEC = 5.0  # 途中の結果を保存する間隔
SETTING_NAMES = {"engine1": "エンジン1", "engine2": "エンジン2", "openings": "開始局面ファイル", "shuffle": "開始局面のシャッフル",
                 "seed": "--seed", "nodes": "--nodes", "time": "--time", "byoyomi": "--byoyomi", "inc": "--inc",
                 "time_margin": "--time-margin", "max_plies": "--max-plies", "adj_score": "--adj-score",
                 "adj_moves": "--adj-moves"}
VERDICT = {"H1": "H1 採択 (エンジン1 が強い)", "H0": "H0 採択 (elo1 ほどの改善はない)"}


def match_settings(args, specs):
    """再開のときに前回と比べる、対局の条件。"""
    openings = None
    if args.openings:
        data = Path(args.openings).read_bytes()
        openings = {"name": Path(args.openings).name, "size": len(data), "hash": hashlib.blake2b(data, digest_size=12).hexdigest()}
    return {"engine1": specs[0].settings(), "engine2": specs[1].settings(), "openings": openings,
            "shuffle": not args.no_shuffle, "seed": args.seed,
            **{k: getattr(args, k) for k in ("nodes", "time", "byoyomi", "inc", "time_margin", "max_plies", "adj_score",
                                             "adj_moves")}}


def changed_settings(old, new):
    """前回と違う条件の説明 (なければ空)。"""
    lines = []
    for k, name in SETTING_NAMES.items():
        a, b = old.get(k), new[k]
        if a == b:
            continue
        if isinstance(a, dict) and isinstance(b, dict):  # エンジンと開始局面は、違う所だけを表示する
            for part in b:
                x, y = a.get(part), b[part]
                if x != y:
                    if isinstance(x, list) and isinstance(y, list):
                        x, y = ([v for v in x if v not in y] or "なし"), ([v for v in y if v not in x] or "なし")
                    lines.append(f"  {name}: 前回 {x}\n    → 今回 {y}")
        else:
            lines.append(f"  {name}: 前回 {a} → 今回 {b}")
    return "\n".join(lines)


class Match:
    """すべての対局の結果。lock を持って使う (各スレッドが結果を足し、集計し、表示する)。"""

    def __init__(self, args, settings, json_path, names):
        self.args = args
        self.settings = settings
        self.json_path = json_path
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.total = 2 * ((args.games + 1) // 2)
        self.stats = Stats(args.sprt_bounds)
        self.llr_lo = math.log(args.sprt_beta / (1 - args.sprt_alpha))
        self.llr_hi = math.log((1 - args.sprt_beta) / args.sprt_alpha)
        self.names = names
        self.games = {}  # 局番号 → 結果
        self.digests = set()
        self.repeats = 0  # 続けて同じ棋譜になった数
        self.errors = 0  # 続けて対局を始められなかった数
        self.failed = None  # 続けられなくなった理由
        # SPRT で打ち切りが決まった時点の判定。打ち切りの後も、そのとき指していた対局は最後まで指して集計するので、
        # まとめの時点の LLR は判定のときと違う値になることがある (境界の内側に戻って「未決着」に見えるなど)
        self.sprt_decision = None
        self.last_save = time.monotonic()
        # 残り時間の見積もり用
        self.running = {}  # スレッド番号 → 指している対局を始めた時刻
        self.n_active = 0  # エンジンを起動して対局しているスレッドの数
        self.n_queued = 0  # まだ始めていない対局の数

    # --- 再開 -----------------------------------------------------------------

    def load(self, old):
        """前回の結果 old (JSON) の続きから始める。"""
        for e in old["games"]:
            self._add(e)
        self.names[:] = [n or o for n, o in zip(self.names, (old["engine1"], old["engine2"]))]
        if old.get("sprt") == self._sprt_setting():
            self.sprt_decision = old["sprt_decision"]

    def _sprt_setting(self):
        return [*self.args.sprt_bounds, self.args.sprt_alpha, self.args.sprt_beta] if self.args.sprt_bounds else None

    def _add(self, e):
        self.games[e["game"]] = e
        self.digests.add(e["digest"])
        if not e["repeat"]:
            self.stats.add(e["pair"], BLACK if e["engine1_color"] == "black" else WHITE, e["result_engine1"], e["reason"])

    # --- 1局ごと --------------------------------------------------------------

    def eta_text(self):
        """1局ごとの行に付ける残り時間と終了予定時刻。
        最初に終わるのは短い対局なので、全スレッドが1局ずつ終えるまでは出さない (短く見積もりすぎる)"""
        durations = [e["sec"] for e in self.games.values()]
        if len(durations) < min(max(self.n_active, 1), self.total):
            return ""
        rest = estimate_rest(durations, list(self.running.values()), 0 if self.stop.is_set() else self.n_queued,
                             self.n_active, time.monotonic())
        return f"  | 残り {fmt_dur(rest)} (終了予定 {fmt_clock(rest)})"

    def finish_game(self, entry):
        """1局の結果を足して、表示し、ときどき保存する。"""
        self.errors = 0
        entry["repeat"] = entry["digest"] in self.digests
        self._add(entry)
        self.repeats = self.repeats + 1 if entry["repeat"] else 0
        mark = {"win": "○", "lose": "●", "draw": "－"}[entry["result_engine1"]]
        side = "先" if entry["engine1_color"] == "black" else "後"
        line = f"[{len(self.games):>4}/{self.total}] {mark}{side} {entry['reason']:<10} {entry['plies']:>3}手 | "
        s, elo, err, los, llr = self.stats.summary()
        line += (f"+{self.stats.w} ={self.stats.d} -{self.stats.l}  {100 * s:5.1f}%  "
                 f"Elo {elo:+6.1f} ±{err:5.1f}  LOS {100 * los:5.1f}%")
        if llr is not None:
            line += f"  LLR {llr:+.2f} [{self.llr_lo:.2f},{self.llr_hi:.2f}]"
        if entry["repeat"]:
            line += "  (前と同じ棋譜なので数えません)"
        if llr is not None and not self.llr_lo < llr < self.llr_hi:
            if self.sprt_decision is None:
                self.sprt_decision = {"verdict": "H1" if llr >= self.llr_hi else "H0", "games": self.stats.n, "llr": llr,
                                      "w": self.stats.w, "d": self.stats.d, "l": self.stats.l}
                line += "  → SPRT 決着 (進行中の対局が終わったら停止)"
            self.stop.set()
        if self.repeats >= MAX_REPEATS and not self.stop.is_set():
            self.failed = (f"前と同じ棋譜が {self.repeats} 局続いたので止めます。--openings の開始局面を増やしてください "
                           "(--nodes で Threads=1 なら、同じ開始局面からはいつも同じ対局になります)")
            self.stop.set()
        if len(self.games) < self.total:
            line += self.eta_text()
        print(line, flush=True)
        if time.monotonic() - self.last_save >= SAVE_SEC:
            self.save(final=False)

    def game_error(self, text):
        """対局を始められなかった。続くようなら止める。"""
        self.errors += 1
        print(text, file=sys.stderr)
        if self.errors >= MAX_ERRORS and not self.stop.is_set():
            self.failed = f"対局を始められないことが {self.errors} 回続いたので止めます (上のエラーを確認してください)"
            self.stop.set()

    # --- 保存とまとめ ---------------------------------------------------------

    def to_json(self):
        st = self.stats
        s, elo, err, los, llr = st.summary() or (None,) * 5
        return json_clean({
            "version": RESULT_VERSION, "engine1": self.names[0], "engine2": self.names[1], "w": st.w, "d": st.d, "l": st.l,
            "score": s, "elo": elo, "elo_err95": err, "los": los, "llr": llr,
            "by_color": {"black": st.by_color[BLACK], "white": st.by_color[WHITE]}, "reasons": st.reasons,
            "repeated_games": len(self.games) - st.n, "sprt": self._sprt_setting(), "sprt_decision": self.sprt_decision,
            "games": [self.games[k] for k in sorted(self.games)], "settings": self.settings,
            "args": {k: v for k, v in vars(self.args).items() if k != "sprt_bounds"}})

    def save(self, final):
        """結果を保存する。対局の途中 (final でない) なら、失敗しても続ける。"""
        if self.json_path is None:
            return True
        self.last_save = time.monotonic()
        try:
            save_json(self.json_path, self.to_json())
            return True
        except OSError as e:
            print(f"{'error' if final else 'warning'}: 結果を保存できません ({self.json_path}): {e}", file=sys.stderr)
            return False

    def print_summary(self, seconds):
        st, sprt = self.stats, self.args.sprt_bounds
        print("\n" + "=" * 70)
        print(f"{self.names[0]}  vs  {self.names[1]}   ({st.n} 局" + (f", {fmt_dur(seconds)})" if seconds is not None else ")"))
        sm = st.summary()
        if sm is None:
            print("終わった対局がありません")
            return
        s, elo, err, los, llr = sm
        print(f"  {self.names[0]} から見て: +{st.w} ={st.d} -{st.l}   勝率 {100 * s:.1f}%")
        print(f"  Elo {elo:+.1f} ±{err:.1f} (95%)   LOS {100 * los:.1f}%")
        for c, label in ((BLACK, "先手"), (WHITE, "後手")):
            w, d, lose = st.by_color[c]
            print(f"  {label}番のとき: +{w} ={d} -{lose}")
        print("  終局理由: " + ", ".join(f"{k} {v}" for k, v in sorted(st.reasons.items(), key=lambda kv: -kv[1])))
        if (n := len(self.games) - st.n):
            print(f"  同じ棋譜になった {n} 局は数えていません")
        bounds = f"[{self.llr_lo:.2f}, {self.llr_hi:.2f}]"
        if self.sprt_decision:
            dcs = self.sprt_decision
            print(f"  SPRT elo0={sprt[0]:g} elo1={sprt[1]:g}: {dcs['games']} 局目で {VERDICT[dcs['verdict']]}"
                  f"  (その時点 +{dcs['w']} ={dcs['d']} -{dcs['l']}, LLR {dcs['llr']:+.2f} {bounds})")
            if llr is not None and st.n > dcs["games"]:
                print(f"    参考: 決着後に終わった {st.n - dcs['games']} 局を含めた LLR {llr:+.2f} "
                      "(判定は上の時点のものが正しい)")
        elif llr is not None:
            print(f"  SPRT elo0={sprt[0]:g} elo1={sprt[1]:g}: LLR {llr:+.2f} {bounds} → 未決着")


def open_results(args, settings, names):
    """結果のファイルと棋譜のフォルダを確かめ、前回の続きがあれば読み込む。"""
    kifu_dir = Path(args.kifu_dir) if args.kifu_dir else None
    json_path = Path(args.json) if args.json else kifu_dir / "match.json" if kifu_dir else None
    match = Match(args, settings, json_path, names)
    old = None
    if json_path is not None and json_path.exists():
        try:
            old = json.loads(json_path.read_text(encoding="utf-8"))
            numbers = [int(e["game"]) for e in old["games"]]
        except (OSError, ValueError, KeyError, TypeError):
            raise SystemExit(f"{json_path} は対局の結果のファイルではないようです。別の名前を指定してください") from None
        if args.restart:
            if kifu_dir:  # 前の対局が書いた棋譜だけを消す
                for gid in numbers:
                    (kifu_dir / kifu_name(gid)).unlink(missing_ok=True)
            old = None
        elif old.get("version") != RESULT_VERSION:
            raise SystemExit(f"{json_path} は前の版の結果なので、続きからは始められません。別の名前を指定してください "
                             "(前の結果と棋譜を消してよければ --restart)")
        else:
            if lines := changed_settings(old["settings"], settings):
                raise SystemExit(f"前回 ({json_path}) と条件が違うので止めます (違う条件の対局が混ざらないように)。\n{lines}\n"
                                 "前回と同じ条件にするか、別の --json / --kifu-dir を指定してください (前の結果と棋譜を消してよければ --restart)")
            match.load(old)
    if kifu_dir is not None:
        kifu_dir.mkdir(parents=True, exist_ok=True)
        if old is None and any(kifu_dir.glob("game*.csa")):
            raise SystemExit(f"{kifu_dir} には別の対局の棋譜があります。上書きしないように止めます。別のフォルダを指定してください")
    if not match.save(final=True):  # 書けない場所なら、対局を始める前に止める
        raise SystemExit("--json に書ける場所を指定してください")
    return match


# ---------------------------------------------------------------------------
#  対局のスレッド
# ---------------------------------------------------------------------------

def kifu_name(gid):
    return f"game{gid:05d}.csa"


def worker(wid, match, specs, jobs):
    """エンジンを2つ起動して、残っている対局を順に指す。"""
    engines = []
    try:
        for spec in specs:
            engines.append(Engine(spec))
            engines[-1].isready()  # 評価関数がないなどは、対局を始める前に分かるように
    except EngineError as ex:
        for e in engines:
            e.quit(force=True)
        if not INTERRUPTED.is_set():
            # このスレッドの分の対局は、ほかのスレッドが指す (全スレッドが失敗したら、対局なしで終わる)
            with match.lock:
                print(f"\nerror: エンジンを準備できません: {ex}", file=sys.stderr)
        return
    e1, e2 = engines
    with match.lock:
        names = match.names
        names[:] = [n or e.name for n, e in zip(names, engines)]
        if names[0] == names[1]:
            names[:] = [names[0] + " (1)", names[1] + " (2)"]
        e1.name, e2.name = names
        match.n_active += 1
    try:
        while not match.stop.is_set() and not INTERRUPTED.is_set():
            try:
                gid, pid, op, e1_color = jobs.get_nowait()
            except queue.Empty:
                break
            t0 = time.monotonic()
            with match.lock:
                match.running[wid] = t0
                match.n_queued = jobs.qsize()
            black, white = (e1, e2) if e1_color == BLACK else (e2, e1)
            try:
                g = play_game(black, white, op, match.args)
            except Exception as ex:  # isready の失敗や想定外の例外。この対局だけ飛ばして続ける
                with match.lock:
                    match.running.pop(wid, None)
                    if INTERRUPTED.is_set():
                        break
                    match.game_error(f"error: 対局 {gid} を指せなかったので飛ばします: {ex}")
                    if not isinstance(ex, EngineError):
                        traceback.print_exc()
                for e in engines:
                    try:
                        e.restart()
                    except EngineError:
                        pass
                continue
            if INTERRUPTED.is_set():
                break  # 中断した時点で指していた対局は集計しない
            entry = {"game": gid, "pair": pid, "engine1_color": "black" if e1_color == BLACK else "white",
                     "result_engine1": "draw" if g["winner"] is None else ("win" if g["winner"] == e1_color else "lose"),
                     "reason": g["reason"], "plies": g["plies"], "sec": round(time.monotonic() - t0, 3),
                     "digest": game_digest(g, e1_color)}
            if match.args.kifu_dir:
                path = Path(match.args.kifu_dir) / kifu_name(gid)
                try:
                    save_kifu(path, g, [black.name, white.name], {"EVENT": "selfplay_match", "OPENING": f"pair{pid}"})
                    entry["kifu"] = str(path)
                except Exception as ex:
                    with match.lock:
                        print(f"warning: 棋譜を保存できませんでした ({path}): {ex!r}", file=sys.stderr)
            with match.lock:
                match.running.pop(wid, None)
                match.finish_game(entry)
    finally:
        with match.lock:
            match.n_active -= 1
        for e in engines:
            e.quit(force=INTERRUPTED.is_set())


def run_workers(match, specs, jobs):
    """全部のスレッドが終わるまで待つ。Ctrl+C なら、指している対局を捨てて止まる。"""
    threads = [threading.Thread(target=worker, args=(i, match, specs, jobs), daemon=True) for i in range(match.args.concurrency)]
    with CtrlC() as ctrl_c:
        for t in threads:
            t.start()
        while any(t.is_alive() for t in threads) and ctrl_c.count < 2:
            if ctrl_c.count and not INTERRUPTED.is_set():
                print("\n中断します (指している対局は集計しません) ...", flush=True)
                match.stop.set()
                interrupt()
            for t in threads:
                t.join(timeout=0.1)
                if ctrl_c.count and not INTERRUPTED.is_set():
                    break


# ---------------------------------------------------------------------------

def parse_sprt(text):
    try:
        lo, hi = (float(x) for x in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"'elo0,elo1' の形で指定してください (例 0,10): {text!r}") from None
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise argparse.ArgumentTypeError(f"elo0 は elo1 より小さくしてください (例 0,10): {text!r}")
    return lo, hi


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine1", required=True, help="エンジン1 (成績はこちらから見た値)")
    ap.add_argument("--engine2", required=True, help="エンジン2 (比較の基準)")
    ap.add_argument("--name1", help="エンジン1の表示名 (既定: id name)")
    ap.add_argument("--name2", help="エンジン2の表示名")
    ap.add_argument("--option", action="append", default=[], help="両方に setoption する 'Name=Value' (複数可)")
    ap.add_argument("--option1", action="append", default=[], help="エンジン1だけに setoption")
    ap.add_argument("--option2", action="append", default=[], help="エンジン2だけに setoption")
    ap.add_argument("--cwd1", help="エンジン1を起動するフォルダ (既定: エンジンのあるフォルダ)")
    ap.add_argument("--cwd2", help="エンジン2を起動するフォルダ")
    ap.add_argument("--openings", help="開始局面ファイル (1行1局面。'startpos moves ...' か 'sfen ... moves ...')。"
                                       "ペアの数 (--games の半分) より多くの局面を用意する")
    ap.add_argument("--no-shuffle", action="store_true", help="開始局面をファイルの順に使う")
    ap.add_argument("--games", type=int, default=100, help="対局数 (2局で1ペア。奇数なら切り上げ)")
    ap.add_argument("--concurrency", type=int, default=1, help="同時に指す対局数")
    ap.add_argument("--nodes", type=int, default=0, help="1手のノード数 (指定すると時間は使わない)")
    ap.add_argument("--time", type=int, default=0, help="持ち時間 (ms)")
    ap.add_argument("--byoyomi", type=int, default=0, help="秒読み (ms)")
    ap.add_argument("--inc", type=int, default=0, help="1手ごとの加算 (ms。フィッシャー)")
    ap.add_argument("--time-margin", type=int, default=1000, help="時間切れとみなすまでの猶予 (ms)")
    ap.add_argument("--max-plies", type=int, default=320, help="この手数で引き分け (開始局面の手数を含む)")
    ap.add_argument("--adj-score", type=int, default=0,
                    help="両エンジンの評価値がこれ以上の大差で一致したら勝ちと判定 (0 なら無効。例 3000)")
    ap.add_argument("--adj-moves", type=int, default=4, help="--adj-score の判定に使う連続手数 (各エンジン)")
    ap.add_argument("--sprt", dest="sprt_bounds", type=parse_sprt, metavar="ELO0,ELO1",
                    help="SPRT の仮説 'elo0,elo1' (例 '0,10')。どちらかが採択されたら打ち切る")
    ap.add_argument("--sprt-alpha", type=float, default=0.05)
    ap.add_argument("--sprt-beta", type=float, default=0.05)
    ap.add_argument("--kifu-dir", help="棋譜 (CSA) を保存するフォルダ")
    ap.add_argument("--json", help="結果を保存する JSON ファイル (既定: --kifu-dir があれば、その中の match.json)。"
                                   "途中で止めても、同じコマンドで続きから指せる")
    ap.add_argument("--restart", action="store_true", help="前の結果とその棋譜を消して、最初からやり直す")
    ap.add_argument("--seed", type=int, default=0, help="開始局面のシャッフルの乱数シード")
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    if cshogi is None:
        raise SystemExit("cshogi がありません。 pip install cshogi でインストールしてください。")
    if not args.nodes and not args.time and not args.byoyomi and not args.inc:
        ap.error("--nodes か、--time / --byoyomi / --inc のどれかを指定してください")
    if args.inc and args.byoyomi:
        ap.error("--inc と --byoyomi は同時に指定できません")
    if min(args.nodes, args.time, args.byoyomi, args.inc, args.time_margin) < 0:
        ap.error("--nodes・--time・--byoyomi・--inc・--time-margin は 0 以上を指定してください")
    if min(args.games, args.concurrency, args.max_plies, args.adj_moves) < 1:
        ap.error("--games・--concurrency・--max-plies・--adj-moves は 1 以上を指定してください")
    if not (0 < args.sprt_alpha < 0.5 and 0 < args.sprt_beta < 0.5):
        ap.error("--sprt-alpha と --sprt-beta は 0 より大きく 0.5 より小さい値を指定してください")
    INTERRUPTED.clear()

    openings = load_openings(args.openings, not args.no_shuffle, args.seed)
    specs = [EngineSpec(args.engine1, [*args.option, *args.option1], args.cwd1, args.name1),
             EngineSpec(args.engine2, [*args.option, *args.option2], args.cwd2, args.name2)]
    for spec in specs:
        spec.prepare(args.max_plies)
    match = open_results(args, match_settings(args, specs), [args.name1, args.name2])

    n_pairs = match.total // 2
    jobs = queue.Queue()
    for p in range(n_pairs):  # ペアの1局目はエンジン1が先手、2局目は後手
        for i, color in enumerate((BLACK, WHITE)):
            if 2 * p + i not in match.games:
                jobs.put((2 * p + i, p, openings[p % len(openings)], color))
    if match.sprt_decision or jobs.empty():
        match.print_summary(None)
        print(f"この対局は終わっています ({match.json_path})。"
              + ("" if match.sprt_decision else "続きを指すなら --games を増やしてください。") + "最初からやり直すなら --restart")
        return 0
    if n_pairs > len(openings):
        print(f"注意: 開始局面 {len(openings)} 個に対してペアが {n_pairs} 組なので、開始局面を使い回します。"
              + ("ノード数固定で Threads=1 なら、同じ開始局面からはいつも同じ対局になります (2 局目からは数えません)"
                 if args.nodes else ""), file=sys.stderr)
    if match.games:
        print(f"再開: {match.json_path} の {len(match.games)} 局の続きから指します")
    print(f"対局: {match.total} 局 ({n_pairs} ペア), 同時 {args.concurrency} 局, "
          + (f"{args.nodes} ノード/手" if args.nodes else
             f"持ち時間 {args.time}ms + " + (f"加算 {args.inc}ms" if args.inc else f"秒読み {args.byoyomi}ms")), flush=True)
    t0 = time.monotonic()
    run_workers(match, specs, jobs)

    with match.lock:
        match.stop.set()
        saved = match.save(final=True)
        match.names[:] = [n or spec.path.name for n, spec in zip(match.names, specs)]  # 起動できなかったとき
        match.print_summary(time.monotonic() - t0)
    if match.json_path is not None and saved:
        print(f"  保存しました: {match.json_path}")
        if 0 < len(match.games) < match.total and not match.sprt_decision and not match.failed:
            print("  同じコマンドをもう一度実行すると、続きから指します")
    if match.failed:
        print(f"error: {match.failed}", file=sys.stderr)
    return 1 if match.failed or not saved or not match.games else 0


if __name__ == "__main__":
    sys.exit(main())
