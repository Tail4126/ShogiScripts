#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
USI エンジン同士の対局 (自己対局) を行い、勝率・Elo・SPRT を出す。

  - 開始局面ファイルの各局面を、先後を入れ替えて2局ずつ指す (ペアで評価するので偏りが出にくい)
  - 複数の対局を並列に実行できる (--concurrency)
  - 持ち時間 : --nodes (ノード数固定) / --byoyomi / --time + --byoyomi / --time + --inc
  - 終局判定 (cshogi を使用):
      投了, 詰み, 反則手, 入玉宣言 (bestmove win。条件を満たさなければ反則負け),
      千日手 (同一局面4回。連続王手の千日手は王手をかけ続けた側の負け), 最大手数, 時間切れ
  - 結果 : エンジン1から見た勝敗・先後別の成績・Elo と 95% 信頼区間・LOS・SPRT (任意)
  - 棋譜 : floodgate と同じ形の CSA で1局1ファイル (--kifu-dir。kifu_convert.py の CSA の書き方を使う。
          指した側の評価値は「'** 評価値 読み筋」(先手から見た値)、詰みは floodgate と同じく %TORYO)
  - 1局終わるごとの行に、残り時間と終了予定時刻の目安を出す (全スレッドが1局ずつ終えてから。
    SPRT で打ち切ったときは、それより早く終わる)

必要なもの: Python 3.15 (3.10 以降なら動く), cshogi   (pip install cshogi)
"""

import argparse
import datetime
import json
import math
import os
import queue
import random
import subprocess
import sys
import threading
import time
import traceback

try:
    import cshogi
except ImportError:
    sys.exit("error: cshogi がありません。 pip install cshogi でインストールしてください。")


# ---------------------------------------------------------------------------
#  USI エンジン
# ---------------------------------------------------------------------------

class EngineError(Exception):
    pass


ALL_ENGINES = []
ALL_ENGINES_LOCK = threading.Lock()
INTERRUPTED = threading.Event()  # Ctrl+C で中断した (そのとき指していた対局は集計しない。エンジンも再起動しない)


class Engine:
    """USI エンジンを子プロセスで動かす。出力は別スレッドで読んでキューに貯める。"""

    def __init__(self, path, options, cwd=None, name=None):
        self.path = os.path.abspath(path)
        self.options = options
        self.cwd = cwd or os.path.dirname(self.path)
        self.name = name
        self.proc = None
        self.lines = None
        self.start()

    def who(self):
        return self.name or os.path.basename(self.path)

    def start(self):
        # 起動と ALL_ENGINES への登録は、中断の処理 (main) と同じロックの中で行う
        # (中断のあとに起動したり、起動したのに中断の処理で止められなかったりしないように)
        with ALL_ENGINES_LOCK:
            if INTERRUPTED.is_set():
                raise EngineError(f"{self.who()}: 中断したので起動しません")
            try:
                self.proc = subprocess.Popen([self.path], cwd=self.cwd, stdin=subprocess.PIPE,
                                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                             text=True, encoding="utf-8", errors="replace", bufsize=1)
            except OSError as e:
                raise EngineError(f"{self.path} ({e})")
            if self not in ALL_ENGINES:
                ALL_ENGINES.append(self)
        self.lines = queue.Queue()
        # 読み取りスレッドには、このプロセスとこのキューを渡す。self.lines を参照すると、再起動したあとに
        # 古いプロセスの EOF が新しいキューに入り、新しいエンジンが「終了しました」と誤判定される
        threading.Thread(target=self._reader, args=(self.proc, self.lines), daemon=True).start()
        self.send("usi")
        name = None
        for line in self._until("usiok", 60):
            if line.startswith("id name "):
                name = line[len("id name "):].strip()
        self.name = self.name or name or os.path.basename(self.path)
        for k, v in self.options:
            self.send(f"setoption name {k} value {v}")

    @staticmethod
    def _reader(proc, lines):
        for line in proc.stdout:
            lines.put(line.rstrip("\r\n"))
        lines.put(None)  # EOF

    def send(self, cmd):
        try:
            self.proc.stdin.write(cmd + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as e:  # ValueError : 中断の処理で stdin を閉じた
            raise EngineError(f"{self.who()}: 書き込みに失敗しました ({e})")

    def _until(self, prefix, timeout):
        """prefix で始まる行が来るまでの行を返す (その行を含む)"""
        out = []
        deadline = time.monotonic() + timeout
        while True:
            rest = deadline - time.monotonic()
            if rest <= 0:
                raise EngineError(f"{self.who()}: '{prefix}' が {timeout:.0f} 秒以内に返ってきません")
            try:
                line = self.lines.get(timeout=rest)
            except queue.Empty:
                continue
            if line is None:
                raise EngineError(f"{self.who()}: エンジンが終了しました")
            out.append(line)
            if line.startswith(prefix):
                return out

    def isready(self, timeout=300):
        self.send("isready")
        self._until("readyok", timeout)

    def go(self, position, go_args, timeout):
        """bestmove と、最後に出た評価値 (cp。詰みは ±100000) と経過時間 (ms) と、
        棋譜用の評価値 (USI の「cp 12」「mate 5」など) と読み筋 (bestmove から) を返す"""
        self.send(f"position {position}")
        t0 = time.monotonic()
        self.send(f"go {go_args}")
        lines = self._until("bestmove", timeout)
        elapsed = int((time.monotonic() - t0) * 1000)
        score = None
        exact = None  # lowerbound / upperbound の付かない最後の評価値 (あればこちらを使う)
        usi = exact_usi = None
        pv = exact_pv = []
        for line in lines:
            if line.startswith("info") and " score " in line:
                tok = line.split()
                try:
                    i = tok.index("score")
                    if tok[i + 1] == "cp":
                        v = int(tok[i + 2])
                    elif tok[i + 1] == "mate":
                        m = tok[i + 2]
                        v = -100000 if m.startswith("-") else 100000
                    else:
                        continue
                except (ValueError, IndexError):
                    continue
                score = v
                usi = f"{tok[i + 1]} {tok[i + 2]}"
                pv = tok[tok.index("pv") + 1:] if "pv" in tok else []
                if "lowerbound" not in tok and "upperbound" not in tok:
                    exact, exact_usi, exact_pv = v, usi, pv
                else:
                    usi += " lowerbound" if "lowerbound" in tok else " upperbound"
        if exact is not None:
            score, usi, pv = exact, exact_usi, exact_pv  # 評価値による判定 (--adj-score) に bound 付きの値を使わない
        tok = lines[-1].split()
        return (tok[1] if len(tok) > 1 else "resign"), score, elapsed, (usi, pv)

    def gameover(self, result):
        try:
            self.send(f"gameover {result}")
        except EngineError:
            pass

    def quit(self):
        try:
            self.send("quit")
            self.proc.wait(timeout=10)
        except Exception:
            self.kill()

    def kill(self):
        try:
            self.proc.kill()
        except Exception:
            pass
        try:  # 書けなかったコマンドが残っていると、終了時に BrokenPipeError の警告が出るので閉じておく
            self.proc.stdin.close()
        except Exception:
            pass

    def restart(self):
        self.kill()
        self.start()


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


def load_openings(path, shuffle, seed):
    if not path:
        return [(cshogi.STARTING_SFEN, [])]
    with open(path, encoding="utf-8") as fp:
        ops = [parse_opening(l) for l in fp if l.strip() and not l.lstrip().startswith("#")]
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
        sys.exit("error: 使える開始局面がありません")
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

    def timeout(self, color):
        """エンジンが応答しなくなったとみなす秒数"""
        if self.nodes:
            return 3600
        return (self.rest[color] + self.byoyomi + self.inc + self.margin) / 1000 + 30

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
    sb = [s if c == cshogi.BLACK else -s for c, s in recent]
    if all(s >= args.adj_score for s in sb):
        return cshogi.BLACK
    if all(s <= -args.adj_score for s in sb):
        return cshogi.WHITE
    return None


def play_game(eng_black, eng_white, opening, args):
    """1局指す。戻り値: dict(winner=BLACK/WHITE/None, reason=..., moves=[(move, usi, ms, score)], ...)"""
    sfen, op_moves = opening
    board = cshogi.Board(sfen=sfen)
    for u in op_moves:
        board.push_usi(u)
    start_sfen_for_engine = f"sfen {sfen}" if sfen != cshogi.STARTING_SFEN else "startpos"
    usi_moves = list(op_moves)
    engines = {cshogi.BLACK: eng_black, cshogi.WHITE: eng_white}
    clock = Clock(args)
    record = []
    scores = []  # (手番, 評価値)
    # 千日手判定用 : 局面のハッシュ → 出現した手数のリスト / 各手が王手だったか
    seen = {}
    gave_check = []
    seen.setdefault(board.zobrist_hash(), []).append(0)

    for e in (eng_black, eng_white):
        e.isready()
        e.send("usinewgame")

    winner, reason = None, None
    ply = 0
    start_time = datetime.datetime.now()
    while True:
        turn = board.turn
        if board.is_game_over():  # 合法手がない = 詰み
            winner, reason = 1 - turn, "詰み"
            break
        if len(op_moves) + ply >= args.max_plies:
            winner, reason = None, "最大手数"
            break
        eng = engines[turn]
        pos = start_sfen_for_engine + (" moves " + " ".join(usi_moves) if usi_moves else "")
        try:
            bm, score, ms, info = eng.go(pos, clock.go_args(), clock.timeout(turn))
        except EngineError as ex:
            # Windows では Ctrl+C がエンジンにも届いて、こちらが中断を受け取る前にエンジンが終了することがある。
            # 少し待って中断かどうかを見分ける (中断なら、この対局は集計しない)
            if INTERRUPTED.wait(2.0):
                raise
            winner, reason = 1 - turn, f"エンジン異常 ({ex})"
            try:
                eng.restart()
            except EngineError:
                pass  # 次の対局の isready でもう一度エラーになり、その対局も負けになる
            break
        scores.append((turn, score))
        if not clock.consume(turn, ms):
            winner, reason = 1 - turn, "時間切れ"
            record.append((None, bm, ms, score, info))
            break
        if bm == "resign":
            winner, reason = 1 - turn, "投了"
            record.append((None, bm, ms, score, info))
            break
        if bm == "win":
            ok = board.is_nyugyoku()
            winner, reason = (turn, "入玉宣言") if ok else (1 - turn, "入玉宣言の反則")
            record.append((None, bm, ms, score, info))
            break
        m = board.move_from_usi(bm)
        if not m or not board.is_legal(m):
            winner, reason = 1 - turn, f"反則手 ({bm})"
            record.append((None, bm, ms, score, info))
            break
        board.push(m)
        usi_moves.append(bm)
        record.append((m, bm, ms, score, info))
        ply += 1
        gave_check.append(board.is_check())

        # 千日手 : 同一局面 (手番・持ち駒込み) が4回目
        h = board.zobrist_hash()
        occ = seen.setdefault(h, [])
        occ.append(ply)
        if len(occ) >= 4:
            first = occ[0]
            # first 手目の局面から今までの手のうち、各手番の手がすべて王手なら連続王手
            moves_in_cycle = range(first, ply)  # gave_check[i] は (i+1) 手目の手
            mover_of = lambda i: (turn if (ply - 1 - i) % 2 == 0 else 1 - turn)  # noqa: E731
            checks = {cshogi.BLACK: True, cshogi.WHITE: True}
            for i in moves_in_cycle:
                c = mover_of(i)
                checks[c] = checks[c] and gave_check[i]
            if checks[cshogi.BLACK] and not checks[cshogi.WHITE]:
                winner, reason = cshogi.WHITE, "連続王手の千日手"
            elif checks[cshogi.WHITE] and not checks[cshogi.BLACK]:
                winner, reason = cshogi.BLACK, "連続王手の千日手"
            else:
                winner, reason = None, "千日手"
            break

        w = adjudicate(scores, args)
        if w is not None:
            winner, reason = w, "評価値による判定"
            break

    for c, e in engines.items():
        e.gameover("draw" if winner is None else ("win" if winner == c else "lose"))
    return {"winner": winner, "reason": reason, "record": record, "sfen": sfen, "op_moves": op_moves,
            "plies": len(op_moves) + ply, "start": start_time, "end": datetime.datetime.now()}


KIFU_REASON = {"投了": "resign", "詰み": "mate", "時間切れ": "time_loss", "入玉宣言": "declaration",
               "入玉宣言の反則": "illegal", "千日手": "repetition", "連続王手の千日手": "perpetual_check",
               "最大手数": "max_moves"}


def save_kifu(path, game, names, info):
    """棋譜を floodgate と同じ形の CSA で書く (同じフォルダの kifu_convert.py の書き方を使う)。"""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import kifu_convert as kc

    sfen = game["sfen"] if len(game["sfen"].split()) >= 4 else game["sfen"] + " 1"
    g = kc.KGame(source=path, sfen=sfen)
    g.names = list(names)
    fmt = "%Y/%m/%d %H:%M:%S"
    g.headers = [(kc.CSA_TO_KIF.get(k, "$" + k), v) for k, v in info.items()]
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
    kc.set_result(g, w if reason != "abort" else None, reason, draw=w is None and reason != "abort")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(kc.game_to_csa(g)) + "\n")


# ---------------------------------------------------------------------------
#  統計
# ---------------------------------------------------------------------------

def fmt_dur(sec):
    """秒を h:mm:ss に"""
    sec = int(max(sec, 0) + 0.5)
    return f"{sec // 3600}:{sec // 60 % 60:02d}:{sec % 60:02d}"


def fmt_clock(sec):
    """今から sec 秒後の時刻 (日付が変わるなら日付も付ける)"""
    t = datetime.datetime.now() + datetime.timedelta(seconds=sec)
    return t.strftime("%H:%M" if t.date() == datetime.date.today() else "%m/%d %H:%M")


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


def json_clean(o):
    """NaN / Infinity は JSON の規格外なので null にする"""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: json_clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_clean(v) for v in o]
    return o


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
        self.by_color = {cshogi.BLACK: [0, 0, 0], cshogi.WHITE: [0, 0, 0]}  # W D L
        self.pairs = {}
        self.reasons = {}
        self.sprt = sprt
        self.lock = threading.Lock()

    def add(self, pair_id, e1_color, winner, reason):
        with self.lock:
            if winner is None:
                r, self.d = 0.5, self.d + 1
                self.by_color[e1_color][1] += 1
            elif winner == e1_color:
                r, self.w = 1.0, self.w + 1
                self.by_color[e1_color][0] += 1
            else:
                r, self.l = 0.0, self.l + 1
                self.by_color[e1_color][2] += 1
            self.pairs.setdefault(pair_id, []).append(r)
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

def parse_options(lst):
    out = []
    for o in lst:
        if "=" not in o:
            sys.exit(f"error: オプションは Name=Value の形式で指定してください: {o}")
        out.append(tuple(o.split("=", 1)))
    return out


def main():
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
    ap.add_argument("--openings", help="開始局面ファイル (1行1局面。'startpos moves ...' か 'sfen ... moves ...')")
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
    ap.add_argument("--sprt", help="SPRT の仮説 'elo0,elo1' (例 '0,10')。どちらかが採択されたら打ち切る")
    ap.add_argument("--sprt-alpha", type=float, default=0.05)
    ap.add_argument("--sprt-beta", type=float, default=0.05)
    ap.add_argument("--kifu-dir", help="棋譜 (CSA) を保存するフォルダ")
    ap.add_argument("--json", help="結果を保存する JSON ファイル")
    ap.add_argument("--seed", type=int, default=0, help="開始局面のシャッフルの乱数シード")
    args = ap.parse_args()

    if not args.nodes and not args.time and not args.byoyomi and not args.inc:
        sys.exit("error: --nodes か、--time / --byoyomi / --inc のどれかを指定してください")
    if args.inc and args.byoyomi:
        sys.exit("error: --inc と --byoyomi は同時に指定できません")
    sprt = None
    if args.sprt:
        sprt = tuple(float(x) for x in args.sprt.split(","))
    llr_lo = math.log(args.sprt_beta / (1 - args.sprt_alpha))
    llr_hi = math.log((1 - args.sprt_beta) / args.sprt_alpha)

    openings = load_openings(args.openings, not args.no_shuffle, args.seed)
    n_pairs = (args.games + 1) // 2
    jobs = queue.Queue()
    for p in range(n_pairs):
        op = openings[p % len(openings)]
        jobs.put((2 * p, p, op, cshogi.BLACK))
        jobs.put((2 * p + 1, p, op, cshogi.WHITE))
    total = 2 * n_pairs
    if n_pairs > len(openings):
        print(f"注意: 開始局面 {len(openings)} 個に対してペアが {n_pairs} 組なので、開始局面を使い回します",
              file=sys.stderr)
    if args.kifu_dir:
        os.makedirs(args.kifu_dir, exist_ok=True)

    opt_all = parse_options(args.option)
    opt1 = opt_all + parse_options(args.option1)
    opt2 = opt_all + parse_options(args.option2)

    stats = Stats(sprt)
    games_log = []
    stop = threading.Event()
    # SPRT で打ち切りが決まった時点の判定。打ち切りの後も、そのとき指していた対局は最後まで指して集計するので、
    # まとめの時点の LLR は判定のときと違う値になることがある (境界の内側に戻って「未決着」に見えるなど)
    sprt_decision = {}
    print_lock = threading.Lock()
    done = [0]
    names = [args.name1, args.name2]
    t_start = time.time()
    # 残り時間の見積もり用 (print_lock の中で読み書きする)
    durations = []  # 終わった対局にかかった時間 (秒)
    running = {}    # スレッド番号 → 指している対局を始めた時刻
    n_active = [0]  # エンジンを起動して対局しているスレッドの数

    def eta_text():
        """1局ごとの行に付ける残り時間と終了予定時刻 (print_lock の中で呼ぶ)。
        最初に終わるのは短い対局なので、全スレッドが1局ずつ終えるまでは出さない (短く見積もりすぎる)"""
        if len(durations) < min(max(n_active[0], 1), total):
            return ""
        n_queued = 0 if stop.is_set() else jobs.qsize()
        rest = estimate_rest(durations, list(running.values()), n_queued, n_active[0], time.monotonic())
        return f"  | 残り {fmt_dur(rest)} (終了予定 {fmt_clock(rest)})"

    def worker(wid):
        e1 = None
        try:
            e1 = Engine(args.engine1, opt1, args.cwd1, args.name1)
            e2 = Engine(args.engine2, opt2, args.cwd2, args.name2)
        except EngineError as ex:
            if e1 is not None:
                e1.quit()
            if not INTERRUPTED.is_set():
                # このスレッドの分の対局は、ほかのスレッドが指す (全スレッドが失敗したら、対局なしで終わる)
                with print_lock:
                    print(f"\nerror: エンジンを起動できません: {ex}", file=sys.stderr)
            return
        with print_lock:
            if names[0] is None:
                names[0] = e1.name
            if names[1] is None:
                names[1] = e2.name
            if names[0] == names[1]:
                names[0], names[1] = names[0] + " (1)", names[1] + " (2)"
            n_active[0] += 1
        e1.name, e2.name = names[0], names[1]
        try:
            while not stop.is_set():
                try:
                    gid, pid, op, slot = jobs.get_nowait()
                except queue.Empty:
                    break
                e1_color = slot  # ペアの1局目はエンジン1が先手、2局目は後手
                black, white = (e1, e2) if e1_color == cshogi.BLACK else (e2, e1)
                t_game = time.monotonic()
                with print_lock:
                    running[wid] = t_game
                try:
                    g = play_game(black, white, op, args)
                except Exception as ex:  # isready の失敗や想定外の例外。この対局だけ飛ばして続ける
                    with print_lock:
                        running.pop(wid, None)
                    if INTERRUPTED.wait(2.0):  # 中断でエンジンが止まった (上の play_game と同じ)
                        break
                    with print_lock:
                        print(f"error: 対局 {gid} でエラーが起きたので、この対局は集計せずに飛ばします: {ex!r}",
                              file=sys.stderr)
                        if not isinstance(ex, EngineError):
                            traceback.print_exc()
                    for e in (e1, e2):
                        try:
                            e.restart()
                        except Exception:
                            pass
                    continue
                with print_lock:
                    running.pop(wid, None)
                if INTERRUPTED.is_set():
                    break  # 中断した時点で指していた対局は集計しない
                dur = time.monotonic() - t_game
                stats.add(pid, e1_color, g["winner"], g["reason"])
                res = "draw" if g["winner"] is None else ("win" if g["winner"] == e1_color else "lose")
                entry = {"game": gid, "pair": pid, "engine1_color": "black" if e1_color == cshogi.BLACK else "white",
                         "result_engine1": res, "reason": g["reason"], "plies": g["plies"]}
                if args.kifu_dir:
                    path = os.path.join(args.kifu_dir, f"game{gid:05d}.csa")
                    try:
                        save_kifu(path, g, [black.name, white.name],
                                  {"EVENT": "selfplay_match", "OPENING": f"pair{pid}"})
                        entry["kifu"] = path
                    except Exception as ex:
                        with print_lock:
                            print(f"warning: 棋譜を保存できませんでした ({path}): {ex!r}", file=sys.stderr)
                with print_lock:
                    games_log.append(entry)
                    done[0] += 1
                    durations.append(dur)
                    sm = stats.summary()
                    s, elo, err, los, llr = sm
                    mark = {"win": "○", "lose": "●", "draw": "－"}[res]
                    side = "先" if e1_color == cshogi.BLACK else "後"
                    line = (f"[{done[0]:>4}/{total}] {mark}{side} {g['reason']:<10} {g['plies']:>3}手 | "
                            f"+{stats.w} ={stats.d} -{stats.l}  {100 * s:5.1f}%  "
                            f"Elo {elo:+6.1f} ±{err:5.1f}  LOS {100 * los:5.1f}%")
                    if llr is not None:
                        line += f"  LLR {llr:+.2f} [{llr_lo:.2f},{llr_hi:.2f}]"
                    if llr is not None and (llr <= llr_lo or llr >= llr_hi):
                        if not sprt_decision:
                            sprt_decision.update(
                                verdict="H1" if llr >= llr_hi else "H0", games=done[0], llr=llr,
                                w=stats.w, d=stats.d, l=stats.l)
                            line += "  → SPRT 決着 (進行中の対局が終わったら停止)"
                        stop.set()
                    if done[0] < total:
                        line += eta_text()
                    print(line, flush=True)
        finally:
            with print_lock:
                n_active[0] -= 1
            for e in (e1, e2):
                e.quit()

    print(f"対局: {total} 局 ({n_pairs} ペア), 同時 {args.concurrency} 局, "
          + (f"{args.nodes} ノード/手" if args.nodes else
             f"持ち時間 {args.time}ms + " + (f"加算 {args.inc}ms" if args.inc else f"秒読み {args.byoyomi}ms")))
    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(max(1, args.concurrency))]
    for t in threads:
        t.start()
    try:
        while any(t.is_alive() for t in threads):
            for t in threads:
                t.join(timeout=0.2)
    except KeyboardInterrupt:
        print("\n中断します (対局中のゲームは集計されません) ...")
        stop.set()
        with ALL_ENGINES_LOCK:
            INTERRUPTED.set()
            for e in ALL_ENGINES:
                e.kill()
        try:  # 各スレッドが (中断した対局を集計せずに) 終わるのを待ってから、まとめを出す
            for t in threads:
                t.join(timeout=10)
        except KeyboardInterrupt:
            pass

    # --- まとめ ---
    names = [n or os.path.basename(p) for n, p in zip(names, (args.engine1, args.engine2))]  # 起動できなかったとき
    sm = stats.summary()
    print("\n" + "=" * 70)
    print(f"{names[0]}  vs  {names[1]}   ({stats.n} 局, {fmt_dur(time.time() - t_start)})")
    if sm is None:
        print("終わった対局がありません")
        return
    s, elo, err, los, llr = sm
    print(f"  {names[0]} から見て: +{stats.w} ={stats.d} -{stats.l}   勝率 {100 * s:.1f}%")
    print(f"  Elo {elo:+.1f} ±{err:.1f} (95%)   LOS {100 * los:.1f}%")
    for c, label in ((cshogi.BLACK, "先手"), (cshogi.WHITE, "後手")):
        w, d, l = stats.by_color[c]
        print(f"  {label}番のとき: +{w} ={d} -{l}")
    print("  終局理由: " + ", ".join(f"{k} {v}" for k, v in sorted(stats.reasons.items(), key=lambda kv: -kv[1])))
    label = {"H1": "H1 採択 (エンジン1 が強い)", "H0": "H0 採択 (elo1 ほどの改善はない)"}
    if sprt_decision:
        dcs = sprt_decision
        print(f"  SPRT elo0={sprt[0]:g} elo1={sprt[1]:g}: {dcs['games']} 局目で {label[dcs['verdict']]}"
              f"  (その時点 +{dcs['w']} ={dcs['d']} -{dcs['l']}, LLR {dcs['llr']:+.2f} [{llr_lo:.2f}, {llr_hi:.2f}])")
        if llr is not None and stats.n > dcs["games"]:
            print(f"    参考: 決着後に終わった {stats.n - dcs['games']} 局を含めた LLR {llr:+.2f} "
                  "(判定は上の時点のものが正しい)")
    elif llr is not None:
        verdict = (label["H1"] if llr >= llr_hi else label["H0"] if llr <= llr_lo else "未決着")
        print(f"  SPRT elo0={sprt[0]:g} elo1={sprt[1]:g}: LLR {llr:+.2f} [{llr_lo:.2f}, {llr_hi:.2f}] → {verdict}")
    if args.json:
        out = {"engine1": names[0], "engine2": names[1], "w": stats.w, "d": stats.d, "l": stats.l,
               "score": s, "elo": elo, "elo_err95": err, "los": los, "llr": llr,
               "by_color": {"black": stats.by_color[cshogi.BLACK], "white": stats.by_color[cshogi.WHITE]},
               "reasons": stats.reasons, "sprt_decision": sprt_decision or None,
               "games": sorted(games_log, key=lambda e: e["game"]),
               "args": vars(args)}
        with open(args.json, "w", encoding="utf-8") as fp:
            json.dump(json_clean(out), fp, ensure_ascii=False, indent=2, allow_nan=False)
        print(f"  保存しました: {args.json}")


if __name__ == "__main__":
    main()
