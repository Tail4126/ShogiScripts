#!/usr/bin/env python3
"""
MOVE_ORDER_LOG / LMR_LOG ビルドのやねうら王に局面を次々と探索させ、学習用ログを貯めるドライバ。

  MOVE_ORDER_LOG : 指し手の並べ替えのログ (moveorder_*.bin)。fit_move_order.py などで使う
  LMR_LOG        : LMR (深さを削る探索) の判断のログ (lmr_*.bin)。analyze_lmr.py で使う。--lmr-* で設定する
                   (どちらのログも --log-dir に書き出す。両方を付けてビルドしたエンジンなら、両方が一度に取れる)

入力ファイルは1行1局面(または1局)で、USI の position コマンドの引数の形式:
    startpos moves 7g7f 3c3d 2g2f ...
    sfen lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1 moves 7g7f
("position " で始まっていても可)
拡張子が .jsonl なら、yo_selfplay_psv.py の --kifu-out の棋譜 (各行の "position") をそのまま読む。
生成中の棋譜でもよい (書きかけの最後の行は使わない)。

モード:
  --mode replay   : 各行の棋譜を1手ずつ進めながら、各局面を探索する (既定)
  --mode selfplay : 各行の局面を開始局面として、エンジン同士で --plies 手指し進める
                    (投了・入玉宣言のほか、cshogi があれば千日手 (同一局面4回) でも終える)

1局(1行)ごとに isready と usinewgame を送るので、置換表と history は対局ごとに空になり、
対局の途中では引き継がれる (実戦と同じ条件)。

非合法手のある行などでエンジンが終了したり、--go-timeout の時間内に返事がなかったりしたら、
その行の残りを飛ばし、エンジンを起動し直して次の行へ進む。

ノードの選び方 (1回のログ取りで、全ツール用のデータが取れる):
  - depth >= --min-depth のノードを --rate の確率で記録する (depth によらず一様)。
    fit_move_order.py / analyze_lgbm.py はこのノードだけを使う。
  - それで選ばれなかった depth >= --deep-depth のノードを、さらに --deep-rate の確率で記録する
    (FL_DEEP の印が付く)。train_move_mlp.py は --min-depth >= --deep-depth ならこれも使う。
  --deep-rate 0 で追加の記録をしない。

進み具合の行に、残り時間と終了予定時刻の目安を出す
(ここまでの 1 探索あたりの時間 × 残りの探索回数。selfplay の残りの探索回数は、終わった対局の平均手数から見積もる)。

今のやねうら王は isready のたびに探索スレッドを作り直すので、ログのファイルは「行の数 × Threads」個に
なる (スレッドごとに 1 ファイル)。解析のスクリプトはログを対局ごとに学習用と検証用に分け、誤差も対局ごとに出すので、
違う対局をなるべく多く (100 局以上) 使うのがよい。ファイルの名前と更新日時から同じ対局のファイルを見分けるので、
ログのファイルの名前は変えず、コピーするときは更新日時を保つこと (エクスプローラーでのコピーなら保たれる)。

同じフォルダに orderlib が必要。PsvTools の psvlib フォルダも使う (同じフォルダか、隣の PsvTools フォルダから探す)。
必要なもの: Python 3.15 (3.10 以降なら動く), numpy。cshogi があれば selfplay の千日手を判定する
"""

import argparse
import glob
import json
import logging
import os
import random
import shutil
import sys
import time
import unicodedata
from pathlib import Path

import orderlib  # noqa: F401  (psvlib を読み込めるようにする)
from psvlib.psv_common import fmt_clock, fmt_dur
from psvlib.usi_engine import EngineError, UsiEngine, check_engine, parse_options

try:
    import cshogi  # selfplay の千日手の判定に使う (なくても動く)
except ImportError:
    cshogi = None

MAX_FAILURES = 5  # エンジンの異常が、1 回も探索できない行で続けてこの回数起きたら、やめる


def disp_width(s):
    """端末での表示幅 (全角は 2)"""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


class Progress:
    """進み具合・残り時間・終了予定時刻を1行で表示する。
    端末なら同じ行を1秒ごとに書き換える。ファイルなどに出しているときは 30 秒ごとに1行ずつ書く。"""

    def __init__(self, n_lines):
        self.n_lines = n_lines
        self.t0 = time.monotonic()
        self.last = -1e9
        self.tty = sys.stdout.isatty()
        self.width = 0  # 前に書いた行の表示幅 (今度の行が短ければ、残りを空白で消す)

    def show(self, lines_done, searched, total, remaining, force=False):
        """remaining : 残りの探索回数の見込み (None なら残り時間を出さない)"""
        now = time.monotonic()
        if not force and now - self.last < (1.0 if self.tty else 30.0):
            return
        self.last = now
        el = now - self.t0
        cnt = f"{searched}/{total}" if total else f"{searched}"
        full = f"{lines_done}/{self.n_lines} lines, {cnt} searches, 経過 {fmt_dur(el)}"
        short = f"{lines_done}/{self.n_lines}, {cnt}"
        if searched and remaining:
            rest = el / searched * remaining
            full += f", 残り {fmt_dur(rest)} (終了予定 {fmt_clock(rest)})"
            short += f", 残り {fmt_dur(rest)} ({fmt_clock(rest)})"
        if not self.tty:
            print(full, flush=True)
            return
        # 端末の幅を超えると折り返して、同じ行を書き換えられなくなるので、短い形にする
        cols = shutil.get_terminal_size((120, 24)).columns - 1
        msg = full if disp_width(full) <= cols else short
        w = disp_width(msg)
        print("\r" + msg + " " * max(0, self.width - w), end="", flush=True)
        self.width = w

    def finish(self):
        """書き換えていた行を終える (このあとに普通の行を書けるように)"""
        if self.tty and self.width:
            print()
            self.width = 0


# ---------------------------------------------------------------------------
#  入力
# ---------------------------------------------------------------------------

def read_positions(path, limit=0):
    """局面のファイルを読み、[(行番号, position の引数)] を返す。limit が 0 でなければ、その数だけ読んだらやめる。

    棋譜の JSONL は 1 行に全局面の評価値が入っていて大きいので、1 行ずつ読んで "position" だけを残す。"""
    is_json = path.lower().endswith(".jsonl")
    out, bad = [], 0
    with open(path, "rb", buffering=1 << 20) as fp:
        for no, raw in enumerate(fp, 1):
            if no == 1:
                raw = raw.removeprefix(b"\xef\xbb\xbf")  # メモ帳などが付ける BOM
            s = raw.strip()
            if not s or s.startswith(b"#"):
                continue
            try:
                if is_json:
                    s = json.loads(s)["position"].strip()
                else:
                    s = s.decode("utf-8")
            except (ValueError, KeyError, TypeError, AttributeError):
                if raw.endswith(b"\n"):  # 改行がなければ、書きかけの最後の行
                    bad += 1
                continue
            if s:
                out.append((no, s))
                if limit and len(out) >= limit:
                    break
    if bad:
        print(f"warning: {path} の読めない行 {bad} 行を飛ばしました", file=sys.stderr)
    return out


def parse_line(line):
    """'[position ]<局面> [moves ...]' を (局面, 指し手のリスト) に分ける"""
    tok = line.split()
    if tok[:1] == ["position"]:
        tok = tok[1:]
    k = tok.index("moves") if "moves" in tok else len(tok)
    return " ".join(tok[:k]), tok[k + 1:]


def pos_str(base, moves):
    return f"position {base} moves {' '.join(moves)}" if moves else f"position {base}"


class Repetition:
    """selfplay の千日手 (同一局面 4 回) の判定 (cshogi がない・局面を読めないときは判定しない)"""

    def __init__(self, base, moves):
        self.board = None
        self.seen = {}
        if cshogi is None:
            return
        try:
            # (Board.set_sfen() は不正な sfen だと Python の例外にならずにプロセスごと落ちるので、
            #  例外になるコンストラクタで作る)
            self.board = cshogi.Board() if base == "startpos" else cshogi.Board(sfen=base.removeprefix("sfen "))
        except Exception:
            return
        for u in moves:
            self._push(u)
        if self.board is not None:
            self.seen[self.board.zobrist_hash()] = 1

    def _push(self, usi):
        if self.board is None:
            return
        m = self.board.move_from_usi(usi)
        if m and self.board.is_legal(m):
            self.board.push(m)
        else:
            self.board = None  # cshogi と食い違った (ふつうは起きない)。この対局は判定をやめて続ける

    def push(self, usi):
        """1 手進めて、千日手になったかを返す"""
        self._push(usi)
        if self.board is None:
            return False
        h = self.board.zobrist_hash()  # 局面 (手番・持ち駒込み)
        self.seen[h] = self.seen.get(h, 0) + 1
        return self.seen[h] >= 4


# ---------------------------------------------------------------------------
#  探索
# ---------------------------------------------------------------------------

class Runner:
    def __init__(self, args, lines, start_engine):
        self.args = args
        self.lines = lines
        self.start_engine = start_engine
        self.eng = None
        self.searched = 0
        self.repetitions = 0  # 千日手で終えた対局の数
        self.failed = 0  # エンジンの異常で途中までになった行の数
        self.game_searches = 0  # selfplay : 終わった対局の探索回数の合計
        # 残りの探索回数の見込み。replay は全部数えられる。selfplay は終わった対局の平均の探索回数から見積もる
        # (まだ1局も終わっていなければ --plies 回とみなす)
        self.total = sum(len(self.plies(l)) for _, l in lines) if args.mode == "replay" else None
        self.prog = Progress(len(lines))

    def plies(self, line):
        """replay : この行で探索する手数の一覧"""
        return range(self.args.start_ply, len(parse_line(line)[1]) + 1, self.args.step)

    def remaining(self, done, in_game):
        """done 行を終え、今の行で in_game 回探索したときの、残りの探索回数の見込み"""
        if self.total is not None:
            return self.total - self.searched
        per_game = self.game_searches / done if done else self.args.plies
        return max(per_game - in_game, 0) + per_game * max(len(self.lines) - done - 1, 0)

    def search(self, i, in_game, base, moves):
        res = self.eng.go(pos_str(base, moves), self.args.go)
        self.searched += 1
        self.prog.show(i, self.searched, self.total, self.remaining(i, in_game + 1))
        return res.bestmove

    def replay(self, i, line):
        base, moves = parse_line(line)
        for k in self.plies(line):
            self.search(i, 0, base, moves[:k])

    def selfplay(self, i, line):
        base, cur = parse_line(line)
        rep = Repetition(base, cur)
        n = 0
        try:
            for n in range(self.args.plies):
                bm = self.search(i, n, base, cur)
                n += 1
                if bm in ("resign", "win", "none"):
                    break
                cur.append(bm)
                if rep.push(bm):  # 続けても同じ数局面を --plies 手まで探索し続けるだけ
                    self.repetitions += 1
                    break
            self.eng.send("gameover draw")
        finally:
            self.game_searches += n

    def run(self):
        """全部の行を処理する。Ctrl+C なら False"""
        failures = 0
        play = self.replay if self.args.mode == "replay" else self.selfplay
        try:
            for i, (no, line) in enumerate(self.lines):
                before = self.searched
                planned = len(self.plies(line)) if self.total is not None else 0
                if planned or self.total is None:
                    try:
                        if self.eng is None:
                            self.eng = self.start_engine()
                        # GUI と同じく対局ごとに isready → usinewgame を送る。
                        # (やねうら王は isready で置換表と history をクリアする。送らないと前の対局の状態が残る)
                        self.eng.new_game()
                        play(i, line)
                    except EngineError as e:
                        self.prog.finish()
                        print(f"warning: {no} 行目の途中でやめて、次の行へ進みます: {e}", file=sys.stderr)
                        self.stop_engine(force=True)
                        self.failed += 1
                        failures = 0 if self.searched > before else failures + 1
                        if failures >= MAX_FAILURES:
                            sys.exit(f"error: 1 回も探索できない行が {failures} 行続いたので、やめます。"
                                     "エンジンの設定 (評価関数の場所など) と入力ファイルを確かめてください")
                        if self.total is not None:  # 飛ばした分は数えない
                            self.total -= planned - (self.searched - before)
                    else:
                        failures = 0
                done = i + 1
                self.prog.show(done, self.searched, self.total, self.remaining(done, 0) if done < len(self.lines) else None,
                               force=self.prog.tty or done == len(self.lines))
            return True
        except KeyboardInterrupt:
            return False
        finally:
            self.prog.finish()
            self.stop_engine()  # 終了するときに、エンジンが残りのログを書き出す

    def stop_engine(self, force=False):
        eng, self.eng = self.eng, None
        if eng is not None:
            eng.quit(force=force)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", required=True, help="MOVE_ORDER_LOG を有効にしてビルドしたエンジン")
    ap.add_argument("--positions", required=True, help="局面/棋譜ファイル (1行1つ)")
    ap.add_argument("--mode", choices=["replay", "selfplay"], default="replay")
    ap.add_argument("--go", default="nodes 300000", help="go コマンドの引数 (例: 'nodes 300000', 'depth 14', 'byoyomi 1000')")
    ap.add_argument("--go-timeout", type=float, default=600.0, metavar="秒",
                    help="1回の探索がこの秒数で終わらなければ、エンジンを起動し直して次の行へ進む (0 なら待ち続ける)")
    ap.add_argument("--start-ply", type=int, default=0, help="replay: この手数より前の局面は探索しない")
    ap.add_argument("--step", type=int, default=1, help="replay: 何手おきに探索するか")
    ap.add_argument("--plies", type=int, default=200, help="selfplay: 1局で指す最大手数")
    ap.add_argument("--max-lines", type=int, default=0, help="使う行数の上限 (0なら全部)")
    ap.add_argument("--shuffle", action="store_true", help="行の順番をシャッフルする")
    ap.add_argument("--seed", type=int, help="--shuffle の乱数シード (省略すると毎回違う順になる)")
    ap.add_argument("--option", action="append", default=[], help="setoption する 'Name=Value' (複数指定可)")
    ap.add_argument("--log-dir", default="moveorder_logs", help="ログの出力先")
    ap.add_argument("--rate", type=float, default=0.02, help="MOVE_ORDER_LOG_RATE")
    ap.add_argument("--min-depth", type=int, default=3, help="MOVE_ORDER_LOG_MIN_DEPTH")
    ap.add_argument("--explore", type=int, default=1, help="MOVE_ORDER_LOG_EXPLORE (1: 記録ノードの quiet 手をランダム順で探索)")
    ap.add_argument("--deep-depth", type=int, default=8,
                    help="MOVE_ORDER_LOG_DEEP_DEPTH : この depth 以上のノードを追加で記録する (train_move_mlp.py 用)")
    ap.add_argument("--deep-rate", type=float, default=0.05,
                    help="MOVE_ORDER_LOG_DEEP_RATE : その追加の記録の確率 (0 なら追加しない)")
    ap.add_argument("--lmr-rate", type=float, default=0.01,
                    help="LMR_LOG_RATE : LMR の判断を記録する確率 (LMR_LOG のビルドだけ)")
    ap.add_argument("--lmr-min-depth", type=int, default=2, help="LMR_LOG_MIN_DEPTH : これ未満の depth の判断は記録しない")
    ap.add_argument("--lmr-oracle", type=int, default=1,
                    help="LMR_LOG_ORACLE : 1 なら、記録する判断で「削らずに探索したら fail high したか」も調べる "
                         "(そのための探索を追加で行うので、探索の結果が変わる。0 なら通常のビルドと同じ探索)")
    ap.add_argument("--cwd", help="エンジンを起動するディレクトリ (既定: エンジンのあるディレクトリ)")
    args = ap.parse_args()
    if args.step < 1:
        ap.error("--step は 1 以上にしてください")
    for name in ("start_ply", "max_lines", "go_timeout"):
        if getattr(args, name) < 0:
            ap.error(f"--{name.replace('_', '-')} は 0 以上にしてください")
    if args.plies < 1:
        ap.error("--plies は 1 以上にしてください")
    logging.basicConfig(level=logging.WARNING, format="[engine] %(message)s")

    engine = Path(args.engine).resolve()
    cwd = Path(args.cwd).resolve() if args.cwd else engine.parent
    log_dir = os.path.abspath(args.log_dir)
    options = list(parse_options(args.option).items())

    # ログの設定は、エンジンが起動するときに環境変数から読む (子プロセスに引き継がれる)
    os.environ.update({
        "MOVE_ORDER_LOG_DIR": log_dir,
        "MOVE_ORDER_LOG_RATE": str(args.rate),
        "MOVE_ORDER_LOG_MIN_DEPTH": str(args.min_depth),
        "MOVE_ORDER_LOG_EXPLORE": str(args.explore),
        "MOVE_ORDER_LOG_DEEP_DEPTH": str(args.deep_depth if args.deep_rate > 0 else 0),
        "MOVE_ORDER_LOG_DEEP_RATE": str(args.deep_rate),
        "LMR_LOG_DIR": log_dir,
        "LMR_LOG_RATE": str(args.lmr_rate),
        "LMR_LOG_MIN_DEPTH": str(args.lmr_min_depth),
        "LMR_LOG_ORACLE": str(args.lmr_oracle),
    })
    try:
        lines = read_positions(args.positions, 0 if args.shuffle else args.max_lines)
        os.makedirs(log_dir, exist_ok=True)
    except OSError as e:
        sys.exit(f"error: {e.filename}: {e.strerror}")
    if args.shuffle:
        random.Random(args.seed).shuffle(lines)
        if args.max_lines:
            lines = lines[:args.max_lines]
    if not lines:
        sys.exit(f"error: {args.positions} に局面がありません")
    check_engine(engine, cwd, [name for name, _ in options])  # 名前の間違いは、ここで止める

    msg = f"記録するノード: depth >= {args.min_depth} を確率 {args.rate}"
    if args.deep_rate > 0:
        msg += f"、外れた depth >= {args.deep_depth} をさらに確率 {args.deep_rate} (MLP 用の追加分)"
    print(msg + " (MOVE_ORDER_LOG のビルドだけ)")
    print(f"記録する LMR の判断: depth >= {args.lmr_min_depth} を確率 {args.lmr_rate}"
          f"{'、削らずに探索した結果も調べる (oracle)' if args.lmr_oracle else ''} (LMR_LOG のビルドだけ)")
    if args.mode == "selfplay" and cshogi is None:
        print("注意: cshogi がないので千日手の判定をしません (千日手になっても --plies 手まで指し続けます。"
              "pip install cshogi で判定するようになります)", file=sys.stderr)

    t_start = time.time()
    run = Runner(args, lines, lambda: UsiEngine(engine, cwd, options, engine.name, timeout=args.go_timeout or None))
    if not run.run():
        print("中断しました (ここまでのログは残っています)")
    if run.repetitions:
        print(f"千日手で終えた対局: {run.repetitions}")
    if run.failed:
        print(f"エンジンの異常で途中までになった行: {run.failed}")
    # 今回書き出されたログ (MOVE_ORDER_LOG / LMR_LOG なしでビルドしたエンジンだと、何も書き出されない)
    found = 0
    for pat, name in (("moveorder_*.bin", "指し手の並べ替え"), ("lmr_*.bin", "LMR")):
        files = [f for f in glob.glob(os.path.join(glob.escape(log_dir), pat)) if os.path.getmtime(f) >= t_start - 1]
        if files:
            size = sum(os.path.getsize(f) for f in files)
            print(f"ログ ({name}): {log_dir}  (今回 {len(files)} files, {size / 2**20:.1f} MB)")
            found += 1
    if run.searched and not found:
        print("warning: ログが1つも書き出されていません。エンジンを -DMOVE_ORDER_LOG か -DLMR_LOG を付けてビルドしたか、"
              "上に [engine] のメッセージが出ていないかを確認してください", file=sys.stderr)


if __name__ == "__main__":
    main()
