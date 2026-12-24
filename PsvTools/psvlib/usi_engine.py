#!/usr/bin/env python3
"""USI エンジン (やねうら王) との通信と、評価値の扱い (これだけを実行しても何もしない)。

yo_selfplay_psv.py・psv_rescore.py・selfplay_match.py と、OrderTools のスクリプトが読み込む。

  1. 評価値            info の行の読み取り、PSV の値への変換と換算 (--score-rescale)、勝率との変換
  2. エンジン          起動・isready・go・時間切れ・終了
  3. USI オプション    --option の組み立てと、エンジンにない名前の確認
  4. 探索木の局面      SearchTreeSample* の USI オプション (yo_selfplay_psv.py の説明を参照)

標準ライブラリだけで動く。
"""

from __future__ import annotations

import argparse
import collections
import difflib
import logging
import math
import os
import random
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Iterable, Literal

log = logging.getLogger("usi_engine")

# やねうら王の定数 (source/types.h, source/config.h, source/evaluate.h)
VALUE_MATE = 32000
MAX_PLY = 246
VALUE_MATE_IN_MAX_PLY = VALUE_MATE - MAX_PLY
# 優等局面 / 劣等局面 (千日手の手順で持ち駒が増える・減る局面) に入る読み筋の評価値 (VALUE_SUPERIOR)。
# やねうら王はこれを詰みではない評価値として "cp ±35281" (= 内部値 ±31753) で出力する。
# 勝率と結びついた評価値ではないので、--score-rescale で倍率を掛けず、この値のまま書き出す
# (psv_fit_scale.py の --max-abs と BulletOu の score_drop_abs 31753 で除外できるように)。
VALUE_SUPERIOR = VALUE_MATE_IN_MAX_PLY - 1
PAWN_VALUE = 90  # USI の "cp" は 100 * Value / PawnValue で正規化されて出力される

READY_TIMEOUT = 120.0  # isready に readyok が返るまで待つ秒数 (置換表のクリアを含む)



class EngineError(RuntimeError):
    pass


class EngineTimeout(EngineError):
    pass


# ---------------------------------------------------------------------------
# 1. 評価値
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Score:
    """USI の info から読んだ評価値 (手番側視点)。

    kind "psv" は入力 PSV の評価値 (--input-psv --input-score play)。raw は PSV の score 欄の整数で、
    もう PSV に書く単位・尺度になっているので、to_value はそのまま返し、--score-rescale の倍率も掛けない。
    """

    kind: Literal["cp", "mate", "psv"]
    raw: str  # "123" / "-5" / "-0" / "+" など USI の表記そのまま
    bound: str | None = None  # "lowerbound" / "upperbound" / None

    def to_value(self, unit: Literal["internal", "cp"]) -> int:
        """PSV に書く整数値へ変換する。

        詰みは やねうら王の内部表現 (±(VALUE_MATE - 手数)) にする。
        ``unit == "internal"`` のとき cp を やねうら王内部の Value に戻す。
        やねうら王は cp = trunc(100 * Value / PawnValue) で出力するので、その正確な逆は
        |Value| = ceil(|cp| * PawnValue / 100) (切り捨てだと、多くの局面で元の値より 1 小さくなる)。
        """
        if self.kind == "psv":
            return int(self.raw)
        if self.kind == "mate":
            negative = self.raw.startswith("-")
            digits = self.raw.lstrip("+-")
            ply = int(digits) if digits else MAX_PLY
            v = VALUE_MATE - ply
            return -v if negative else v
        cp = int(self.raw)
        if unit == "cp":
            return clamp_i16(cp)
        sign = -1 if cp < 0 else 1
        return clamp_i16(sign * ((abs(cp) * PAWN_VALUE + 99) // 100))

    def __str__(self) -> str:
        s = f"{self.kind} {self.raw}"
        return f"{s} {self.bound}" if self.bound else s


def clamp_i16(v: int) -> int:
    return max(-32767, min(32767, v))


def parse_info_score(line: str, any_multipv: bool = False) -> Score | None:
    """``info ... score cp 123 [lowerbound|upperbound] ...`` から評価値を取り出す。

    any_multipv=False なら multipv 2 以降の行は無視する (multipv 1 か、multipv の付かない行だけ)。
    """
    toks = line.split()
    if len(toks) < 4 or toks[0] != "info" or toks[1] == "string":
        return None
    if "multipv" in toks and not any_multipv:
        i = toks.index("multipv")
        if i + 1 < len(toks) and toks[i + 1] != "1":
            return None
    try:
        i = toks.index("score")
    except ValueError:
        return None
    if i + 2 >= len(toks) or toks[i + 1] not in ("cp", "mate"):
        return None
    bound = None
    if i + 3 < len(toks) and toks[i + 3] in ("lowerbound", "upperbound"):
        bound = toks[i + 3]
    kind: Literal["cp", "mate"] = "cp" if toks[i + 1] == "cp" else "mate"
    raw = toks[i + 2]
    if kind == "cp":
        try:
            int(raw)
        except ValueError:
            return None
    else:  # "5" / "-5" / "+5" / "+" / "-" だけを受け付ける (それ以外は手数に直せない)
        digits = raw[1:] if raw[:1] in ("+", "-") else raw
        if not (digits == "" and raw in ("+", "-")) and not (digits.isascii() and digits.isdigit()):
            return None
    return Score(kind, raw, bound)


def mate_sign(sc: Score) -> int:
    """詰みが確定している評価値なら +1 (手番側が詰ます) / -1 (手番側が詰まされる)、それ以外は 0。

    bound 付きの詰みは、詰みが確定する向きの bound だけを詰みとみなす:
    詰ます側は lowerbound (少なくともその手数で詰む)、詰まされる側は upperbound。
    """
    if sc.kind != "mate":
        return 0
    if sc.raw.startswith("-"):
        return -1 if sc.bound in (None, "upperbound") else 0
    return 1 if sc.bound in (None, "lowerbound") else 0


def sigmoid(x: float) -> float:
    """1 / (1 + exp(-x))。|x| が大きくても math.exp があふれないように場合分けする。"""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def winrate_mean(values: list[int], scale: float) -> int:
    """評価値を勝率 1 / (1 + exp(-v / scale)) に変換して平均し、評価値に戻す。

    結果は詰みの範囲 (|v| >= VALUE_MATE_IN_MAX_PLY) には入れない。詰みが確定していない値
    (bound 付きの詰みなど) を平均しただけで、詰みスコアになってしまわないようにするため。
    """
    lim = VALUE_MATE_IN_MAX_PLY - 1
    if all(v == values[0] for v in values):
        return max(-lim, min(lim, values[0]))  # 全部同じならそのまま (丸め誤差を出さない)
    p = sum(sigmoid(v / scale) for v in values) / len(values)
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    return max(-lim, min(lim, round(scale * math.log(p / (1.0 - p)))))


def is_superior(sc: Score | None) -> bool:
    """優等局面 / 劣等局面の評価値 (VALUE_SUPERIOR、USI では "cp ±35281") か。

    内部値 31753 は cp = trunc(100 * 31753 / 90) = 35281 で出力される (31752 なら 35280)。
    非詰みの評価値は 31753 を超えないので、内部値に戻して 31753 以上 (|cp| >= 35281) をこの値とみなす。
    --score-unit cp でも判定は同じ (cp のまま書くときの値は従来どおり ±32767 に丸められる)。
    """
    if sc is not None and sc.kind == "psv":
        return abs(int(sc.raw)) == VALUE_SUPERIOR
    return (sc is not None and sc.kind == "cp"
            and (abs(int(sc.raw)) * PAWN_VALUE + 99) // 100 >= VALUE_SUPERIOR)


def score_value(sc: Score, unit: Literal["internal", "cp"], factor: float = 1.0) -> int:
    """評価値を PSV に書く整数にする。factor は --score-rescale の倍率 (S' / S) で、
    詰みと優等局面 / 劣等局面の値 (is_superior) には掛けない。"""
    v = sc.to_value(unit)
    if sc.kind in ("mate", "psv") or factor == 1.0 or is_superior(sc):
        return v
    lim = VALUE_MATE_IN_MAX_PLY - 1  # 拡大しても詰みスコアと取り違えないよう、詰みの範囲には入れない
    return max(-lim, min(lim, round(v * factor)))


def is_unconfirmed_mate(sc: Score | None) -> bool:
    """詰みの表記だが、bound の向きのせいで詰みが確定していない評価値か。

    例: 手番側が詰ます向きの "mate 5 upperbound" は「本当の値はこれ以下」としか言っておらず、
    勝ちの根拠にならない (探索が詰みの窓から下に外れたときに出る)。詰まされる向きの lowerbound も同じ。
    """
    return sc is not None and sc.kind == "mate" and mate_sign(sc) == 0


def sample_result(v: int, scale: float, rng: random.Random) -> int:
    """枝分かれ局面の勝敗欄。本当の勝敗はないので、評価値の勝率 σ(v / scale) で勝ち (1) / 負け (-1) を引く。

    期待値が σ(v / scale) になるので、学習の λ (勝敗を混ぜる割合) によらず目標が評価値の勝率からずれない
    (引き分け 0 を入れると、λ の分だけ勝率 50% の方に引っぱられる)。詰みと優等局面 / 劣等局面は符号で決める。
    """
    if abs(v) >= VALUE_SUPERIOR:
        return 1 if v > 0 else -1
    return 1 if rng.random() < sigmoid(v / scale) else -1


def parse_rescale(s: str) -> tuple[float, float]:
    try:
        a, b = (float(x) for x in s.split(":"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"S:S2 の形式で指定してください (例 1588:290): {s!r}") from None
    if not (a > 0 and b > 0 and math.isfinite(a) and math.isfinite(b)):
        raise argparse.ArgumentTypeError(f"S と S2 は正の値を指定してください: {s!r}")
    return a, b


# ---------------------------------------------------------------------------
# 2. エンジン
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class GoResult:
    bestmove: str
    score: Score | None  # bestmove 直前の最終評価値 (bound なしを優先)
    elapsed: float = 0.0  # go を送ってから bestmove が届くまでの秒数
    line: str = ""  # score を読んだ info の行 (読み筋などが要るとき用)


_WARNED: set[str] = set()  # 一度警告したエンジンのエラーメッセージ (毎局同じものが出るのを抑える)
_WARNED_LOCK = threading.Lock()


class _Watchdog:
    """応答待ちの時間切れを見張るスレッド (全エンジンで 1 本)。

    エンジンの出力は対局のスレッドが直接 readline で読む (読み取り専用のスレッドとキューを挟まない
    ので、1 行ごとのスレッドの受け渡しがない)。待ち時間の上限はエンジンの deadline に書いておき、
    このスレッドが 0.1 秒ごとに見て、過ぎていたらそのエンジンを強制終了する。強制終了すると
    readline が EOF を返すので、読んでいた側はそこで時間切れ (EngineTimeout) として扱う。
    deadline の設定・解除はただの代入なので、1 手ごとの処理にロックや通知の手間がかからない。
    """

    INTERVAL = 0.1

    def __init__(self) -> None:
        self.engines: set[UsiEngine] = set()
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None

    def add(self, e: UsiEngine) -> None:
        with self.lock:
            self.engines.add(e)
            if self.thread is None:
                self.thread = threading.Thread(target=self._run, name="usi-watchdog", daemon=True)
                self.thread.start()

    def remove(self, e: UsiEngine) -> None:
        with self.lock:
            self.engines.discard(e)

    def _run(self) -> None:
        while True:
            time.sleep(self.INTERVAL)
            now = time.monotonic()
            with self.lock:
                targets = [e for e in self.engines if e.deadline is not None and now > e.deadline]
            for e in targets:
                e.timed_out = True
                try:
                    e.proc.kill()
                except OSError:
                    pass


_WATCHDOG = _Watchdog()


class UsiEngine:
    """1 つのやねうら王プロセスとの USI 通信。"""

    def __init__(
        self,
        path: Path,
        cwd: Path,
        options: list[tuple[str, str]],
        name: str,
        io_log: IO[str] | None = None,
        timeout: float | None = None,
        prefer_exact: bool = False,
        priority_flags: int = 0,
    ) -> None:
        self.name = name
        self.io_log = io_log
        self.timeout = timeout
        self.prefer_exact = prefer_exact
        self.own_book = dict(options).get("USI_OwnBook", "true")
        # 最後に送った USI_OwnBook の値 (同じ値は送り直さない)。--option で指定していなければ未送信
        self.book_sent: str | None = dict(options).get("USI_OwnBook")
        self.ready = False  # isready を 1 回でも済ませたか
        # 探索木の局面の収集 (start_sampling_engine が設定する)。sample_rate が None なら集めていない。
        # sample_all: すべての探索で集める (False なら go の tree_sample を渡した探索だけ)
        self.sample_rate: str | None = None
        self.sample_all = True
        # --tree-sample-{rate,per-search,root}-{main,branch,better}: USI オプション → 探索の種類 → 値
        # (種類によって値が違うオプションだけ。探索の種類は "main" / "branch" / "better" / "other")
        self.sample_by: dict[str, dict[str, str]] = {}
        self.sample_sent: dict[str, str] = {}  # 今エンジンに送ってある値 (SearchTreeSampleRate と sample_by のもの)
        self.deadline: float | None = None  # この時刻を過ぎても応答がなければ見張りが強制終了する
        self.timed_out = False  # 見張りが時間切れで強制終了した
        self.last_time = 0.0  # 最後に readline で返した行を受け取った時刻 (time.monotonic)
        self.recent: collections.deque[str] = collections.deque(maxlen=15)  # 直近の出力 (異常終了時の表示用)
        # Ctrl+C がエンジンに直接届くと対局途中で落ちるため、別プロセスグループで起動する
        # (本スクリプトが終了すると stdin が閉じ、やねうら王は EOF で終了する)。
        if sys.platform == "win32":
            group_kw: dict = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | priority_flags}
        else:
            group_kw = {"start_new_session": True}
        try:
            self.proc = subprocess.Popen(
                # .py (テスト用の偽のエンジンなど) は、今の Python で動かす
                [sys.executable, str(path)] if path.suffix == ".py" else [str(path)],
                cwd=str(cwd),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=None,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                **group_kw,
            )
        except OSError as e:
            raise EngineError(f"エンジンを起動できません: {path}: {e}") from e
        assert self.proc.stdout is not None and self.proc.stdin is not None
        self._stdout = self.proc.stdout
        self._stdin = self.proc.stdin
        _WATCHDOG.add(self)

        self.id_name = ""  # usi に対してエンジンが返した名前
        self.usi_options: set[str] = set()  # usi に対してエンジンが返したオプション名
        try:
            self.send("usi")
            self.deadline = time.monotonic() + 60
            try:
                while True:
                    line = self._read()
                    toks = line.split()
                    if toks[:1] == ["usiok"]:
                        break
                    if toks[:2] == ["id", "name"]:
                        self.id_name = line[len("id name "):].strip()
                    if toks[:2] == ["option", "name"] and len(toks) >= 3:
                        end = toks.index("type") if "type" in toks else len(toks)
                        self.usi_options.add(" ".join(toks[2:end]))
            finally:
                self.deadline = None
            for k, v in options:
                self.send(f"setoption name {k} value {v}")
        except EngineError:
            self.quit(force=True)  # 応答しないまま残ると、本スクリプトの終了後もプロセスが残り続ける
            raise

    def send(self, cmd: str) -> None:
        """1 行以上のコマンドをまとめて送る (改行で区切ったものは 1 回の書き込みで送る)。"""
        if self.io_log:
            for c in cmd.split("\n"):
                self.io_log.write(f"[{self.name}] > {c}\n")
        try:
            self._stdin.write(cmd + "\n")
            self._stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as e:
            raise EngineError(f"[{self.name}] エンジンへの送信に失敗: {e}") from e

    def _read(self) -> str:
        """1 行読む (待ち時間の上限は呼ぶ側が self.deadline に設定しておく)。"""
        try:
            raw = self._stdout.readline()
        except (OSError, ValueError):
            raw = ""
        if not raw:  # EOF: エンジンが終了した、または見張りが時間切れで強制終了した
            if self.timed_out:
                raise EngineTimeout(f"[{self.name}] 応答待ちがタイムアウトしました")
            try:
                code = self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                code = None
            tail = "\n    ".join(self.recent) or "(出力なし)"
            raise EngineError(f"[{self.name}] エンジンが終了しました (exit={code})。エンジンの最後の出力:\n    {tail}")
        self.last_time = time.monotonic()
        line = raw.rstrip("\r\n")
        if self.io_log:
            self.io_log.write(f"[{self.name}] < {line}\n")
        self.recent.append(line)
        # 探索木の局面の収集のメッセージ (ファイルを開けない・書けない、Rate が不正) は "Error" を含まないが、見落とすと困る。
        # 知らないオプション名 (No such option) は、指定された分を check_engine で確かめてあるので、ここでは表示しない
        if ("Error" in line and line.startswith(("info string", "Error"))) or \
                (line.startswith("info string") and "SearchTreeSample" in line):
            with _WARNED_LOCK:
                first = line not in _WARNED
                _WARNED.add(line)
            if first:
                log.warning("[%s] エンジン: %s (同じメッセージは以降表示しません)", self.name, line)
            else:
                log.debug("[%s] エンジン: %s", self.name, line)
        return line

    def readline(self, timeout: float | None) -> str:
        self.deadline = None if timeout is None else time.monotonic() + timeout
        try:
            return self._read()
        finally:
            self.deadline = None

    def wait_for(self, token: str, timeout: float | None) -> None:
        self.deadline = None if timeout is None else time.monotonic() + timeout
        try:
            while True:
                line = self._read()
                if line.split()[:1] == [token]:
                    return
        finally:
            self.deadline = None

    def set_book(self, value: str) -> None:
        """USI_OwnBook を value にする (既にその値を送っていれば何もしない)。"""
        if self.book_sent != value:
            self.set_option("USI_OwnBook", value)
            self.book_sent = value

    def new_game(self, isready_each_game: bool = True) -> None:
        """対局の始めの準備。

        isready_each_game=True: 毎局 isready を送る。やねうら王は isready のたびに置換表の消去と探索スレッドの
          作り直し (探索の履歴もこのとき作り直される) をする (Threads=1 でも 1 回に 50 ミリ秒ほどかかる)。
        isready_each_game=False: isready は最初の 1 回だけにし、以降は usinewgame だけを送る。今のやねうら王
          (9.96git) の usinewgame は何もしないので、置換表 (世代管理で順に上書きされる) も探索の履歴も前局から引き継ぐ。
        """
        self.set_book(self.own_book)  # 前局の解析で切った定跡を戻す (変わっていなければ送らない)
        if isready_each_game or not self.ready:
            self.send("isready")
            try:
                self.wait_for("readyok", timeout=READY_TIMEOUT)
            except EngineTimeout:
                raise EngineTimeout(f"[{self.name}] isready に {READY_TIMEOUT:.0f} 秒応答がありません") from None
            self.ready = True
        self.send("usinewgame")

    def _send_sample_opt(self, name: str, value: str) -> None:
        if self.sample_sent.get(name) != value:
            self.set_option(name, value)
            self.sample_sent[name] = value

    def set_tree_sample(self, on: bool, kind: str = "other") -> None:
        """次の探索で探索木の局面を集めるかどうかと、集めるときの設定。値が変わるときだけ送る。

        kind: 探索の種類 ("main" = 本筋の解析、"branch" = 枝分かれ局面、"better" = --output-better の子局面、
        "other" = それ以外)。集めるときは SearchTreeSampleRate・SearchTreeSamplePerSearch・SearchTreeSampleRoot を
        その種類の値 (--tree-sample-*-<種類>。指定がなければ --option の値) にし、集めないときは Rate を 0 にする。"""
        if self.sample_rate is None:
            return
        on = on or self.sample_all
        rate = self.sample_by.get(SAMPLE_RATE_OPT, {}).get(kind, self.sample_rate)
        self._send_sample_opt(SAMPLE_RATE_OPT, rate if on else "0")
        if on:
            for name in (SAMPLE_PER_SEARCH_OPT, SAMPLE_ROOT_OPT):
                if name in self.sample_by:
                    self._send_sample_opt(name, self.sample_by[name][kind])

    def go(self, position: str, go_args: str, extra_wait: float = 0.0, tree_sample: bool | str = False) -> GoResult:
        """go を送り、bestmove と評価値・消費時間を返す。

        extra_wait: --go-timeout に上乗せして待つ秒数 (持ち時間制で、その手に使ってよい時間を渡す)。
        tree_sample: 解析の探索 (--tree-sample-searches analysis のとき、探索木の局面を集める探索)。
            探索の種類 ("main" = 本筋の解析、"branch" = 枝分かれ局面、"better" = --output-better の子局面) を渡す
            (--tree-sample-*-<種類> の設定を選ぶのに使う)。
        """
        self.go_send(position, go_args, extra_wait, tree_sample)
        return self.go_recv()

    def go_send(self, position: str, go_args: str, extra_wait: float = 0.0, tree_sample: bool | str = False) -> None:
        """go を送るだけ (結果は go_recv で受け取る)。送ってから受け取るまでの間に、呼ぶ側は
        前の局面の後始末などをしてよい (エンジンの探索と Python の処理が重なる)。"""
        self.set_tree_sample(bool(tree_sample), tree_sample if isinstance(tree_sample, str) else "other")
        self.send(f"{position}\ngo {go_args}")  # 局面と go を 1 回の書き込みで送る
        wait = None if self.timeout is None else self.timeout + extra_wait
        self._go = (time.monotonic(), position, go_args, wait)
        self.deadline = None if wait is None else self._go[0] + wait

    def go_recv(self) -> GoResult:
        """go_send で送った探索の bestmove を待って返す。"""
        t_go, position, go_args, wait = self._go
        # 評価値は bestmove が来てから、最後の info 行から順に読む (途中の行は読まない)
        infos: list[str] = []
        try:
            while True:
                try:
                    line = self._read()
                except EngineTimeout:
                    # 思考が終わらないエンジンは状態が信用できないので、stop で続けずに対局ごと破棄する
                    raise EngineTimeout(
                        f"[{self.name}] go {go_args} が {wait:g} 秒で終わりませんでした。局面: {position}"
                    ) from None
                if line.startswith("info"):
                    if "score" in line:
                        infos.append(line)
                elif line.startswith("bestmove"):
                    toks = line.split()
                    if len(toks) < 2:
                        raise EngineError(f"[{self.name}] 不正な bestmove: {line!r}")
                    return GoResult(toks[1], *self._last_score(infos, max(0.0, self.last_time - t_go)))
        finally:
            self.deadline = None

    def _last_score(self, infos: list[str], elapsed: float) -> tuple[Score | None, float, str]:
        """info 行のうち最後の評価値 (prefer_exact なら bound なしの最後のもの、なければ最後のもの) と、その行。"""
        last_any: tuple[Score | None, float, str] = (None, elapsed, "")
        for line in reversed(infos):
            sc = parse_info_score(line)
            if sc is None:
                continue
            if not self.prefer_exact or sc.bound is None:
                return sc, elapsed, line
            if last_any[0] is None:
                last_any = (sc, elapsed, line)
        return last_any

    def go_multipv(self, position: str, go_args: str, n: int) -> list[tuple[str, Score]]:
        """MultiPV n で探索し、最後に出た候補手と評価値 (手番側視点) を順位の順に返す。

        bound 付きの行は使わない。探索が終わったら MultiPV を 1 に戻す (教師の評価値は MultiPV 1 で取る)。
        """
        self.set_tree_sample(False)
        self.set_option("MultiPV", str(n))
        cands: dict[int, tuple[str, Score]] = {}
        wait = self.timeout
        try:
            self.send(f"{position}\ngo {go_args}")
            self.deadline = None if wait is None else time.monotonic() + wait
            while True:
                try:
                    line = self._read()
                except EngineTimeout:
                    raise EngineTimeout(
                        f"[{self.name}] MultiPV の go {go_args} が {wait:g} 秒で終わりませんでした。局面: {position}"
                    ) from None
                if line.startswith("info"):
                    toks = line.split()
                    if "pv" not in toks:
                        continue
                    sc = parse_info_score(line, any_multipv=True)
                    if sc is None or sc.bound is not None:
                        continue
                    i = toks.index("pv")
                    if i + 1 >= len(toks):
                        continue
                    k = 1
                    if "multipv" in toks:
                        try:
                            k = int(toks[toks.index("multipv") + 1])
                        except (IndexError, ValueError):
                            continue
                    cands[k] = (toks[i + 1], sc)  # 深い反復ほど後に出るので上書きする
                elif line.startswith("bestmove"):
                    break
        finally:
            self.deadline = None
            try:
                self.set_option("MultiPV", "1")
            except EngineError:
                pass  # エンジンが落ちている。呼んだ側が対局ごと破棄する
        return [cands[k] for k in sorted(cands)]

    def set_option(self, name: str, value: str) -> None:
        self.send(f"setoption name {name} value {value}")

    def quit(self, force: bool = False) -> None:
        """エンジンを終了する。force なら quit を送らずに強制終了する (応答しないエンジン用)。"""
        _WATCHDOG.remove(self)
        if self.proc.poll() is None:
            if force:
                self.proc.kill()
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
            else:
                try:
                    self.send("quit")
                    self.proc.wait(timeout=10)
                except Exception:
                    self.proc.kill()
        # 終了済みプロセスへのパイプは close 時の flush で OSError になることがあるので握りつぶす
        for f in (self._stdin, self._stdout):
            try:
                f.close()
            except OSError:
                pass


def go_args(nodes: int | None, movetime: int | None, depth: int | None) -> str:
    if nodes is not None:
        return f"nodes {nodes}"
    if movetime is not None:
        return f"movetime {movetime}"
    if depth is not None:
        return f"depth {depth}"
    raise ValueError("思考量が指定されていません")


def set_priority(level: str) -> int:
    """本プロセスの CPU 優先度を下げ、エンジンの起動時に渡す Windows の優先度フラグを返す。

    Windows では親が BELOW_NORMAL / IDLE なら子もそれを引き継ぐが、念のため起動時にも明示する。
    Linux などでは nice 値を上げる (子プロセスに引き継がれる)。
    """
    if level == "normal":
        return 0
    if sys.platform == "win32":
        flags = subprocess.BELOW_NORMAL_PRIORITY_CLASS if level == "below-normal" else subprocess.IDLE_PRIORITY_CLASS
        try:
            import ctypes
            k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            if not k32.SetPriorityClass(k32.GetCurrentProcess(), flags):
                log.warning("本プロセスの優先度を変えられませんでした (エンジンの優先度だけ変えます)")
        except (OSError, AttributeError) as e:
            log.warning("本プロセスの優先度を変えられませんでした: %s", e)
        return flags
    try:
        os.nice(10 if level == "below-normal" else 19)
    except OSError as e:
        log.warning("優先度 (nice) を変えられませんでした: %s", e)
    return 0


# ---------------------------------------------------------------------------
# 3. USI オプション
# ---------------------------------------------------------------------------


def parse_options(options: Iterable[str]) -> dict[str, str]:
    """--option の Name=Value の並びを辞書にする (同じ名前は後のものを使う)。"""
    opts: dict[str, str] = {}
    for s in options:
        if "=" not in s:
            raise SystemExit(f"--option は Name=Value 形式で指定してください: {s!r}")
        k, v = s.split("=", 1)
        opts[k.strip()] = v.strip()
    return opts


def engine_options(options: Iterable[str], threads: int, max_moves: int) -> list[tuple[str, str]]:
    """--option (先後別のものは後ろに並べて渡す) に、本スクリプトの既定値を足して USI オプションを作る。"""
    opts = parse_options(options)
    # 評価値の取り出しを単純にするため MultiPV=1 固定
    if opts.get("MultiPV", "1") != "1":
        log.warning("MultiPV は 1 に固定します")
    opts["MultiPV"] = "1"
    if "Threads" in opts:
        raise SystemExit("スレッド数は --option Threads ではなく --threads で指定してください")
    opts["Threads"] = str(threads)
    # 定跡は既定で使わない (全手を探索で指し、評価値も探索値にするため)。
    # --option BookFile=... や --option USI_OwnBook=true を指定すれば有効になる。
    opts.setdefault("USI_OwnBook", "false")
    if opts["USI_OwnBook"].lower() == "false" and "BookFile" not in opts:
        # やねうら王は USI_OwnBook=false でも isready のたびに BookFile の定跡ファイルを読みに行き、あれば
        # メモリに丸ごと読み込む (定跡ファイルの大きさだけ、エンジンのプロセスごとにメモリを使う。ファイルがないと
        # isready のたびに読みに行ってエラーを出す)。
        # 定跡を使わないなら読み込ませない (指し手・評価値は変わらない)
        opts["BookFile"] = "no_book"
    opts.setdefault("MaxMovesToDraw", str(max_moves))
    opts.setdefault("ConsiderationMode", "false")
    return list(opts.items())


# USI の決まりで、エンジンが一覧に出さないことがあるオプション
STANDARD_OPTIONS = ("USI_Hash", "USI_Ponder")


def check_engine(path: Path, cwd: Path, given: Iterable[str], priority_flags: int = 0) -> set[str]:
    """エンジンを 1 度だけ起動し (usi を送るだけ。評価関数は読まない)、given (--option で指定した名前) に
    エンジンの知らないものがあれば止める。エンジンのオプション名の一覧を返す。

    やねうら王は、知らない名前の setoption を無視して続ける。EvalDir や FV_SCALE の打ち間違いに気づかないと、
    既定の設定のまま生成してしまう。
    """
    try:
        e = UsiEngine(path, cwd, [], "check", None, None, False, priority_flags)
    except EngineError as err:
        raise SystemExit(f"エンジンを起動できません: {err}") from None
    names = set(e.usi_options)
    e.quit()
    known = {n.lower(): n for n in (*STANDARD_OPTIONS, *names)}  # やねうら王は大文字と小文字を区別しない
    unknown = [n for n in dict.fromkeys(given) if n.lower() not in known]
    sample = [n for n in unknown if n.startswith("SearchTreeSample")]
    if sample:
        raise SystemExit(f"{path} には USI オプション {' / '.join(sample)} がありません。追加パッチ "
                         "(YaneuraOu-masterX-SearchTreeSample) を当てて ENABLE_SEARCH_TREE_SAMPLING 付きでビルドした"
                         "やねうら王 (NNUE / SFNN 版) を使ってください")
    if unknown:
        def hint(n: str) -> str:
            near = difflib.get_close_matches(n.lower(), known, 1)
            return f"{n} (もしかして {known[near[0]]})" if near else n
        raise SystemExit(f"{path} には USI オプション {' / '.join(hint(n) for n in unknown)} がありません。--option の名前を確かめてください")
    return names



# ---------------------------------------------------------------------------
# 4. 探索木の局面
# ---------------------------------------------------------------------------

# 探索木の局面の収集 (ENABLE_SEARCH_TREE_SAMPLING 付きのやねうら王) の USI オプション
SAMPLE_RECORD = 40  # 1 局面のバイト数
SAMPLE_FILE_OPT = "SearchTreeSampleFile"
SAMPLE_RATE_OPT = "SearchTreeSampleRate"
SAMPLE_MODE_OPT = "SearchTreeSampleMode"  # パッチを当てたやねうら王だけ (Random / DepthLeaf)
SAMPLE_PER_SEARCH_OPT = "SearchTreeSamplePerSearch"  # 同上
SAMPLE_ROOT_OPT = "SearchTreeSampleRoot"  # All / BestMove (2026-12-23 の追加パッチから)
SAMPLE_SEED_OPT = "SearchTreeSampleSeed"  # 選ぶ乱数の種 (2026-12-24 の追加パッチから。この版から bestmove の前に書き出す)
# DepthLeaf の候補の絞り込みと選び方 (同上。(名前, 既定値))
SAMPLE_LEAF_OPTS = (("SearchTreeSampleMaxStatic", "0"), ("SearchTreeSampleQuiet", "false"),
                    ("SearchTreeSampleWeight", "Uniform"), ("SearchTreeSampleBalanceScale", "600"),
                    (SAMPLE_ROOT_OPT, "All"), (SAMPLE_SEED_OPT, "0"))
SAMPLE_KINDS = (("main", "本筋"), ("branch", "枝分かれ"), ("better", "better"))  # --tree-sample-*-<種類>
# --tree-sample-<名前>-<種類> で種類ごとに変えられる USI オプション: (名前, USI オプション, --option がないときの値)
SAMPLE_KIND_OPTS = (("rate", SAMPLE_RATE_OPT, "0"), ("per_search", SAMPLE_PER_SEARCH_OPT, "1"),
                    ("root", SAMPLE_ROOT_OPT, "All"))


def check_sample_values(opts: dict[str, str]) -> str:
    """SearchTreeSample* の選択肢の値を確かめ、SearchTreeSampleMode を返す。"""
    for name, default, choices in ((SAMPLE_MODE_OPT, "Random", ("Random", "DepthLeaf")),
                                   ("SearchTreeSampleWeight", "Uniform", ("Uniform", "Balanced")),
                                   (SAMPLE_ROOT_OPT, "All", ("All", "BestMove"))):
        if opts.get(name, default) not in choices:
            raise SystemExit(f"{name} は {' か '.join(choices)} を指定してください: {opts[name]!r}")
    return opts.get(SAMPLE_MODE_OPT, "Random")


def repair_sample_tail(path: Path, name: str) -> None:
    """探索木の局面のファイルの末尾の書きかけのレコードを切り落とす。

    エンジンを探索中に強制終了すると、40 バイトに足りないレコードが末尾に残ることがある。
    そのまま追記すると、それ以降のレコードがすべてずれるので、エンジンを起動する前に切り落とす
    (このファイルに書くのは、このワーカーのこのエンジンだけなので、切り落としても安全)。"""
    if not path.is_file():  # まだない (フォルダなどで開けないときは、エンジンがメッセージを出す)
        return
    size = path.stat().st_size
    extra = size % SAMPLE_RECORD
    if extra:
        with open(path, "r+b") as f:
            f.truncate(size - extra)
        log.warning("[%s] %s の末尾の書きかけのレコード %d バイトを切り落としました", name, path, extra)
