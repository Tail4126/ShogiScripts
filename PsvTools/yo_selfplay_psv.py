#!/usr/bin/env python3
"""やねうら王の自己対局 + 終局図からの逆順解析で tatara 用 PSV 教師データを作る。

処理の流れ (1 局ごと)
---------------------
1. ``isready`` で置換表をクリアし (--no-isready-each-game なら最初の 1 回だけ。以降は ``usinewgame`` だけで、
   置換表と探索の履歴は前局の内容が残る)、同じエンジンインスタンスに先手・後手の両方を指させる
   (--engine-black / --engine-white や --option-black / --option-white を指定すると、
   先手用と後手用に別々のエンジンプロセスを使う。--swap-colors で 1 局ごとに先後を入れ替える)。
   各手番で ``go nodes|movetime|depth`` (または持ち時間制・フィッシャールールの ``go btime .. wtime ..``) を送り、
   bestmove 直前の評価値 (手番側視点) を記録する。
   序盤の多様化: 開始局面から ``--random-opening-ply`` 手 (既定 2 手) をランダムな合法手で進め、
   さらに ``--threads`` (既定 4) のマルチスレッド探索の非決定性で棋譜を散らす。
2. 終局したら、同じインスタンス・同じ置換表のまま、最後にエンジンが指した局面から
   開始局面へ向かって 1 局面ずつ解析し直す (思考量は --analysis-* 、省略時は対局時と同じ)。
   --analysis-passes で解析回数、--analysis-order で解析の向きを指定できる
   (alternate: 奇数回目は終局側 → 開始局面、偶数回目は開始局面 → 終局側 / backward: 全部終局側から /
   forward: 全部開始局面から)。
3. 局面ごとに対局時と全解析時の評価値から 1 つを決め (--score-select: 絶対値最大 / 勝率平均 / 解析だけの勝率平均 / 最後の解析)、
   PackedSfenValue (40 bytes/局面) として出力ファイルに追記する。
4. (--output-branch) 珍しい出力バケット (BulletOu の k3k3。両玉が自陣の bucket 8 以外) の局面から、
   最善手に近い別の手 (MultiPV の上位、またはバケットを変える玉の手) を 1 手だけ指した局面を作り、
   本筋と同じ思考量で解析して別の PSV に追記する。本当の勝敗はないので、勝敗欄は評価値の勝率で引く。
   本筋の対局・解析が終わってから行うので、その対局の本筋の PSV は --output-branch なしのときと同じになる
   (--no-isready-each-game では置換表と探索の履歴が次の対局に持ち越されるので、次の対局からは同じにならない)。
5. (--output-better) 解析の最善手が本筋で指した手と違った局面から、その最善手を指した局面 (子局面) を作り、
   本筋と同じ思考量で解析して別の PSV に追記する。勝敗欄は枝分かれ局面と同じく評価値の勝率で引く。
   序盤のランダムな手を指した局面からは作らない。その対局の本筋と枝分かれ局面が終わってから行うので、その対局の
   本筋と枝分かれ局面の PSV は変わらない (--no-isready-each-game では置換表と探索の履歴が次の対局に持ち越されるので、
   次の対局からは --output-better なしのときと同じ棋譜にはならない。--output-branch も同じ)。
6. (--pack-out) 本筋の対局を、対局単位の棋譜 .pack (BulletOu の progress-train などが読む形式) にも追記する。
   PSV は局面単位なのでシャッフルすると対局の区切りがわからなくなるが、.pack は 1 局ずつ
   「開始局面 + (指し手, 評価値) の列 + 終局マーカー」を持つ。形式は下の「.pack」の節を参照。

棋譜 PSV の解析 (--input-psv)
-----------------------------
対局の代わりに、kifu_convert.py などで作った未シャッフルの PSV (1 局の局面が手数の順に並んだもの。
yo_selfplay_psv.py の --output も同じ) の対局を、上の 2〜6 と同じように解析して書き出す。
    yo_selfplay_psv.py --input-psv games.psv --output games_ana.psv --engine ... --analysis-depth 8
      [--output-branch branch.psv --output-better better.psv --option SearchTreeSampleFile=tree.psv ...]
- 対局の分け方: レコードの局面にその指し手を指した局面が次のレコードの局面と同じで、gamePly が 1 増えていれば
  同じ対局、そうでなければ次の対局。開始局面は対局の最初のレコードの局面 (平手の初期局面なら startpos)。
  シャッフルした PSV は 1 局 1 局面ばかりになるので、始める前に先頭を調べて止める。
  kifu_convert.py --skip-no-score のように途中の局面が抜けた PSV では、抜けたところで別の対局に分かれる。
- 勝敗は PSV の game_result (本当の勝敗) を使う。終局理由は PSV にないので、最後の局面から推し量る
  (詰み / 千日手 / 負けた側の手番で終わった = resign / 勝った側の手番で終わった = declaration / それ以外 unknown)。
- 書き出すのは入力にある局面だけ (kifu_convert.py が書かない最後の局面 (投了した側の手番の局面) は解析しない)。
  sfen・指し手・gamePly・勝敗は入力のままで、評価値だけが解析の値になる。
- 入力の評価値 (--input-score): ignore (既定) は使わない。play は「対局時の評価値」として --score-select の
  候補に入れる (値はそのまま。--score-rescale の倍率は掛けない。1 局の評価値がすべて 0 なら使わない)。
- --play-* は指定せず、思考量は --analysis-* で指定する (--analysis-passes は 1 以上)。
  --output-branch の --branch-max-score は、対局時の評価値の代わりに本筋の 1 回目の解析の評価値で判定する。
- 再開: 1 局ごとに「出力.input-progress.json」に、終わった対局と各出力ファイル (--output / --output-branch /
  --output-better / --pack-out / --kifu-out) の大きさを保存する。同じコマンドでもう一度実行すると、出力ファイルを
  その大きさまで切り詰めて (途中まで書いた対局を消して) から、終わっていない対局だけを解析する。
  入力ファイル (名前と大きさ) が前回と違えば止める。探索木の局面 (tree.w*.psv) はエンジンが直接書くので
  切り詰めない (止めたときに解析中だった対局の分が、再開後にもう一度書かれることがある)。
  進み具合のファイルがないのに出力ファイルに中身があるときは、同じ入力を 2 度解析しないよう止める
  (追記してよければ --input-append)。--games N でこの実行で解析する対局数を区切れる。
- workers の対局は終わった順に書くので、出力の対局の順は入力と同じとは限らない (--kifu-out の "game" は入力の中の
  対局番号 (0 から))。

出力形式 (tatara の ``crates/shogi-format`` の PackedSfenValue と同じ並び)
    bytes  0-31  PackedSfen (やねうら王の sfen_pack 互換)
    bytes 32-33  score       i16 LE  手番側視点
    bytes 34-35  move        u16 LE  その局面で指された手 (やねうら王 Move16)
    bytes 36-37  gamePly     u16 LE  平手初期局面 = 1
    byte  38     game_result i8      手番側から見て 1=勝ち 0=引き分け -1=負け
    byte  39     padding     0

負荷について: 時間のほとんどはエンジンの探索で、本スクリプト自身の CPU 時間は 1 回の探索あたり 0.1 ms 程度
(エンジンの出力は対局のスレッドが直接読み、時間切れは見張りのスレッド 1 本が見る)。
やねうら王 (9.96git, 2026/11 の版) は isready のたびに置換表の消去と探索スレッドの作り直し (探索の履歴も
このとき作り直される) をするので、1 回に 50〜170 ms ほどかかる (駒得版で Threads 1〜4, USI_Hash 64〜1024 MB の計測例)。
1 局が数秒の設定では生成時間の数 % になるので、--no-isready-each-game で省ける。ただし今のやねうら王の
usinewgame は何もしないので、その場合は置換表も探索の履歴も前局から引き継ぐ。
今のやねうら王は info の行に必ず multipv 1 を付けて出力する (評価値の読み取りはそのままで対応している)。
--priority below-normal にすると、生成中に PC で他の作業をしても重くなりにくい。

探索木の局面の収集 (ENABLE_SEARCH_TREE_SAMPLING 付きでビルドしたやねうら王)
    --option SearchTreeSampleFile=D:\\work\\tree.psv --option SearchTreeSampleRate=0.001 のように指定すると、
    エンジンのプロセスごとに別のファイルに書き出す (tree.w00.psv, tree.w01.psv, ... 先手用・後手用で別々の
    エンジンなら tree.w00b.psv / tree.w00w.psv)。やねうら王は同じプロセスのスレッドどうしでしか書き込みの
    順番を守らないので、複数のプロセスが 1 つのファイルに書くとレコードが混ざって壊れることがあるため。
    相対パスは本スクリプトを実行したフォルダから見た位置 (エンジンのフォルダではない)。
    エンジンを起動する (異常終了やタイムアウトで起動し直す) たびに、そのファイルの末尾の書きかけのレコード
    (40 バイトに足りない部分) を切り落とすので、強制終了したあとも続けて追記できる。
    集めた局面は psv_rescore.py tree.w*.psv で探索し直す。
    書き出す局面の選び方 (パッチを当てたやねうら王の USI オプション SearchTreeSampleMode):
      Random     本家と同じ。評価関数を呼んだ局面 (静止探索を含む) を、それぞれ確率 SearchTreeSampleRate で書き出す
      DepthLeaf  go depth N の探索の最後の反復で N 手先に来た局面 (王手の局面を除く) から、1 回の探索につき
                 最大 SearchTreeSamplePerSearch 局面 (既定 1、0 なら全部) を無作為に選んで書き出す。
                 SearchTreeSampleRate はその探索で書き出すかどうかの確率 (1 なら毎回)。
                 候補の絞り込みと選び方 (DepthLeaf だけ):
                   SearchTreeSampleMaxStatic=V   静的評価値の絶対値が V を超える局面は選ばない (0 = 制限なし)
                   SearchTreeSampleQuiet=true    手番側に得をする駒取り (SEE > 0) がある局面は選ばない
                   SearchTreeSampleWeight=Balanced  勝率 p = sigmoid(静的評価値 / SearchTreeSampleBalanceScale)
                                                 として p(1-p) に比例して選ぶ (互角に近い局面ほど選ばれやすい)
                   SearchTreeSampleRoot=BestMove その探索で bestmove にした root の手の先の局面だけから選ぶ
                 例: --analysis-depth 8 --option SearchTreeSampleMode=DepthLeaf --option SearchTreeSampleRate=1
                 なら、解析の探索 1 回につき 8 手先の局面を 1 つ書き出す
    --tree-sample-searches: どの探索で集めるか。analysis = 解析の探索 (本筋の解析・枝分かれ局面の解析・
      --output-better の子局面の解析。どれも --analysis-* の思考量) だけ、all = 対局・序盤の MultiPV を含むすべて。
      既定の auto は、DepthLeaf なら analysis、Random なら all (以前と同じ)。対局の探索の間は
      SearchTreeSampleRate を 0 にして止める (止めたり戻したりするのは切り替わるときだけ)。
    --tree-sample-{rate,per-search,root}-{main,branch,better}: 本筋の解析・枝分かれ局面の解析・--output-better の
      子局面の解析のそれぞれで、SearchTreeSampleRate (0〜1)・SearchTreeSamplePerSearch (0 以上)・
      SearchTreeSampleRoot (All / BestMove) を変える (PerSearch と Root は DepthLeaf だけ)。探索の前に、値が変わる
      ときだけ setoption を送る。指定のない種類と、解析以外の探索は --option の値。
      例: --tree-sample-rate-main 0.5 --tree-sample-per-search-better 3 --tree-sample-root-better BestMove なら、
      本筋は半分の探索だけから 1 局面ずつ、better は毎回 3 局面まで、指さなかった良い手の先を双方が最善で進めた局面から選ぶ

必要なもの: Python 3.15 (3.10 以降なら動く)。cshogi (``pip install cshogi``) が入っていれば盤面処理に自動で使う
(合法手・千日手・PackedSfen の処理が約 50 倍速い)。入っていなければ標準ライブラリだけの純 Python 実装で動く。
PyPI の cshogi は AVX2 前提でビルドされているので、AVX2 のない CPU (Sandy Bridge など) では
cshogi パッチの setup.py (CSHOGI_MARCH=native が既定) でソースからビルドしたものを使う。
"""

from __future__ import annotations

import argparse
import collections
import glob
import itertools
import json
import logging
import math
import os
import random
import struct
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Literal

try:  # 入っていれば盤面処理に使う (なくても動く)
    import cshogi
    import numpy as np
except ImportError:
    cshogi = None

log = logging.getLogger("yo_selfplay_psv")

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

PSV_STRUCT = struct.Struct("<32shHHbB")  # sfen, score, move, gamePly, game_result, padding
assert PSV_STRUCT.size == 40


class EngineError(RuntimeError):
    pass


class EngineTimeout(EngineError):
    pass


# ---------------------------------------------------------------------------
# 評価値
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
        |Value| = ceil(|cp| * PawnValue / 100)。以前の切り捨て (|cp| * 90 // 100) は
        8 割以上の局面で元の値より 1 小さくなっていた (例: Value 10283 → cp 11425 → 10282)。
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


# ---------------------------------------------------------------------------
# USI エンジン
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class GoResult:
    bestmove: str
    score: Score | None  # bestmove 直前の最終評価値 (bound なしを優先)
    elapsed: float = 0.0  # go を送ってから bestmove が届くまでの秒数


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
                [str(path)],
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

        self.usi_options: set[str] = set()  # usi に対してエンジンが返したオプション名
        try:
            self.send("usi")
            self.deadline = time.monotonic() + 60
            try:
                while True:
                    toks = self._read().split()
                    if toks[:1] == ["usiok"]:
                        break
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
        # 探索木の局面の収集のメッセージ (ファイルを開けない・書けない、Rate が不正) は "Error" を含まないが、
        # 見落とすと黙って何も集まらないので表示する
        if ("Error" in line and (line.startswith("info string") or line.startswith("Error"))) or \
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
                    return GoResult(toks[1], self._last_score(infos), max(0.0, self.last_time - t_go))
        finally:
            self.deadline = None

    def _last_score(self, infos: list[str]) -> Score | None:
        """info 行のうち最後の評価値 (prefer_exact なら bound なしの最後のもの、なければ最後のもの)。"""
        last_any: Score | None = None
        for line in reversed(infos):
            sc = parse_info_score(line)
            if sc is None:
                continue
            if not self.prefer_exact or sc.bound is None:
                return sc
            if last_any is None:
                last_any = sc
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


# 探索木の局面の収集 (ENABLE_SEARCH_TREE_SAMPLING 付きのやねうら王) の USI オプション
SAMPLE_FILE_OPT = "SearchTreeSampleFile"
SAMPLE_RATE_OPT = "SearchTreeSampleRate"
SAMPLE_MODE_OPT = "SearchTreeSampleMode"  # パッチを当てたやねうら王だけ (Random / DepthLeaf)
SAMPLE_PER_SEARCH_OPT = "SearchTreeSamplePerSearch"  # 同上
SAMPLE_ROOT_OPT = "SearchTreeSampleRoot"  # All / BestMove (2026-12-23 の追加パッチから)
# DepthLeaf の候補の絞り込みと選び方 (同上。(名前, 既定値))
SAMPLE_LEAF_OPTS = (("SearchTreeSampleMaxStatic", "0"), ("SearchTreeSampleQuiet", "false"),
                    ("SearchTreeSampleWeight", "Uniform"), ("SearchTreeSampleBalanceScale", "600"),
                    (SAMPLE_ROOT_OPT, "All"))
SAMPLE_KINDS = (("main", "本筋"), ("branch", "枝分かれ"), ("better", "better"))  # --tree-sample-*-<種類>
# --tree-sample-<名前>-<種類> で種類ごとに変えられる USI オプション: (名前, USI オプション, --option がないときの値)
SAMPLE_KIND_OPTS = (("rate", SAMPLE_RATE_OPT, "0"), ("per_search", SAMPLE_PER_SEARCH_OPT, "1"),
                    ("root", SAMPLE_ROOT_OPT, "All"))


def sample_by_kind(cfg: argparse.Namespace, sp: "EngineSpec") -> dict[str, dict[str, str]]:
    """--tree-sample-*-<種類>: USI オプション → 探索の種類 → 値。指定のない種類と、解析以外の探索 ("other") は
    --option の値。種類によって値が変わらないオプションは入れない (setoption を送らない)。"""
    opts = dict(sp.options)
    out: dict[str, dict[str, str]] = {}
    for key, name, default in SAMPLE_KIND_OPTS:
        base = opts.get(name, default)
        by = {k: (str(v) if (v := getattr(cfg, f"tree_sample_{key}_{k}")) is not None else base) for k, _ in SAMPLE_KINDS}
        by["other"] = base
        if any(v != base for v in by.values()):
            out[name] = by
    return out


SAMPLE_RECORD = 40


def sample_rate_arg(text: str) -> str:
    """--tree-sample-rate-*: 0 以上 1 以下の数 (エンジンに送るのでそのままの文字列で返す)。"""
    try:
        v = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"0 から 1 の数を指定してください: {text!r}") from None
    if not 0.0 <= v <= 1.0:
        raise argparse.ArgumentTypeError(f"0 から 1 の数を指定してください: {text!r}")
    return text


def nonneg_int_arg(text: str) -> int:
    try:
        v = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"0 以上の整数を指定してください: {text!r}") from None
    if v < 0:
        raise argparse.ArgumentTypeError(f"0 以上の整数を指定してください: {text!r}")
    return v


def sample_file_of(sp: "EngineSpec") -> Path | None:
    """その設定のエンジンが探索木の局面を書き出すファイル (指定がなければ None)。"""
    v = dict(sp.options).get(SAMPLE_FILE_OPT, "")
    return Path(v) if v else None


def sample_mode_of(sp: "EngineSpec") -> str:
    """その設定のエンジンの SearchTreeSampleMode (指定がなければ本家と同じ Random)。"""
    return dict(sp.options).get(SAMPLE_MODE_OPT, "Random")


def sample_all_searches(cfg: argparse.Namespace, sp: "EngineSpec") -> bool:
    """--tree-sample-searches: すべての探索で集めるなら True、解析の探索だけなら False。"""
    if cfg.tree_sample_searches == "auto":
        return sample_mode_of(sp) != "DepthLeaf"
    return cfg.tree_sample_searches == "all"


def per_process_sample_spec(sp: "EngineSpec", wid: int, tag: str) -> tuple["EngineSpec", Path | None]:
    """SearchTreeSampleFile を、エンジンのプロセスごとのファイル名 (tree.w00.psv など) に変えた設定を返す。"""
    base = sample_file_of(sp)
    if base is None:
        return sp, None
    path = base.with_name(f"{base.stem}.w{wid:02d}{tag}{base.suffix}")
    opts = tuple((k, str(path) if k == SAMPLE_FILE_OPT else v) for k, v in sp.options)
    return EngineSpec(sp.path, sp.cwd, opts), path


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


def start_sampling_engine(sp: "EngineSpec", wid: int, tag: str, cfg: argparse.Namespace,
                          io_log: IO[str] | None) -> "UsiEngine":
    """1 つのエンジンを起動する。探索木の局面を集めるなら、プロセスごとのファイルにして末尾を直してから。"""
    name = f"w{wid}{tag}"
    sp, sample_path = per_process_sample_spec(sp, wid, tag)
    if sample_path is not None:
        repair_sample_tail(sample_path, name)
    e = UsiEngine(sp.path, sp.cwd, list(sp.options), name, io_log, cfg.go_timeout, cfg.prefer_exact,
                  cfg.priority_flags)
    if sample_path is not None and SAMPLE_FILE_OPT not in e.usi_options:
        e.quit(force=True)
        raise EngineError(f"[{name}] {sp.path} には USI オプション {SAMPLE_FILE_OPT} がありません。"
                          "ENABLE_SEARCH_TREE_SAMPLING 付きでビルドしたやねうら王 (NNUE / SFNN 版) を使ってください")
    opts = dict(sp.options)
    for k in (SAMPLE_MODE_OPT, SAMPLE_PER_SEARCH_OPT, *(name for name, _ in SAMPLE_LEAF_OPTS)):
        if k in opts and k not in e.usi_options:
            e.quit(force=True)
            raise EngineError(f"[{name}] {sp.path} には USI オプション {k} がありません。"
                              "追加パッチ (YaneuraOu-masterX-extra) を当てて ENABLE_SEARCH_TREE_SAMPLING 付きで"
                              "ビルドしたやねうら王を使ってください")
    if sample_path is not None:
        e.sample_rate = opts.get(SAMPLE_RATE_OPT, "0")
        e.sample_all = sample_all_searches(cfg, sp)
        e.sample_by = sample_by_kind(cfg, sp)
        # 起動時の setoption で --option の値を送ってある (--option がなければエンジンの既定値)
        e.sample_sent = {n: opts.get(n, d) for _, n, d in SAMPLE_KIND_OPTS}
        for opt in e.sample_by:
            if opt not in e.usi_options:
                e.quit(force=True)
                raise EngineError(f"[{name}] {sp.path} には USI オプション {opt} がありません "
                                  "(--tree-sample-*-main / -branch / -better に必要)。"
                                  + ("2026-12-23 以降の" if opt == SAMPLE_ROOT_OPT else "")
                                  + "追加パッチ (YaneuraOu-masterX-SearchTreeSample) を当てて ENABLE_SEARCH_TREE_SAMPLING 付きで"
                                    "ビルドしたやねうら王を使ってください")
    return e


@dataclass(frozen=True, slots=True)
class EngineSpec:
    """1 つのエンジンの起動設定。先手用と後手用が同じなら 1 プロセスを共有する。"""

    path: Path
    cwd: Path
    options: tuple[tuple[str, str], ...]


# BLACK → --engine-black 側の設定のエンジン, WHITE → --engine-white 側の設定のエンジン
# (先後が同じ設定なら 1 つを共有する)。どちらが先手を指すかは Game.seat で決まる
Engines = dict[int, "UsiEngine"]


def unique_engines(engines: Engines) -> list[UsiEngine]:
    return list({id(e): e for e in engines.values()}.values())


def start_engines(cfg: argparse.Namespace, wid: int, io_log: IO[str] | None) -> Engines:
    specs: dict[int, EngineSpec] = cfg.engine_specs
    if not cfg.separate_engines:
        e = start_sampling_engine(specs[BLACK], wid, "", cfg, io_log)
        return {BLACK: e, WHITE: e}
    engines: Engines = {}
    try:
        for side, tag in ((BLACK, "b"), (WHITE, "w")):
            engines[side] = start_sampling_engine(specs[side], wid, tag, cfg, io_log)
    except EngineError:
        quit_engines(engines, force=True)
        raise
    return engines


def quit_engines(engines: Engines, force: bool = False) -> None:
    for e in unique_engines(engines):
        e.quit(force=force)


# ---------------------------------------------------------------------------
# 将棋の盤面 (純 Python 実装。CPU 命令セットに依存する拡張モジュールを使わない)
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
# .pack (BulletOu の progress-train などが読む、対局単位の棋譜)
# ---------------------------------------------------------------------------
# 1 局の形式 (すべて little endian。BulletOu の crates/bulletou_lib/src/value/loader/shogipack.rs が読む):
#   start_flag  u8      1 = 平手の初期局面から / 0 = 任意の局面から
#   (0 のとき)  HuffmanCodedPos 32 bytes (cshogi / Apery の HCP) + game_ply u16
#   ⚠ ここでは平手から始まる対局も常に 0 (HCP) で書く。本家の BulletOu の .pack の読み込み (shogipack.rs の
#      MiniPosition::hirate()) は、1 (平手) の初期局面の角と飛車が入れ替わっているため。
#      (BulletOu パッチでは直してあるが、どちらの BulletOu でも正しく読めるように 0 で書く)
#   (指し手の数だけ) move u16 (cshogi の move16) + eval i16 (その局面の手番側から見た評価値。PSV の score と同じ)
#   終局マーカー u16    from == to の move16。下位 7 bit が勝敗 (0 = 引き分け, 1 = 先手勝ち, 2 = 後手勝ち)
#   reason      u8      終局理由 (PACK_REASON。BulletOu は読み飛ばす)
# 局面は「指し手を指した局面」だけが入る。resign / win (入玉宣言) / 時間切れの局面は指し手がないので入らない。
# PSV に書かなかった局面 (評価値が決まらない局面、--min-ply など) も、指し手をつなぐために入れ、
# eval は PACK_NO_SCORE にする (BulletOu の score_drop_abs (例: 31753) で除かれる値)。

PACK_NO_SCORE = 32002  # やねうら王の VALUE_NONE
PACK_REASON = {"mate": 1, "resign": 2, "declaration": 3, "repetition": 4, "perpetual_check": 5,
               "max_moves": 6, "time_loss": 7}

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


def pack_end_marker(winner: int | None, reason: str) -> bytes:
    """終局マーカー (u16) と終局理由 (u8)。"""
    result = 0 if winner is None else (1 if winner == BLACK else 2)
    return struct.pack("<HB", result | (result << 7), PACK_REASON.get(reason, 0))


# ---------------------------------------------------------------------------
# 対局
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class PlyRecord:
    """エンジンが手番を持って思考した 1 局面。"""

    move_index: int  # base 局面からこの局面までの手数 (moves の先頭何手か)
    game_ply: int
    turn: int  # BLACK / WHITE
    in_check: bool
    psfen: bytes  # PackedSfen 32 bytes
    move_usi: str  # この局面で指された手 ("resign"/"win" も含む)
    move16: int  # やねうら王 Move16 (resign/win のときは 0)
    play: Score | None = None
    analyses: list[Score | None] = field(default_factory=list)  # 解析 1 回目, 2 回目, ... の評価値
    play_by: int = BLACK  # 対局時の評価値を出したエンジン (BLACK=--engine-black 側 / WHITE=--engine-white 側)
    analysis_by: list[int] = field(default_factory=list)  # 解析ごとの評価値を出したエンジン
    analysis_moves: list[str] = field(default_factory=list)  # 解析ごとの最善手 (--output-better で使う)
    is_random: bool = False  # 序盤のランダムな手を指した局面 (--record-random-moves で書き出すもの)
    elapsed_ms: int | None = None  # 対局時にこの局面で使った時間 (ミリ秒)
    bucket: int = -1  # 出力バケット (king_bucket)


@dataclass(slots=True)
class GameResult:
    winner: int | None  # BLACK / WHITE / None(引き分け)
    reason: str


@dataclass(slots=True)
class Game:
    base: str  # "startpos" または "sfen ..."
    start_ply: int = 1  # base 局面の手数 (平手初期局面 = 1)
    moves: list[str] = field(default_factory=list)
    records: list[PlyRecord] = field(default_factory=list)
    result: GameResult | None = None
    # (先手を指すエンジン, 後手を指すエンジン)。BLACK=--engine-black 側の設定, WHITE=--engine-white 側の設定。
    # --swap-colors で入れ替えた局は (WHITE, BLACK)
    seat: tuple[int, int] = (BLACK, WHITE)
    opening_key: bytes | None = None  # ランダム手を指し終えた局面の PackedSfen (序盤の種類を数える)
    opening_log10: float = 0.0  # ランダム手の候補数の積の log10 (この対局の序盤が何通りの中から選ばれたか)

    def position_cmd(self, n_moves: int) -> str:
        if n_moves == 0:
            return f"position {self.base}"
        return f"position {self.base} moves {' '.join(self.moves[:n_moves])}"


def parse_start_line(line: str) -> tuple[str, list[str]]:
    """開始局面ファイルの 1 行を (base, 初期手順) に分解する。

    受け付ける形式:
      ``startpos [moves ...]`` / ``sfen <sfen> [moves ...]`` /
      ``position ...`` (上記の前に position が付いたもの) / sfen 文字列そのもの
    """
    toks = line.split()
    if toks and toks[0] == "position":
        toks = toks[1:]
    if not toks:
        raise ValueError("空行")
    if toks[0] == "startpos":
        base, rest = "startpos", toks[1:]
    elif toks[0] == "sfen":
        if len(toks) < 5:
            raise ValueError(f"sfen が不完全: {line!r}")
        base, rest = "sfen " + " ".join(toks[1:5]), toks[5:]
    else:
        if len(toks) < 4:
            raise ValueError(f"解釈できない行: {line!r}")
        base, rest = "sfen " + " ".join(toks[0:4]), toks[4:]
    if rest and rest[0] == "moves":
        rest = rest[1:]
    elif rest:
        raise ValueError(f"解釈できない行: {line!r}")
    while rest and rest[-1] in ("resign", "win", "draw", "rep_draw", "timeout"):  # ShogiGUI の sfen の終局の語
        rest = rest[:-1]
    return base, rest


_DROP_LETTERS = frozenset("PLNSGBR")


def cshogi_legal_usi(b, usi: str) -> int:
    """USI の指し手が cshogi の盤 b の合法手 (legal_moves = LegalAll) なら cshogi の指し手、そうでなければ 0。

    cshogi の move_from_usi / is_legal は、升の範囲・駒の有無・利き・自玉の安全・二歩・打ち歩詰め・王手の回避は
    調べるが、行き所のない駒の不成 (1 段目への歩の不成など)・行き所のない駒打ち・成れない成り (金や成駒の成り、
    敵陣に関係しない成り) は調べない。それらをここで調べる。
    以前は legal_moves から Python の集合を作って調べていたが (1 手あたり約 20 μs)、それと同じ判定を約 1/10 の時間で行う。
    全局面の全指し手 (盤上の移動・成り・駒打ちの全組み合わせ 13,608 通り × 800 局面) で以前の判定と一致することを確かめてある。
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


# ---------------------------------------------------------------------------
# 出力バケット (BulletOu の ShogiKingRankBucket<9> と同じ。crates/bulletou_lib/src/game/outputs.rs)
# ---------------------------------------------------------------------------
# 玉の「進み具合」 adv = 自陣の最下段から数えた段 (0 = 自陣の 1 段目 ... 8 = 敵陣の 1 段目)。
# 3 段ずつに分け、自陣 (adv 0-2) = 2, 中段 (3-5) = 1, 敵陣 (6-8) = 0 として
#   bucket = 3 * g(手番側の玉) + g(相手の玉)
# 両玉が自陣にいる局面が bucket 8 (ふつうの局面のほとんど)。


def king_adv(sq: int, c: int) -> int:
    r = sq % 9  # 0 = 一段目
    return 8 - r if c == BLACK else r


def bucket_from_adv(adv_stm: int, adv_opp: int) -> int:
    return 3 * (2 - adv_stm // 3) + (2 - adv_opp // 3)


def king_bucket(board: Board) -> int:
    """局面の出力バケット 0-8 (玉がない局面は -1)。"""
    stm = board.turn
    s, o = board.king_sq(stm), board.king_sq(1 - stm)
    if s < 0 or o < 0:
        return -1
    return bucket_from_adv(king_adv(s, stm), king_adv(o, 1 - stm))


def transpose_bucket(b: int) -> int:
    """手番が入れ替わったときのバケット (玉が動かなければ、1 手指した後の局面のバケットはこれになる)。"""
    return (b % 3) * 3 + b // 3


def parse_buckets(s: str) -> frozenset[int]:
    """'0-7' / '0,1,3' / '0-3,6' を バケット番号の集合にする。"""
    out: set[int] = set()
    try:
        for part in s.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                a, b = (int(x) for x in part.split("-", 1))
            else:
                a = b = int(part)
            if not (0 <= a <= b <= 8):
                raise ValueError
            out.update(range(a, b + 1))
    except ValueError:
        raise argparse.ArgumentTypeError(f"0〜8 のバケット番号を '0-7' や '0,1,3' の形で指定してください: {s!r}") from None
    if not out:
        raise argparse.ArgumentTypeError(f"バケットが空です: {s!r}")
    return frozenset(out)


@dataclass(slots=True)
class RepetitionTracker:
    """正規の千日手 (同一局面 4 回) と連続王手の千日手を判定する。"""

    keys: list[bytes | int] = field(default_factory=list)
    checks: list[bool] = field(default_factory=list)  # その局面で手番側が王手されているか
    turns: list[int] = field(default_factory=list)
    count: dict[bytes | int, int] = field(default_factory=dict)
    first: dict[bytes | int, int] = field(default_factory=dict)

    def add(self, board: Board) -> GameResult | None:
        key = board.key()
        idx = len(self.keys)
        self.keys.append(key)
        self.checks.append(board.in_check())
        self.turns.append(board.turn)
        self.count[key] = self.count.get(key, 0) + 1
        self.first.setdefault(key, idx)
        if self.count[key] < 4:
            return None
        # 1 回目の出現から今回までの間に、片方の指し手がすべて王手なら、その側の負け。
        start = self.first[key]
        perpetual = {BLACK: True, WHITE: True}
        for i in range(start + 1, idx + 1):
            mover = 1 - self.turns[i]  # 局面 i に至る手を指した側
            if not self.checks[i]:
                perpetual[mover] = False
        if perpetual[BLACK] != perpetual[WHITE]:
            loser = BLACK if perpetual[BLACK] else WHITE
            return GameResult(1 - loser, "perpetual_check")
        return GameResult(None, "repetition")


def make_record(board: Board, move_index: int) -> PlyRecord:
    return PlyRecord(
        move_index=move_index,
        game_ply=board.ply,
        turn=board.turn,
        in_check=board.in_check(),
        psfen=board.pack(),
        move_usi="",
        move16=0,
        bucket=king_bucket(board),
    )


def play_game(engines: Engines, cfg: argparse.Namespace, rng: random.Random,
              start_lines: list[str], seat: tuple[int, int] = (BLACK, WHITE), game_no: int = 0) -> Game:
    if start_lines:
        if cfg.startpos_order == "random":
            line = rng.choice(start_lines)
        elif cfg.startpos_order == "cycle":  # 局番号の順に 1 行ずつ使う (各局面をほぼ同じ局数ずつ指す)
            line = start_lines[game_no % len(start_lines)]
        else:
            line = start_lines[0]
        base, prefix = parse_start_line(line)
    else:
        base, prefix = "startpos", []

    board = make_board(base, cfg.board_impl)
    game = Game(base=base, start_ply=board.ply, seat=seat)
    rep = RepetitionTracker()
    rep.add(board)

    def push(usi: str, error: type[Exception], what: str) -> int:
        mv16 = board.push_usi(usi)
        if mv16 is None:
            raise error(f"{what}: {usi} (局面 {board.sfen()})")
        game.moves.append(usi)
        return mv16

    rook_moved = [False, False]  # 開始局面ファイルの手順とランダム手で、その手番側が飛車を動かしたか

    def moved_piece_type(usi: str) -> int:
        """盤上の駒を動かす手ならその駒種 (成る前)、駒打ちなら 0。"""
        return 0 if usi[1] == "*" else board.piece_at(usi_to_sq(usi[0], usi[1])) & 15

    def push_and_check(usi: str) -> GameResult | None:
        if moved_piece_type(usi) == ROOK:
            rook_moved[board.turn] = True
        push(usi, ValueError, "開始局面の手順に非合法手があります")
        return check_end()

    def check_end() -> GameResult | None:
        if not board.has_legal_move():  # 詰み (指した側の勝ち)
            return GameResult(1 - board.turn, "mate")
        r = rep.add(board)
        if r is not None:
            return r
        if board.ply > cfg.max_moves:
            return GameResult(None, "max_moves")
        return None

    # 開始局面ファイルの手順とランダム手 (これらの局面は教師データに含めない)
    for usi in prefix:
        if (r := push_and_check(usi)) is not None:
            raise ValueError(f"開始局面の手順中に終局しました: {r.reason}")

    # 対局の準備 (MultiPV のランダム手でエンジンを使うので、ランダム手より前に行う)
    for e in unique_engines(engines):
        e.new_game(cfg.isready_each_game)

    lo, hi = cfg.random_opening_ply
    for _ in range(rng.randint(lo, hi)):
        legal = sorted(board.legal_usi())  # 並べ替えて、盤面処理の実装によらず同じ seed で同じ序盤にする
        if cfg.random_opening_pieces == "pawn-rook":
            # 歩と飛車の移動だけ (駒打ちは除く)。一度飛車を動かした側は歩だけ
            allowed = (PAWN,) if rook_moved[board.turn] else (PAWN, ROOK)
            legal = [u for u in legal if moved_piece_type(u) in allowed]
        elif cfg.random_opening_pieces == "multipv":
            # エンジンの MultiPV の上位のうち、最善手から --random-multipv-diff 以内の手だけを候補にする
            cands = engines[seat[board.turn]].go_multipv(
                game.position_cmd(len(game.moves)), cfg.random_multipv_go_args, cfg.random_multipv)
            legal_set = set(legal)
            vals = [(mv, sc, sc.to_value("cp")) for mv, sc in cands if mv in legal_set]
            if vals:
                top = max(v for _, _, v in vals)
                legal = [mv for mv, _, v in vals if v >= top - cfg.random_multipv_diff]
            else:
                legal = []
            if legal and cfg.record_random_moves:
                # MultiPV のランダム手は自然な手なので、その局面も教師に入れる (評価値は MultiPV 1 位の値)。
                # 解析 (--analysis-passes) でも、ほかの局面と同じく評価値を取り直す
                usi = rng.choice(legal)
                game.opening_log10 += math.log10(len(legal))
                rec = make_record(board, len(game.moves))
                rec.play_by = seat[board.turn]
                rec.play = vals[0][1]
                rec.move_usi = usi
                rec.is_random = True
                if moved_piece_type(usi) == ROOK:
                    rook_moved[board.turn] = True
                rec.move16 = push(usi, ValueError, "MultiPV のランダム手が非合法手です")
                game.records.append(rec)
                if (r := check_end()) is not None:
                    game.result = r
                    return game
                continue
        if not legal:  # 指せる手がない (王手されているなど) ときは、ランダム手をここで打ち切ってエンジンに任せる
            break
        game.opening_log10 += math.log10(len(legal))
        r = push_and_check(rng.choice(legal))
        if r is not None:
            game.result = r
            return game

    if not board.has_legal_move():  # 開始局面がすでに詰んでいる (以降は check_end が手ごとに判定する)
        game.result = GameResult(1 - board.turn, "mate")
        return game
    game.opening_key = board.pack()  # ランダム手を指し終えた局面 (序盤の種類を数えるため)

    # 持ち時間制・フィッシャールールの残り時間 (ミリ秒)。[先手, 後手] で、エンジンではなく手番に付く
    remain = [cfg.clock[1], cfg.clock[1]] if cfg.clock else None

    while True:
        rec = make_record(board, len(game.moves))
        rec.play_by = seat[board.turn]
        turn = board.turn
        if remain is None:
            go_cmd, allowed = cfg.play_go_args, None
        else:
            go_cmd, allowed = clock_go_args(cfg.clock, remain, turn)
        res = engines[rec.play_by].go(game.position_cmd(len(game.moves)), go_cmd,
                                      extra_wait=0.0 if allowed is None else allowed / 1000)
        rec.play = res.score
        rec.elapsed_ms = round(res.elapsed * 1000)
        if remain is not None:
            assert allowed is not None
            if rec.elapsed_ms > allowed + cfg.clock_margin:  # 時間切れ負け (指し手は盤に反映しない)
                rec.move_usi = "timeout"
                game.records.append(rec)
                game.result = GameResult(1 - turn, "time_loss")
                return game
            mode, _, extra = cfg.clock
            remain[turn] = max(0, remain[turn] - rec.elapsed_ms)  # 秒読みは使わなかった分を持ち越さない
            if mode == "fischer":
                remain[turn] += extra
        rec.move_usi = res.bestmove

        if res.bestmove == "resign":
            game.records.append(rec)
            game.result = GameResult(1 - board.turn, "resign")
            return game
        if res.bestmove == "win":  # 入玉宣言勝ち (判定はエンジンの EnteringKingRule に従う)
            game.records.append(rec)
            game.result = GameResult(board.turn, "declaration")
            return game

        rec.move16 = push(res.bestmove, EngineError, "エンジンが非合法手を返しました")
        game.records.append(rec)

        if (r := check_end()) is not None:
            game.result = r
            return game


def clock_go_args(clock: tuple[str, int, int], remain: list[int], turn: int) -> tuple[str, int]:
    """持ち時間制・フィッシャールールの go 引数と、手番側がこの手に使ってよい時間 (ミリ秒) を返す。"""
    mode, _, extra = clock
    b, w = remain
    if mode == "byoyomi":
        return f"btime {b} wtime {w} byoyomi {extra}", remain[turn] + extra
    return f"btime {b} wtime {w} binc {extra} winc {extra}", remain[turn]


# ---------------------------------------------------------------------------
# 入力 PSV の対局 (--input-psv)
# ---------------------------------------------------------------------------
# kifu_convert.py などで作った未シャッフルの PSV は、1 局の局面が手数の順に並んでいる。
# レコードの局面にそのレコードの指し手を指した局面が次のレコードの局面と同じで、gamePly が 1 増えていれば
# 同じ対局、そうでなければ次の対局とみなして 1 局ずつ切り出し、対局の代わりにする。


@dataclass(slots=True)
class InputGame:
    """入力 PSV から切り出した 1 局。"""

    no: int  # 入力の中の対局番号 (0 から。--kifu-out の "game" にも使う)
    start: int  # 最初のレコードの通し番号 (入力ファイルをすべて続けたときの位置)
    base: str  # 最初のレコードの局面 ("startpos" または "sfen ...")
    moves: list[str] = field(default_factory=list)  # 各レコードの指し手 (最後のレコードに指し手がなければ 1 つ少ない)
    scores: list[int] = field(default_factory=list)  # 各レコードの score 欄
    winner: int | None = None
    reason: str = "unknown"

    @property
    def end(self) -> int:
        return self.start + len(self.scores)


class PsvGameReader:
    """未シャッフルの PSV を先頭から順に読み、1 局ずつ InputGame を返す (全体をメモリに読まない)。

    start_record / start_game: 途中から読むときの開始位置 (対局の先頭のレコードであること) と、その対局の番号。
    """

    CHUNK = 1 << 16  # 1 回に読むレコード数

    def __init__(self, paths: list[Path], start_record: int = 0, start_game: int = 0) -> None:
        self.paths = paths
        self.counts = [p.stat().st_size // PSV_STRUCT.size for p in paths]
        self.total = sum(self.counts)
        self.start_record = start_record
        self.next_no = start_game
        self.games = 0  # 切り出した対局の数 (この実行で読んだ分)
        self.records = 0  # 読んだレコードの数 (この実行で読んだ分)
        self.splits = 0  # gamePly は続いているのに局面がつながらなかったので、別の対局にした数
        self.illegal = 0  # 指し手が非合法・読めなかったので、そのレコードで対局を打ち切った数
        self.result_mismatch = 0  # 勝敗の欄が同じ対局の前のレコードと食い違ったレコードの数
        self._it = self._games()

    def __iter__(self) -> "PsvGameReader":
        return self

    def __next__(self) -> InputGame:
        return next(self._it)

    def _records(self):
        """(通し番号, PackedSfen, score, move, gamePly, game_result) を start_record から順に返す。"""
        index = 0
        for path, n in zip(self.paths, self.counts):
            if index + n <= self.start_record:
                index += n
                continue
            skip = max(0, self.start_record - index)
            with open(path, "rb") as f:
                f.seek(skip * PSV_STRUCT.size)
                left = n - skip
                index += skip
                while left > 0:
                    cnt = min(self.CHUNK, left)
                    buf = f.read(cnt * PSV_STRUCT.size)
                    cnt = len(buf) // PSV_STRUCT.size  # 読んでいる間にファイルが短くなったとき
                    if cnt == 0:
                        break
                    for sf, score, move, ply, result, _ in PSV_STRUCT.iter_unpack(buf[:cnt * PSV_STRUCT.size]):
                        yield index, sf, score, move, ply, result
                        index += 1
                    left -= cnt

    def _games(self):
        board = cshogi.Board()
        buf = np.zeros(32, dtype=np.uint8)
        cur: InputGame | None = None
        moved = False  # cur の最後のレコードの指し手を board に指してあるか
        last_ply = 0
        for index, sf, score, move, ply, result in self._records():
            self.records += 1
            if cur is not None:
                cont = False
                if moved and ply == last_ply + 1:
                    board.to_psfen(buf)
                    cont = buf.tobytes() == sf
                    if not cont:
                        self.splits += 1
                if not cont:
                    yield self._finish(cur, board, moved)
                    cur = None
            if cur is None:
                board.set_psfen(np.frombuffer(sf, dtype=np.uint8))
                parts = board.sfen().split()
                parts[3] = str(max(1, ply))  # PackedSfen には手数がないので、gamePly を局面の手数にする
                sfen = " ".join(parts)
                board.set_sfen(sfen)
                cur = InputGame(no=self.next_no, start=index, base="startpos" if sfen == START_SFEN else "sfen " + sfen)
                self.next_no += 1
                turn = board.turn
                cur.winner = None if result == 0 else (turn if result > 0 else 1 - turn)
            elif (0 if cur.winner is None else (1 if cur.winner == board.turn else -1)) != result:
                self.result_mismatch += 1
            cur.scores.append(score)
            moved = illegal = False
            if move:
                usi = cshogi.move_to_usi(board.move_from_move16(move16_to_cshogi(move)))
                m = cshogi_legal_usi(board, usi)
                if m:
                    board.push(m)
                    cur.moves.append(usi)
                    moved = True
                    last_ply = ply
                else:
                    self.illegal += 1
                    illegal = True
            if not moved:  # 指し手のないレコード (投了・宣言勝ちの局面など) か、非合法手: この対局はここまで
                yield self._finish(cur, board, False, illegal)
                cur = None
        if cur is not None:
            yield self._finish(cur, board, moved)

    def _finish(self, game: InputGame, board, moved: bool, illegal: bool = False) -> InputGame:
        """終局理由を決める。board は、moved なら最後の手を指した後の局面、そうでなければ最後のレコードの局面。

        PSV には終局理由がないので、勝敗と最後の局面から推し量る (.pack の終局理由と --kifu-out の "reason" に使う)。
        """
        self.games += 1
        if illegal:
            game.reason = "unknown"
        elif moved and board.is_game_over():
            game.reason = "mate"
        elif game.winner is None:
            # 最後の手で同じ局面が現れていれば千日手 (最大手数・持将棋などは分からない)
            game.reason = "repetition" if moved and board.is_draw() == cshogi.REPETITION_DRAW else "unknown"
        elif game.winner != board.turn:
            game.reason = "resign"  # 負けた側の手番で終わっている
        else:
            game.reason = "declaration"  # 勝った側の手番で終わっている (入玉宣言勝ちとみなす)
        return game


def score_from_psv(v: int) -> Score:
    """入力 PSV の score 欄を Score にする (--input-score play)。詰みの範囲の値は詰みの手数に戻す。"""
    if abs(v) >= VALUE_MATE_IN_MAX_PLY:
        return Score("mate", f"{'-' if v < 0 else '+'}{VALUE_MATE - abs(v)}")
    return Score("psv", str(v))


def input_game(engines: Engines, spec: InputGame, cfg: argparse.Namespace) -> Game:
    """入力 PSV の 1 局を、対局を終えた Game と同じ形にする (解析・枝分かれなどは対局と同じ関数を使う)。

    --input-score play なら、PSV の評価値を対局時の評価値 (rec.play) にする。ただし 1 局の評価値が
    すべて 0 (kifu_convert.py --drop-scores などで作ったもの) なら評価値がないものとして使わない。
    """
    board = make_board(spec.base, cfg.board_impl)
    game = Game(base=spec.base, start_ply=board.ply)
    use_score = cfg.input_score == "play" and any(spec.scores)
    for e in unique_engines(engines):
        e.new_game(cfg.isready_each_game)
    for i, score in enumerate(spec.scores):
        rec = make_record(board, i)
        rec.play_by = game.seat[board.turn]
        if use_score:
            rec.play = score_from_psv(score)
        if i < len(spec.moves):
            usi = spec.moves[i]
            mv16 = board.push_usi(usi)
            if mv16 is None:
                raise ValueError(f"入力 PSV の対局 {spec.no} の指し手が非合法です: {usi} (局面 {board.sfen()})")
            rec.move_usi = usi
            rec.move16 = mv16
            game.moves.append(usi)
        else:  # 指し手のない最後の局面 (自己対局の投了・宣言勝ちの局面と同じ書き方にする)
            rec.move_usi = {"resign": "resign", "declaration": "win"}.get(spec.reason, "")
        game.records.append(rec)
    game.result = GameResult(spec.winner, spec.reason)
    return game


def analyze_game(engines: Engines, game: Game, go_args: str, use_book: bool, passes: int,
                 order: str = "alternate", by: str = "mover") -> None:
    """対局で使った置換表を残したまま (isready を送らずに)、棋譜を passes 回解析する。

    order:
      alternate  奇数回目 (1, 3, 5, ...) は終局側 → 開始局面、偶数回目 (2, 4, ...) は開始局面 → 終局側
      backward   毎回 終局側 → 開始局面
      forward    毎回 開始局面 → 終局側
    by (どのエンジンで解析するか):
      mover  その局面の手番側のエンジン (その局面で実際に手を指したエンジン)
      black  すべて --engine-black 側の設定のエンジン (--swap-colors で後手を指した局でも同じ)
      white  すべて --engine-white 側の設定のエンジン
    置換表は次の対局開始時 (new_game の isready。--no-isready-each-game なら消さない) までクリアしない。
    """
    if passes <= 0 or not game.records:
        return

    def side_of(rec: PlyRecord) -> int:
        return game.seat[rec.turn] if by == "mover" else (BLACK if by == "black" else WHITE)

    if not use_book:
        # 定跡にヒットすると探索せずに定跡の評価値が返るため、解析中は定跡を切る。
        # やねうら王は USI_OwnBook を probe のたびに参照するので isready は不要。
        used = {side_of(rec) for rec in game.records}
        for e in unique_engines({side: engines[side] for side in used}):
            e.set_book("false")
    for n in range(1, passes + 1):
        backward = order == "backward" or (order == "alternate" and n % 2 == 1)
        records = reversed(game.records) if backward else game.records
        for rec in records:
            side = side_of(rec)
            res = engines[side].go(game.position_cmd(rec.move_index), go_args, tree_sample="main")
            rec.analyses.append(res.score)
            rec.analysis_by.append(side)
            rec.analysis_moves.append(res.bestmove)


@dataclass(slots=True)
class BranchRecord:
    """本筋から 1 手だけ別の手を指した局面 (--output-branch)。"""

    parent: PlyRecord  # 枝分かれした本筋の局面
    move_usi: str  # 本筋とは別に指した手
    kind: str  # "multipv" (珍しいバケットの局面の MultiPV 上位の手) / "king" (バケットを変える玉の手)
    diff: int  # 最善手との差 (USI の cp)
    rec: PlyRecord  # 指した後の局面 (解析の評価値が入る。move_usi は解析の最善手)


def branch_game(engines: Engines, game: Game, cfg: argparse.Namespace, rng: random.Random) -> list[BranchRecord]:
    """本筋の対局と解析が終わった後に、珍しいバケットの局面から 1 手だけ枝分かれした局面を作って解析する。

    本筋の棋譜・評価値には一切手を加えない (対局も解析も終わってから行い、置換表だけを引き続き使う)。

    枝分かれする局面 (親):
      - 1 手指した後の局面が --branch-buckets のバケットになる局面 (玉を動かさない手なら
        バケットは transpose_bucket で決まる)。MultiPV (--branch-multipv) の上位のうち、
        最善手から --branch-diff 以内で、本筋で指した手以外を候補にする
      - --branch-king-cross: バケットを変える玉の手 (指した後のバケットが --branch-buckets に入るもの) が
        ある局面。その玉の手と本筋の手を searchmoves で読み、その中の最善から --branch-diff 以内の玉の手を候補にする
    本筋の対局時の評価値 (--input-psv では 1 回目の解析の評価値) の絶対値が --branch-max-score を超える局面
    (勝負が決まった局面) は親にしない。
    親は 1 局あたり --branch-max-per-game 局面までランダムに選び、1 局面あたり --branch-per-position 手まで
    (玉の手を優先して) 選ぶ。指した後の局面は本筋と同じ思考量 (--analysis-*) で解析する。
    """
    targets: frozenset[int] = cfg.branch_buckets
    diff_lim = cfg.branch_diff

    def side_of(turn: int) -> int:
        by = cfg.analysis_engine
        return game.seat[turn] if by == "mover" else (BLACK if by == "black" else WHITE)

    by_index = {rec.move_index: rec for rec in game.records}
    board = make_board(game.base, cfg.board_impl)
    parents: list[tuple[PlyRecord, str, bool, list[str]]] = []  # (親, 親の sfen, MultiPV で枝を探すか, 玉の手)
    for i in range(len(game.moves) + 1):
        rec = by_index.get(i)
        # 親の評価値: 対局時の評価値。--input-psv では対局していないので、本筋の 1 回目の解析の評価値
        ref_sc = rec and (rec.play if not cfg.input_psv else (rec.analyses[0] if rec.analyses else None))
        if (rec is not None and rec.move16 and rec.bucket >= 0 and rec.game_ply + 1 >= cfg.min_ply
                and ref_sc is not None and ref_sc.kind == "cp" and not is_superior(ref_sc)
                and (cfg.branch_max_score <= 0 or abs(int(ref_sc.raw)) <= cfg.branch_max_score)):
            rare = transpose_bucket(rec.bucket) in targets
            kmoves: list[str] = []
            if cfg.branch_king_cross:
                stm = board.turn
                adv_opp = king_adv(board.king_sq(1 - stm), 1 - stm)
                for u in board.legal_usi():
                    if u[1] == "*" or board.piece_at(usi_to_sq(u[0], u[1])) & 15 != KING:
                        continue
                    # 指した後は相手の手番になるので、相手の玉が手番側、動かした玉が相手側
                    b = bucket_from_adv(adv_opp, king_adv(usi_to_sq(u[2], u[3]), stm))
                    if b in targets and b != transpose_bucket(rec.bucket):
                        kmoves.append(u)
            if rare or kmoves:
                parents.append((rec, board.sfen(), rare, kmoves))
        if i < len(game.moves):
            if board.push_usi(game.moves[i]) is None:
                raise EngineError(f"枝分かれ用に棋譜を並べ直せません: {game.moves[i]} (局面 {board.sfen()})")
    if not parents:
        return []
    rng.shuffle(parents)
    if cfg.branch_max_per_game > 0:
        parents = parents[:cfg.branch_max_per_game]
    parents.sort(key=lambda p: p[0].move_index)

    if not cfg.analysis_use_book:  # 解析と同じく定跡を切る (analyze_game を通らない --analysis-passes 0 のとき用)
        for e in unique_engines(engines):
            e.set_book("false")

    out: list[BranchRecord] = []
    for rec, sfen, rare, kmoves in parents:
        pos = game.position_cmd(rec.move_index)
        eng = engines[side_of(rec.turn)]
        pool: dict[str, tuple[str, int]] = {}
        ref: int | None = None
        if rare:
            cands = eng.go_multipv(pos, cfg.branch_go_args, cfg.branch_multipv)
            vals = [(mv, sc.to_value("cp")) for mv, sc in cands if sc.kind == "cp" and not is_superior(sc)]
            if vals:
                ref = max(v for _, v in vals)
                for mv, v in vals:
                    if mv != rec.move_usi and v >= ref - diff_lim:
                        pool[mv] = ("multipv", ref - v)
        if kmoves:
            sm = kmoves + ([] if rec.move_usi in kmoves else [rec.move_usi])
            cands = eng.go_multipv(pos, f"{cfg.branch_go_args} searchmoves {' '.join(sm)}", len(sm))
            kv = {mv: sc.to_value("cp") for mv, sc in cands if sc.kind == "cp" and not is_superior(sc)}
            if kv:
                # 基準は読んだ手 (玉の手と本筋の手) の中の最善。浅い探索では本筋の手の評価値がぶれて、
                # 玉の手の方が数千 cp 良く出ることがあるので、本筋の手の値そのものは基準にしない。
                # MultiPV で最善が分かっていれば高い方
                kref = max(kv.values())
                if ref is not None:
                    kref = max(kref, ref)
                for mv in kmoves:
                    if mv in kv and mv != rec.move_usi and kv[mv] >= kref - diff_lim:
                        pool[mv] = ("king", kref - kv[mv])
        if not pool:
            continue
        kings = [mv for mv, (k, _) in pool.items() if k == "king"]
        others = [mv for mv, (k, _) in pool.items() if k != "king"]
        rng.shuffle(kings)
        rng.shuffle(others)
        for mv in (kings + others)[:cfg.branch_per_position]:
            child = make_board("sfen " + sfen, cfg.board_impl)
            if child.push_usi(mv) is None or not child.has_legal_move():
                continue  # 非合法 (エンジンの出力の誤り) / 詰んでいる局面は解析しない
            crec = make_record(child, rec.move_index + 1)
            if crec.bucket not in targets:
                continue
            cpos = pos + (" " if rec.move_index else " moves ") + mv
            cside = side_of(crec.turn)
            best = ""
            for _ in range(cfg.branch_analysis_passes):
                res = engines[cside].go(cpos, cfg.analysis_go_args, tree_sample="branch")
                crec.analyses.append(res.score)
                crec.analysis_by.append(cside)
                best = res.bestmove
            crec.move_usi = best
            if best not in ("resign", "win", ""):
                crec.move16 = child.push_usi(best) or 0
            kind, d = pool[mv]
            out.append(BranchRecord(rec, mv, kind, d, crec))
    return out


@dataclass(slots=True)
class BetterRecord:
    """解析の最善手が本筋で指した手と違った局面から、その最善手を指した局面 (--output-better)。"""

    parent: PlyRecord  # 本筋の局面
    move_usi: str  # 解析の最善手 (本筋で指した手とは違う手)
    rec: PlyRecord  # 指した後の局面 (解析の評価値が入る。move_usi は子局面の解析の最善手)


@dataclass(slots=True)
class BetterStats:
    """--output-better の集計 (1 局分)。手数の帯は BETTER_BANDS。"""

    checked: list[int] = field(default_factory=lambda: [0] * len(BETTER_BANDS))  # 比べた局面
    differed: list[int] = field(default_factory=lambda: [0] * len(BETTER_BANDS))  # 最善手が本筋の手と違った局面


BETTER_BANDS = ((1, 40), (41, 100), (101, 10 ** 9))  # 手数の帯 (表示用)


def band_of(ply: int) -> int:
    return next(i for i, (lo, hi) in enumerate(BETTER_BANDS) if ply <= hi)


def better_game(engines: Engines, game: Game, cfg: argparse.Namespace) -> tuple[list[BetterRecord], BetterStats]:
    """本筋の解析の最後の回の最善手が、本筋で指した手と違った局面から、その最善手を指した局面を作って解析する。

    本筋の棋譜・評価値には一切手を加えない (対局・解析・枝分かれ局面が終わってから行い、置換表だけを引き続き使う)。
    序盤のランダムな手を指した局面 (--record-random-moves で書き出すもの) と、投了・宣言勝ちの局面からは作らない。
    指した後の局面は本筋と同じ思考量 (--analysis-*) で --better-analysis-passes 回解析する。
    """
    def side_of(turn: int) -> int:
        by = cfg.analysis_engine
        return game.seat[turn] if by == "mover" else (BLACK if by == "black" else WHITE)

    stats = BetterStats()
    by_index = {rec.move_index: rec for rec in game.records}
    board = make_board(game.base, cfg.board_impl)
    parents: list[tuple[PlyRecord, str, str]] = []  # (親, 親の sfen, 解析の最善手)
    for i in range(len(game.moves) + 1):
        rec = by_index.get(i)
        if (rec is not None and rec.move16 and not rec.is_random and rec.analysis_moves
                and rec.game_ply + 1 >= cfg.min_ply):
            best = rec.analysis_moves[-1]
            b = band_of(rec.game_ply)
            stats.checked[b] += 1
            if best not in ("resign", "win", "") and best != rec.move_usi:
                stats.differed[b] += 1
                parents.append((rec, board.sfen(), best))
        if i < len(game.moves):
            if board.push_usi(game.moves[i]) is None:
                raise EngineError(f"別の最善手の局面用に棋譜を並べ直せません: {game.moves[i]} (局面 {board.sfen()})")

    if parents and not cfg.analysis_use_book:  # 解析と同じく定跡を切る
        for e in unique_engines(engines):
            e.set_book("false")
    out: list[BetterRecord] = []
    for rec, sfen, mv in parents:
        child = make_board("sfen " + sfen, cfg.board_impl)
        if child.push_usi(mv) is None:
            raise EngineError(f"解析の最善手が非合法手です: {mv} (局面 {sfen})")
        if not child.has_legal_move():
            continue  # 詰んでいる局面は解析しない
        crec = make_record(child, rec.move_index + 1)
        pos = game.position_cmd(rec.move_index)
        cpos = pos + (" " if rec.move_index else " moves ") + mv
        cside = side_of(crec.turn)
        best = ""
        for _ in range(cfg.better_analysis_passes):
            res = engines[cside].go(cpos, cfg.analysis_go_args, tree_sample="better")
            crec.analyses.append(res.score)
            crec.analysis_by.append(cside)
            best = res.bestmove
        crec.move_usi = best
        if best not in ("resign", "win", ""):
            crec.move16 = child.push_usi(best) or 0
        out.append(BetterRecord(rec, mv, crec))
    return out, stats


# ---------------------------------------------------------------------------
# PSV 化
# ---------------------------------------------------------------------------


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


def choose_score(rec: PlyRecord, unit: Literal["internal", "cp"], select: str = "maxabs",
                 scale: float = 600.0, mate_conflict: str = "last",
                 factor: float | tuple[float, float] = 1.0,
                 drop_unconfirmed_mates: bool = True) -> tuple[int | None, str] | None:
    """対局時と全解析時の評価値から PSV に書く 1 つを決める。

    select:
      maxabs  絶対値の最も大きいもの。同値なら後の解析を採用する
      mean    詰みを優先し、詰みがなければ勝率平均 (scale は評価値 → 勝率の係数で、unit の単位)
                - 確定した詰みが片方の向きだけ: その向きの詰みだけで手数を平均する (通常の評価値は使わない)
                - 手番側が詰ます詰みと詰まされる詰みが両方ある: mate_conflict が "last" なら
                  最後に出た詰みを採用、"skip" ならこの局面は書き出さない
                - 確定した詰みがなく、優等局面 / 劣等局面の値 (is_superior) がある: 最後に出たその値
                  (勝率に直せない値なので平均には入れない。採用元は "superior")
                - どちらもない: 全評価値の勝率平均
      mean-analysis  mean と同じだが、対局時の評価値を使わず解析の評価値だけで決める
                (解析で評価値が 1 つも取れなかった局面だけ、対局時の評価値を使う)
      last    最後の解析の評価値 (その解析で評価値が取れなかった局面は、それより前で最後のもの)
    評価値は --score-rescale の倍率 factor を掛けてから選ぶ (scale も換算後の単位で指定する)。
    詰みと優等局面 / 劣等局面の値 (±31753) には倍率を掛けない。
    factor を (先手用エンジンの倍率, 後手用エンジンの倍率) で渡すと、評価値を出したエンジンごとに掛け分ける。
    戻り値は (評価値, 採用元)。採用元は "play" / "analysis1" / ... / "mean" / "mate"
    (詰みの平均) / "conflict:analysis2" など (食い違いで最後の詰みを採用) / "mate_conflict"
    (食い違いで書き出さない。このとき評価値は None)。評価値が 1 つもなければ None。

    drop_unconfirmed_mates (既定 True): 確定しない詰み (is_unconfirmed_mate) を、どの select でも候補から外す。
    以前は mean でこれを ±31xxx として勝率平均に入れていたため、候補がすべて確定しない詰みだと
    平均が上限 1 - 1e-12 に張り付き、±(scale × 27.63) という一定値 (scale≈372 なら ±10282) が
    書き出されていた。その局面は負けた側の手番にも付き、学習の教師として矛盾する。
    外した結果、候補が 1 つも残らなければ (None, "unconfirmed_mate") を返し、局面は書き出さない。
    False にすると以前と同じ動作になる (--keep-unconfirmed-mates)。
    """
    factors = factor if isinstance(factor, tuple) else (factor, factor)
    by = rec.analysis_by + [rec.turn] * (len(rec.analyses) - len(rec.analysis_by))
    candidates = [("play", rec.play, rec.play_by)] + [
        (f"analysis{i}", sc, b) for i, (sc, b) in enumerate(zip(rec.analyses, by), 1)]
    if drop_unconfirmed_mates:
        had_any = any(sc is not None for _, sc, _ in candidates)
        candidates = [(label, None if is_unconfirmed_mate(sc) else sc, b) for label, sc, b in candidates]
        if had_any and all(sc is None for _, sc, _ in candidates):
            return None, "unconfirmed_mate"
    if select == "mean-analysis":
        # 対局時の探索は解析より浅いことが多く、勝敗の当てやすさが落ちるので外す
        if any(sc is not None for _, sc, _ in candidates[1:]):
            candidates = candidates[1:]
        select = "mean"
    scored = [(label, sc) for label, sc, _ in candidates if sc is not None]
    if not scored:
        return None
    values = [(label, score_value(sc, unit, factors[b])) for label, sc, b in candidates if sc is not None]
    if select == "last":
        label, v = values[-1]
        return v, label
    if select == "mean":
        mates = [(label, sc.to_value(unit), sign) for label, sc in scored if (sign := mate_sign(sc))]
        if mates:
            if len({sign for _, _, sign in mates}) == 1:
                vals = [v for _, v, _ in mates]
                return round(sum(vals) / len(vals)), "mate"
            if mate_conflict == "skip":
                return None, "mate_conflict"
            label, v, _ = mates[-1]
            return v, f"conflict:{label}"
        # 優等局面 / 劣等局面の値は勝率に直せないので平均に入れない。詰みと同じく優先し、
        # 最後に出たものをそのまま (倍率を掛けずに) 採用する。学習側の score_drop_abs 31753 で除外される
        superior = [(label, sc.to_value(unit)) for label, sc in scored if is_superior(sc)]
        if superior:
            return superior[-1][1], "superior"
        return winrate_mean([v for _, v in values], scale), "mean"
    best: tuple[int, str] | None = None
    for label, v in values:
        if best is None or abs(v) >= abs(best[0]):
            best = (v, label)
    return best


def game_to_psv(game: Game, cfg: argparse.Namespace) -> tuple[list[bytes], list[dict]]:
    assert game.result is not None
    rows = []
    details = []
    for rec in game.records:
        chosen = choose_score(rec, cfg.score_unit, cfg.score_select, cfg.score_mean_scale, cfg.mate_conflict,
                              cfg.score_factors, not cfg.keep_unconfirmed_mates)
        detail = {
            "ply": rec.game_ply,
            "move": rec.move_usi,
            # 入力 PSV の評価値 (--input-score play) は USI の表記ではないので "play" には書かず "input_score" に書く
            # (kifu_convert.py などは "play" を "cp 123" / "mate 5" の形として読むため)
            "play": str(rec.play) if rec.play and rec.play.kind != "psv" else None,
            "analyses": [str(sc) if sc else None for sc in rec.analyses],
            "score": chosen[0] if chosen else None,
            "from": chosen[1] if chosen else None,
            "written": False,
            "time_ms": rec.elapsed_ms,
        }
        if cfg.separate_engines:
            names = ("black", "white")
            detail["play_by"] = names[rec.play_by]
            detail["analyses_by"] = [names[b] for b in rec.analysis_by]
        if rec.play is not None and rec.play.kind == "psv":
            detail["input_score"] = int(rec.play.raw)
        details.append(detail)
        if chosen is None or chosen[0] is None:
            continue
        if rec.game_ply < cfg.min_ply:
            continue
        if cfg.skip_in_check and rec.in_check:
            continue
        if cfg.skip_mate_scores and abs(chosen[0]) >= VALUE_MATE_IN_MAX_PLY:
            continue
        if game.result.winner is None:
            result = 0
        else:
            result = 1 if game.result.winner == rec.turn else -1
        rows.append(PSV_STRUCT.pack(rec.psfen, chosen[0], rec.move16, min(rec.game_ply, 0xFFFF), result, 0))
        detail["written"] = True
    return rows, details


def board_hcp(board: "Board") -> bytes:
    """局面の HuffmanCodedPos (32 bytes)。"""
    if isinstance(board, CshogiPosition):
        buf = np.zeros(1, dtype=cshogi.HuffmanCodedPos)
        board.b.to_hcp(buf)
        return buf.tobytes()
    return position_hcp(board)


def game_to_pack(game: Game, details: list[dict], cfg: argparse.Namespace) -> bytes:
    """本筋の対局を .pack の 1 局にする (「.pack」の節を参照)。details は game_to_psv の戻り値。

    記録した最初の局面 (--no-record-random-moves ならランダム手を指し終えた局面) から始め、
    指し手のある局面を順に入れる。PSV に書いた局面は PSV と同じ評価値、書かなかった局面は PACK_NO_SCORE。
    """
    assert game.result is not None
    recs = game.records
    out = bytearray()
    first = recs[0].move_index if recs else len(game.moves)
    # 平手からでも start_flag 1 は使わない (「.pack」の節を参照)
    board = make_board(game.base, cfg.board_impl)
    for usi in game.moves[:first]:
        if board.push_usi(usi) is None:
            raise ValueError(f".pack の開始局面を作れません (非合法手 {usi}): {game.position_cmd(first)}")
    out.append(0)
    out += board_hcp(board)
    out += struct.pack("<H", min(board.ply, 0xFFFF))
    for i, (rec, d) in enumerate(zip(recs, details)):
        if rec.move_index != first + i:
            raise ValueError(f".pack: 記録した局面が連続していません (手数 {rec.move_index}, 期待 {first + i})")
        if rec.move16 == 0:  # resign / win / 時間切れ (指し手がない。最後の局面のはず)
            break
        score = d["score"] if d["written"] else PACK_NO_SCORE
        out += struct.pack("<Hh", move16_to_cshogi(rec.move16), score)
    out += pack_end_marker(game.result.winner, game.result.reason)
    return bytes(out)


def scan_pack(path: Path) -> tuple[int, int]:
    """.pack を先頭から読み、(完全な対局の数, 最後の完全な対局の直後の byte 位置) を返す。

    指し手は 4 bytes (move u16 + eval i16) ずつ並び、その先頭の u16 が from == to なら終局マーカー
    (cshogi の move16 では、ふつうの指し手の from と to は必ず違う)。numpy があれば 1 局ずつまとめて探す。
    """
    data = path.read_bytes()
    size = len(data)
    try:
        import numpy as _np
    except ImportError:
        _np = None
    arr = _np.frombuffer(data, dtype=_np.uint8) if _np is not None else None
    games = 0
    p = 0
    while p < size:
        flag = data[p]
        if flag not in (0, 1):
            break
        q = p + 1 + (34 if flag == 0 else 0)
        end = -1
        while q + 3 <= size:
            if arr is not None and size - q >= 8:
                n = min(4 * 512, size - q) // 4 * 4
                u = arr[q:q + n].view("<u2")[::2].astype(_np.int32)
                hit = _np.flatnonzero((u & 0x7F) == ((u >> 7) & 0x7F))
                if hit.size == 0:
                    q += n
                    continue
                q += 4 * int(hit[0])
            if q + 3 > size:  # マーカーか終局理由が途中で切れている
                break
            m16 = data[q] | (data[q + 1] << 8)
            if (m16 & 0x7F) == ((m16 >> 7) & 0x7F):
                end = q + 3
                break
            q += 4
        if end < 0:
            break
        p = end
        games += 1
    return games, p


def repair_pack(path: Path) -> int:
    """--pack-out の最後の対局が途中で切れていれば取り除く。完全な対局の数を返す。"""
    if not path.exists():
        return 0
    games, good = scan_pack(path)
    size = path.stat().st_size
    if good != size:
        log.warning("%s の末尾 %d bytes は途中で切れた対局なので取り除きます", path, size - good)
        with open(path, "r+b") as f:
            f.truncate(good)
    return games


def sample_result(v: int, scale: float, rng: random.Random) -> int:
    """枝分かれ局面の勝敗欄。本当の勝敗はないので、評価値の勝率 σ(v / scale) で勝ち (1) / 負け (-1) を引く。

    期待値が σ(v / scale) になるので、学習の λ (勝敗を混ぜる割合) によらず目標が評価値の勝率からずれない
    (引き分け 0 を入れると、λ の分だけ勝率 50% の方に引っぱられる)。詰みと優等局面 / 劣等局面は符号で決める。
    """
    if abs(v) >= VALUE_SUPERIOR:
        return 1 if v > 0 else -1
    return 1 if rng.random() < sigmoid(v / scale) else -1


def branches_to_psv(branches: list[BranchRecord], cfg: argparse.Namespace,
                    rng: random.Random) -> tuple[list[bytes], list[dict], list[int]]:
    """枝分かれ局面を PSV にする。戻り値は (PSV の行, 棋譜用の詳細, 書き出した局面のバケット)。"""
    rows: list[bytes] = []
    details: list[dict] = []
    buckets: list[int] = []
    for br in branches:
        rec = br.rec
        chosen = choose_score(rec, cfg.score_unit, cfg.score_select, cfg.score_mean_scale, cfg.mate_conflict,
                              cfg.score_factors, not cfg.keep_unconfirmed_mates)
        detail = {
            "parent_ply": br.parent.game_ply,
            "move": br.move_usi,
            "kind": br.kind,
            "diff": br.diff,
            "ply": rec.game_ply,
            "bucket": rec.bucket,
            "analyses": [str(sc) if sc else None for sc in rec.analyses],
            "best": rec.move_usi,
            "score": chosen[0] if chosen else None,
            "result": None,
            # "written" ではなく "psv" にする (psv_check / psv_drop_maxmoves は行の中の "written": true を数えて
            # 本筋の PSV の局面数と突き合わせるので、枝の分が数えられないように)
            "psv": False,
        }
        details.append(detail)
        if chosen is None or chosen[0] is None:
            continue
        v = chosen[0]
        if rec.game_ply < cfg.min_ply:
            continue
        if cfg.skip_in_check and rec.in_check:
            continue
        if cfg.skip_mate_scores and abs(v) >= VALUE_MATE_IN_MAX_PLY:
            continue
        result = sample_result(v, cfg.branch_result_scale, rng)
        rows.append(PSV_STRUCT.pack(rec.psfen, v, rec.move16, min(rec.game_ply, 0xFFFF), result, 0))
        detail["result"] = result
        detail["psv"] = True
        buckets.append(rec.bucket)
    return rows, details, buckets


def betters_to_psv(betters: list[BetterRecord], cfg: argparse.Namespace,
                   rng: random.Random) -> tuple[list[bytes], list[dict]]:
    """別の最善手の局面 (--output-better) を PSV にする。戻り値は (PSV の行, 棋譜用の詳細)。"""
    rows: list[bytes] = []
    details: list[dict] = []
    for bt in betters:
        rec = bt.rec
        chosen = choose_score(rec, cfg.score_unit, cfg.score_select, cfg.score_mean_scale, cfg.mate_conflict,
                              cfg.score_factors, not cfg.keep_unconfirmed_mates)
        detail = {
            "parent_ply": bt.parent.game_ply,
            "played": bt.parent.move_usi,
            "move": bt.move_usi,
            "ply": rec.game_ply,
            "analyses": [str(sc) if sc else None for sc in rec.analyses],
            "best": rec.move_usi,
            "score": chosen[0] if chosen else None,
            "result": None,
            "psv": False,  # "written" にしない (psv_check などが本筋の局面数と突き合わせるため。枝分かれ局面と同じ)
        }
        details.append(detail)
        if chosen is None or chosen[0] is None:
            continue
        v = chosen[0]
        if cfg.skip_in_check and rec.in_check:
            continue
        if cfg.skip_mate_scores and abs(v) >= VALUE_MATE_IN_MAX_PLY:
            continue
        result = sample_result(v, cfg.better_result_scale, rng)
        rows.append(PSV_STRUCT.pack(rec.psfen, v, rec.move16, min(rec.game_ply, 0xFFFF), result, 0))
        detail["result"] = result
        detail["psv"] = True
    return rows, details


# ---------------------------------------------------------------------------
# 実行管理
# ---------------------------------------------------------------------------


def input_progress_path(output: Path) -> Path:
    """--input-psv の進み具合のファイル (出力 PSV と同じフォルダ)。"""
    return output.with_name(output.name + ".input-progress.json")


def repair_psv(path: Path) -> None:
    """前回の実行が書き込みの途中で止まり、末尾が 40 バイトの倍数でなければ切り詰める。

    そのまま追記すると、以降のレコードがすべてずれて読めなくなるため。
    """
    if not path.exists():
        return
    size = path.stat().st_size
    if size % PSV_STRUCT.size:
        keep = size - size % PSV_STRUCT.size
        log.warning("%s の末尾 %d バイトが途中で切れたレコードなので切り詰めます (%d → %d バイト)",
                    path, size - keep, size, keep)
        with open(path, "r+b") as f:
            f.truncate(keep)


def repair_jsonl(path: Path) -> None:
    """kifu-out の最後の行が途中で切れていれば (改行で終わっていなければ) その行を取り除く。"""
    if not path.exists() or path.stat().st_size == 0:
        return
    with open(path, "r+b") as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) == b"\n":
            return
        # 最後の改行の直後まで切り詰める (大きなファイルでも末尾から少しずつ探す)
        pos = f.seek(0, os.SEEK_END)
        cut = 0
        while pos > 0:
            step = min(1 << 16, pos)
            pos -= step
            f.seek(pos)
            i = f.read(step).rfind(b"\n")
            if i >= 0:
                cut = pos + i + 1
                break
        size = f.seek(0, os.SEEK_END)
        log.warning("%s の最後の行が途中で切れているので取り除きます (%d バイト)", path, size - cut)
        f.truncate(cut)


def trim_orphan_game(psv: Path, kifu: Path) -> None:
    """前回の実行が PSV に 1 局を書いた後、JSONL に書く前に止まっていたら、その局を PSV から取り除く。

    そのまま追記すると、その局が PSV の途中に JSONL のない局として残り、psv_check.py --kifu や
    psv_drop_maxmoves.py --kifu の突き合わせが合わなくなる。PSV の最後の局の局面数が JSONL の最後の局と合わず、
    1 つ前の局の局面数と合うときだけ取り除く (どちらとも合わなければ警告だけ出して何もしない)。
    """
    if not psv.exists() or not kifu.exists() or kifu.stat().st_size == 0:
        return
    rs = PSV_STRUCT.size
    n = psv.stat().st_size // rs
    if n == 0:
        return
    w = None  # JSONL の最後の (局面を書き出した) 局の局面数
    with open(kifu, "rb") as f:
        size = f.seek(0, os.SEEK_END)
        f.seek(max(0, size - (8 << 20)))
        lines = f.read().split(b"\n")
    for ln in reversed(lines[1:] if size > (8 << 20) else lines):
        c = ln.count(b'"written": true')
        if c:
            w = c
            break
    if w is None:
        return
    k = min(n, 8192)
    with open(psv, "rb") as f:
        f.seek((n - k) * rs)
        buf = f.read(k * rs)
    ply = [int.from_bytes(buf[t * rs + 36:t * rs + 38], "little") for t in range(k)]
    starts = [t for t in range(1, k) if ply[t] <= ply[t - 1]]
    if k == n:
        starts.insert(0, 0)
    if not starts:
        return
    last = k - starts[-1]
    if last == w:
        return
    prev = starts[-1] - starts[-2] if len(starts) >= 2 else None
    if prev == w:
        log.warning("%s の最後の 1 局 (%d 局面) は %s に棋譜がありません (前回、PSV を書いた後に止まった局)。"
                    "PSV と JSONL を揃えるため取り除きます", psv, last, kifu)
        with open(psv, "r+b") as f:
            f.truncate((n - last) * rs)
    else:
        log.warning("%s の最後の局 (%d 局面) が %s の最後の局 (%d 局面) と合いません。別の生成のファイルでなければ "
                    "psv_check.py --kifu で確かめてください", psv, last, kifu, w)


def fmt_duration(sec: float) -> str:
    """秒数を「1日02:03:04」「02:03:04」の形にする。"""
    sec = max(0, int(sec))
    d, rest = divmod(sec, 86400)
    h, rest = divmod(rest, 3600)
    m, s = divmod(rest, 60)
    return (f"{d}日" if d else "") + f"{h:02d}:{m:02d}:{s:02d}"


def fmt_count(n: float) -> str:
    """局面数を「2.02億」「3,456万」「12,345」の形にする。"""
    if n >= 1e8:
        return f"{n / 1e8:.2f}億"
    if n >= 1e4:
        return f"{n / 1e4:,.0f}万"
    return f"{n:,.0f}"


def last_game_number(path: Path) -> int | None:
    """kifu-out の末尾付近にある棋譜の局番号の最大値 (棋譜がなければ None)。

    ワーカーは局番号の順にほぼ並んで書き込む (前後するのはワーカー数程度) ので、末尾の数 MiB を見れば足りる。
    """
    if not path.exists():
        return None
    tail_bytes = 8 << 20
    with open(path, "rb") as f:
        size = f.seek(0, os.SEEK_END)
        f.seek(max(0, size - tail_bytes))
        lines = f.read().split(b"\n")
    if size > tail_bytes:
        lines = lines[1:]  # 途中から読んだ最初の行は欠けている
    best: int | None = None
    for ln in lines:
        if not ln.strip():
            continue
        try:
            g = json.loads(ln).get("game")
        except (ValueError, AttributeError):
            continue
        if isinstance(g, int) and (best is None or g > best):
            best = g
    return best


class HashSet64:
    """64 bit の整数 (hash() の値) の集合。序盤の種類を数えるのに使う。

    100 万局を超えると Python の set では 1 要素あたり約 70 バイト (170 万局で約 120 MB) になるので、
    numpy があれば、並べた int64 の配列 (1 要素 8 バイト) と、最近加えた分の小さな set に分けて持つ。
    """

    MERGE = 1 << 16  # 最近加えた分がこの数になったら配列にまとめる

    def __init__(self) -> None:
        self.recent: set[int] = set()
        self.sorted = np.zeros(0, dtype=np.int64) if cshogi is not None else None

    def add(self, h: int) -> bool:
        """h を加える。新しく加えたら True、すでにあったら False。"""
        if h in self.recent:
            return False
        a = self.sorted
        if a is not None and len(a):
            i = int(np.searchsorted(a, h))
            if i < len(a) and int(a[i]) == h:
                return False
        self.recent.add(h)
        if a is not None and len(self.recent) >= self.MERGE:
            self.sorted = np.union1d(a, np.fromiter(self.recent, dtype=np.int64, count=len(self.recent)))
            self.recent.clear()
        return True

    def __len__(self) -> int:
        return len(self.recent) + (len(self.sorted) if self.sorted is not None else 0)


class Shared:
    def __init__(self, cfg: argparse.Namespace) -> None:
        self.cfg = cfg
        self.lock = threading.Lock()
        self.next_game = 0  # 次に払い出す局番号 (やり直した対局の番号は欠番になる)
        self.remaining = cfg.games  # あと何局指すか (タイムアウトやエンジンの異常で破棄した対局は数えずにやり直す)
        self.timeouts = 0
        self.engine_errors = 0
        self.engine_score = [0, 0, 0]  # 先後別エンジンのとき: [--engine-black 側の勝ち, --engine-white 側の勝ち, 引き分け]
        self.time_losses = [0, 0]  # 時間切れ負けの数 [--engine-black 側, --engine-white 側] (同じエンジンなら [0] だけ使う)
        self.games_done = 0
        self.positions = 0
        self.unconfirmed_skipped = 0  # 候補がすべて確定しない詰みだったため書き出さなかった局面の数
        # 序盤 (ランダム手を指し終えた局面) の種類。同じ序盤の対局は、探索が決定的 (--threads 1 など) なら
        # 最後まで同じ棋譜になり、教師が同じ対局の写しだらけになるので数えておく (この実行の中だけ)
        self.opening_hashes = HashSet64()
        self.opening_games = 0
        self.opening_repeats = 0
        self.opening_log10_sum = 0.0

        # 局数を使い切った対局の数 (書き出した対局 + 引き分けで書かなかった対局 + 開始局面の誤りで捨てた対局)。
        # 予想完了時刻はこの数と経過時間から出す (やり直した対局の時間も経過時間に含むので、その分も見込まれる)
        self.finished = 0
        self.in_flight = 0  # いま指している対局の数 (予想完了時刻で「半分終わった」とみなす)
        self.stop = threading.Event()
        self.failed = False  # エラーで止まったか (終了コードに使う)
        self.input_mode = bool(cfg.input_psv)
        if self.input_mode:
            self._init_input()  # 出力ファイルを前回の進み具合の保存時の大きさに戻すので、開く前に行う
        repair_psv(cfg.output)
        if cfg.kifu_out:
            repair_jsonl(cfg.kifu_out)
            if not self.input_mode:  # --input-psv では進み具合のファイルで正確に切り詰めてある
                trim_orphan_game(cfg.output, cfg.kifu_out)
        self.existing_records = cfg.output.stat().st_size // PSV_STRUCT.size if cfg.output.exists() else 0
        self.out = open(cfg.output, "ab")
        # 枝分かれ局面 (--output-branch)。本筋とは別のファイルに書く (test 用に分ける PSV に混ざらないように)
        self.branch_out = None
        self.branch_positions = 0
        self.branch_parents = 0  # 枝を 1 つ以上書き出した親局面の数
        self.branch_kinds = {"multipv": 0, "king": 0}
        self.branch_buckets = [0] * 9  # 書き出した枝分かれ局面のバケット別の数
        self.main_buckets = [0] * 9  # 本筋で書き出した局面のバケット別の数 (比べる用)
        if cfg.output_branch:
            repair_psv(cfg.output_branch)
            self.branch_out = open(cfg.output_branch, "ab")
        # 別の最善手の局面 (--output-better)
        self.better_out = None
        self.better_positions = 0
        self.better_checked = [0] * len(BETTER_BANDS)
        self.better_differed = [0] * len(BETTER_BANDS)
        if cfg.output_better:
            repair_psv(cfg.output_better)
            self.better_out = open(cfg.output_better, "ab")
        if cfg.kifu_out:
            repair_jsonl(cfg.kifu_out)
            # 追記するときは局番号を前回の続きから振る (KIF のファイル名が重ならず、ランダム序盤も前回と変わる)
            last = last_game_number(cfg.kifu_out)
            if last is not None:
                self.next_game = last + 1
        self.kifu = open(cfg.kifu_out, "a", encoding="utf-8") if cfg.kifu_out else None
        # 対局単位の棋譜 (--pack-out)。再開するときは途中で切れた最後の対局を取り除いてから追記する
        self.pack = None
        self.pack_games = 0
        if cfg.pack_out:
            existing = repair_pack(cfg.pack_out)
            if existing:
                log.info("%s には %d 局あります。続きに追記します", cfg.pack_out, existing)
            self.pack = open(cfg.pack_out, "ab")
        self.io_log = open(cfg.engine_log, "a", encoding="utf-8") if cfg.engine_log else None
        self.t0 = time.monotonic()

    # --- --input-psv ---------------------------------------------------------------

    def output_paths(self) -> dict[str, Path]:
        """進み具合のファイルに大きさを記録する出力ファイル。"""
        cfg = self.cfg
        paths = {"output": cfg.output, "branch": cfg.output_branch, "better": cfg.output_better,
                 "pack": cfg.pack_out, "kifu": cfg.kifu_out}
        return {k: v for k, v in paths.items() if v is not None}

    def _init_input(self) -> None:
        """前回の進み具合を読み、出力ファイルを前回の保存時の大きさまで切り詰めて (途中まで書いた対局を消して)、
        入力の続きの位置から読む準備をする。"""
        cfg = self.cfg
        self.progress_file = input_progress_path(cfg.output)
        self.input_files = [{"name": p.name, "size": p.stat().st_size} for p in cfg.input_psv]
        start_record = start_game = 0
        done: dict[int, int] = {}
        self.input_prev = (0, 0)  # 前回までに書き出した (対局数, 局面数)
        if self.progress_file.exists():
            try:
                st = json.loads(self.progress_file.read_text(encoding="utf-8"))
                saved_inputs = st["inputs"]
                sizes = st["sizes"]
                start_record, start_game = int(st["offset"]), int(st["done_below"])
                done = {int(k): int(v) for k, v in st["done"].items()}
                self.input_prev = (int(st.get("games_done", 0)), int(st.get("positions", 0)))
            except (OSError, ValueError, KeyError, TypeError) as e:
                raise SystemExit(f"進み具合のファイル {self.progress_file} を読めません: {e}") from None
            if saved_inputs != self.input_files:
                raise SystemExit(
                    f"入力 PSV が前回 ({self.progress_file}) と違います。前回: "
                    + ", ".join(f"{d['name']} ({d['size']:,} バイト)" for d in saved_inputs)
                    + "。同じ入力で続けるか、別の --output に出力してください")
            for key, path in self.output_paths().items():
                have = path.stat().st_size if path.exists() else 0
                if key not in sizes:
                    if have:
                        log.warning("%s は前回の進み具合に記録がありません (前回は出力していないファイル)。"
                                    "そのまま追記します", path)
                    continue
                want = int(sizes[key])
                if have < want:
                    raise SystemExit(f"{path} が前回の進み具合の保存時 ({want:,} バイト) より短くなっています "
                                     f"({have:,} バイト)。出力を動かしたり消したりしていないか確かめてください")
                if have > want:
                    log.warning("%s の末尾 %d バイトは、前回の終わりに途中まで書いた対局の分なので切り詰めます",
                                path, have - want)
                    with open(path, "r+b") as f:
                        f.truncate(want)
            log.info("%s から続けます: 対局 %d まで終わっています (入力の %d 局面目から読みます。"
                     "それより後で終わっている対局 %d)", self.progress_file, start_game, start_record, len(done))
        else:
            nonempty = [str(p) for p in self.output_paths().values() if p.exists() and p.stat().st_size]
            if nonempty and not cfg.input_append:
                raise SystemExit(
                    f"出力ファイル {', '.join(nonempty)} はすでに中身がありますが、進み具合のファイル {self.progress_file} "
                    "がありません。同じ入力を 2 度解析して重ならないよう止めます。追記してよければ --input-append を"
                    "付けてください")
        self.reader = PsvGameReader(cfg.input_psv, start_record, start_game)
        self.input_done_below = start_game  # この番号より前の対局はすべて終わっている
        self.input_offset = start_record  # 対局 input_done_below の最初のレコードの位置
        self.input_done = done  # input_done_below より後で終わった対局 → その対局の次のレコードの位置
        self.input_inflight: dict[int, InputGame] = {}
        self.input_retry: collections.deque[InputGame] = collections.deque()
        self.input_records_start = start_record
        self.input_records_done = start_record  # 終わった対局のレコード数 (前回までの分を含む)
        self.input_skipped_records = 0  # 前回終わっていたので飛ばした対局のレコード数 (この実行で)

    def take_input(self) -> InputGame | None:
        """入力 PSV の次の対局を払い出す (やり直す対局があればそれを先に)。"""
        with self.lock:
            if self.stop.is_set() or self.remaining <= 0:
                return None
            if self.input_retry:
                spec = self.input_retry.popleft()
            else:
                while True:
                    spec = next(self.reader, None)
                    if spec is None:
                        return None
                    if spec.no not in self.input_done:
                        break
                    self.input_records_done += len(spec.scores)  # 前回終わった対局
                    self.input_skipped_records += len(spec.scores)
                rd = self.reader
                if rd.games >= 200 and rd.records < 2 * rd.games:
                    log.error("入力 PSV の 1 局あたりの局面数が %.2f しかありません。シャッフルした PSV では対局の"
                              "区切りがわからないので、kifu_convert.py などで作った未シャッフルの PSV を指定してください",
                              rd.records / rd.games)
                    self.fail()
                    return None
            self.remaining -= 1
            self.in_flight += 1
            self.input_inflight[spec.no] = spec
            return spec

    def _input_finish(self, no: int) -> None:
        """対局 no が終わった (書き出した・書き出さなかった) ことを記録し、進み具合を保存する (lock を持って呼ぶ)。"""
        spec = self.input_inflight.pop(no)
        self.input_done[no] = spec.end
        self.input_records_done += len(spec.scores)
        while self.input_done_below in self.input_done:
            self.input_offset = self.input_done.pop(self.input_done_below)
            self.input_done_below += 1
        self._save_input_progress()

    def _save_input_progress(self) -> None:
        handles = {"output": self.out, "branch": self.branch_out, "better": self.better_out,
                   "pack": self.pack, "kifu": self.kifu}
        state = {
            "version": 1,
            "inputs": self.input_files,
            "done_below": self.input_done_below,
            "offset": self.input_offset,
            "done": {str(k): v for k, v in sorted(self.input_done.items())},
            # 出力は書くたびに flush してあるので、ファイルの大きさが書き終えた対局までの位置
            "sizes": {k: os.fstat(f.fileno()).st_size for k, f in handles.items() if f is not None},
            "games_done": self.input_prev[0] + self.games_done,
            "positions": self.input_prev[1] + self.positions,
        }
        tmp = self.progress_file.with_name(self.progress_file.name + ".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        # Windows ではウイルス対策ソフトなどが一瞬ファイルを開いていて置き換えに失敗することがあるので、少し待ってやり直す。
        # それでも失敗したら前回の進み具合のまま続ける (再開時にその後の対局をもう一度解析するだけで、出力は壊れない)
        for attempt in range(20):
            try:
                os.replace(tmp, self.progress_file)
                return
            except PermissionError as e:
                if attempt == 19:
                    log.warning("進み具合のファイル %s を更新できませんでした: %s", self.progress_file, e)
                    return
                time.sleep(0.05)

    def input_summary(self) -> str:
        rd = self.reader
        s = f"入力から切り出した対局 {rd.games:,} 局 / {rd.records:,} 局面 (この実行で読んだ分)"
        notes = [f"{label} {n:,}" for label, n in (("局面がつながらず別の対局にした", rd.splits),
                                                   ("非合法手で打ち切った", rd.illegal),
                                                   ("勝敗の欄が食い違った局面", rd.result_mismatch)) if n]
        return s + (f" [{', '.join(notes)}]" if notes else "")

    def opening_summary(self) -> str:
        """「序盤 1,995 種類 / 2,000 局 (同じ序盤だった対局 0.3%)」の形 (lock を持った状態で呼ぶ)。"""
        rate = self.opening_repeats / max(1, self.opening_games)
        return (f"序盤 {len(self.opening_hashes):,} 種類 / {self.opening_games:,} 局 (同じ序盤だった対局 {rate:.1%})"
                f"  手順の多さ ≈ 10^{self.opening_log10_mean():.1f} 通り")

    def opening_log10_mean(self) -> float:
        """ランダム手の候補数の積の log10 の平均。候補から一様に選ぶので、10 のこの乗が「同じくらい起こりやすい
        序盤の手順の数」の目安になる (手順の入れ替わりで同じ局面になる分は数えないので、実際の局面の種類はもっと少ない)。"""
        return self.opening_log10_sum / max(1, self.opening_games)

    def fail(self) -> None:
        """エラーで全ワーカーを止める (進行中の対局は書き出してから止まる)。"""
        self.failed = True
        self.stop.set()

    def take_game(self) -> int | None:
        with self.lock:
            if self.stop.is_set() or self.remaining <= 0:
                return None
            self.remaining -= 1
            self.in_flight += 1
            n = self.next_game
            self.next_game += 1
            return n

    def finish_unwritten(self, game_no: int | None = None) -> None:
        """書き出さずに終わった対局 (引き分けを書かない設定・開始局面の誤り) を、進み具合に数える。"""
        with self.lock:
            self.finished += 1
            self.in_flight -= 1
            if self.input_mode and game_no is not None:
                self._input_finish(game_no)

    def progress(self) -> str:
        """「12,345/1,700,000局 (0.7%) 1,469,050局面 | 残り 6日02:13 (11/19 14:05 完了予定、約 2.02億局面)」の形。

        lock を持った状態で呼ぶ。
        """
        if self.input_mode:
            return self.input_progress()
        total = self.cfg.games
        elapsed = time.monotonic() - self.t0
        s = (f"{self.games_done:,}/{total:,}局 ({100 * self.finished / total:.1f}%) "
             f"{self.positions:,}局面 {fmt_duration(elapsed)}")
        left = total - self.finished
        # 並列に指していると最初の数局はまとめて終わるので、指している途中の対局を半分終わったとみなして
        # 1 局あたりの時間を見積もる (始めのうちの予想が長くなりすぎない)
        done = self.finished + 0.5 * self.in_flight
        if self.finished and left > 0:
            eta = elapsed / done * (total - done)
            end = datetime.now() + timedelta(seconds=eta)
            # 1 局あたりの局面数は書き出した対局から見込む
            final_pos = self.positions + (self.positions / self.games_done * left if self.games_done else 0)
            s += f" | 残り {fmt_duration(eta)} ({end:%m/%d %H:%M} 完了予定、約 {fmt_count(final_pos)}局面)"
        return s

    def input_progress(self) -> str:
        """--input-psv の進み具合 (lock を持った状態で呼ぶ)。残り時間は入力をすべて解析するときの見込み。"""
        total = self.reader.total
        done = self.input_records_done
        elapsed = time.monotonic() - self.t0
        s = (f"{self.games_done:,}局 {self.positions:,}局面 | 入力 {done:,}/{total:,}局面 "
             f"({100 * done / max(1, total):.1f}%) {fmt_duration(elapsed)}")
        run = done - self.input_records_start - self.input_skipped_records  # この実行で解析した入力の局面
        if run > 0 and done < total:
            eta = elapsed / run * (total - done)
            end = datetime.now() + timedelta(seconds=eta)
            s += f" | 残り {fmt_duration(eta)} ({end:%m/%d %H:%M} 完了予定)"
        return s

    def retry_game(self, timeout: bool, game_no: int | None = None) -> None:
        """破棄した対局をなかったことにして、代わりの 1 局を指せるようにする (--input-psv では同じ対局をやり直す)。"""
        with self.lock:
            self.remaining += 1
            self.in_flight -= 1
            if self.input_mode and game_no is not None:
                self.input_retry.append(self.input_inflight.pop(game_no))
            if timeout:
                self.timeouts += 1
            else:
                self.engine_errors += 1

    def write(self, game_no: int, game: Game, arr: list[bytes], details: list[dict],
              t_play: float, t_ana: float, worker: int,
              branch: tuple[list[bytes], list[dict], list[int], list[BranchRecord]] | None = None,
              t_branch: float = 0.0, pack: bytes | None = None,
              better: tuple[list[bytes], list[dict], BetterStats] | None = None, t_better: float = 0.0) -> None:
        assert game.result is not None
        with self.lock:
            self.out.write(b"".join(arr))
            self.out.flush()
            if pack is not None and self.pack is not None:
                self.pack.write(pack)
                self.pack.flush()
                self.pack_games += 1
            if branch is not None and self.branch_out is not None:
                b_rows, b_details, b_buckets, b_recs = branch
                self.branch_out.write(b"".join(b_rows))
                self.branch_out.flush()
                self.branch_positions += len(b_rows)
                self.branch_parents += len({d["parent_ply"] for d in b_details if d["psv"]})
                for d in b_details:
                    if d["psv"]:
                        self.branch_kinds[d["kind"]] += 1
                for b in b_buckets:
                    self.branch_buckets[b] += 1
            if better is not None and self.better_out is not None:
                bt_rows, _, bt_stats = better
                self.better_out.write(b"".join(bt_rows))
                self.better_out.flush()
                self.better_positions += len(bt_rows)
                for i in range(len(BETTER_BANDS)):
                    self.better_checked[i] += bt_stats.checked[i]
                    self.better_differed[i] += bt_stats.differed[i]
            for rec, d in zip(game.records, details):
                if d["written"] and rec.bucket >= 0:
                    self.main_buckets[rec.bucket] += 1
            if self.kifu:
                rec = {
                    "game": game_no,
                    "position": game.position_cmd(len(game.moves)),
                    "winner": {BLACK: "black", WHITE: "white"}.get(
                        game.result.winner, "draw"),  # type: ignore[arg-type]
                    "reason": game.result.reason,
                    "plies": details,
                }
                if branch is not None:
                    rec["branches"] = branch[1]  # "plies" の後に置く (psv_check の棋譜の読み取りに合わせて)
                if better is not None:
                    rec["better"] = better[1]  # 別の最善手の局面 ("plies" の後)
                if self.cfg.time_control_kif:
                    rec["time_control"] = self.cfg.time_control_kif
                if self.cfg.separate_engines:
                    specs = self.cfg.engine_specs
                    rec["black_engine"] = specs[game.seat[BLACK]].path.stem  # この局で実際に先手を指したエンジン
                    rec["white_engine"] = specs[game.seat[WHITE]].path.stem
                    rec["swapped"] = game.seat != (BLACK, WHITE)
                self.kifu.write(json.dumps(rec, ensure_ascii=False) + "\n")
                self.kifu.flush()
            self.games_done += 1
            if game.opening_key is not None:
                self.opening_games += 1
                self.opening_log10_sum += game.opening_log10
                if not self.opening_hashes.add(hash(game.opening_key)):
                    self.opening_repeats += 1
                if self.opening_games % 1000 == 0:
                    log.info("%s", self.opening_summary())
            self.finished += 1
            self.in_flight -= 1
            self.positions += len(arr)
            if game.result.reason == "time_loss" and game.result.winner is not None:
                loser = 1 - game.result.winner
                self.time_losses[game.seat[loser] if self.cfg.separate_engines else 0] += 1
            winner = {BLACK: "先手勝ち", WHITE: "後手勝ち"}.get(
                game.result.winner, "引き分け")  # type: ignore[arg-type]
            seating = ""
            if self.cfg.separate_engines:
                if game.result.winner is None:
                    self.engine_score[2] += 1
                else:
                    self.engine_score[game.seat[game.result.winner]] += 1
                if game.seat != (BLACK, WHITE):
                    seating = " [先後入替]"
            if self.cfg.score_select in ("mean", "mean-analysis"):
                n_mate = sum(d["from"] == "mate" for d in details)
                n_conf = sum((d["from"] or "").startswith(("conflict:", "mate_conflict")) for d in details)
                n_sup = sum(d["from"] == "superior" for d in details)
                adopted = f"勝率平均 / 詰み優先 {n_mate} 食い違い {n_conf}"
                if n_sup:
                    adopted += f" 優等/劣等局面 {n_sup}"
            else:
                n_ana = sum((d["from"] or "").startswith("analysis") for d in details)
                adopted = f"解析値採用 {n_ana}/{len(details)}"
            n_unconf = sum(d["from"] == "unconfirmed_mate" for d in details)
            if n_unconf:
                adopted += f" 未確定の詰みで除外 {n_unconf}"
            self.unconfirmed_skipped += n_unconf
            if self.input_mode:
                self._input_finish(game_no)
            branch_desc = ""
            if branch is not None:
                branch_desc = f" 枝{len(branch[0])}局面 {t_branch:.1f}s"
            if better is not None:
                branch_desc += f" 別解{len(better[0])}局面 {t_better:.1f}s"
            play_desc = "" if self.input_mode else f"対局{t_play:.1f}s "
            log.info(
                "game %d [w%d]%s: %d手 %s(%s) 書出%d局面 (%s) %s解析%.1fs%s | 累計 %s",
                game_no, worker, seating, game.start_ply + len(game.moves) - 1, winner, game.result.reason, len(arr),
                adopted, play_desc, t_ana, branch_desc, self.progress(),
            )
            if self.branch_out is not None and self.games_done % 1000 == 0:
                log.info("%s", self.branch_summary())
            if self.better_out is not None and self.games_done % 1000 == 0:
                log.info("%s", self.better_summary())

    def better_summary(self) -> str:
        """別の最善手の局面の数と、最善手が本筋の手と違った割合 (手数の帯ごと) (lock を持った状態で呼ぶ)。"""
        def rate(d: int, c: int) -> str:
            return f"{d:,}/{c:,} ({100 * d / c:.1f}%)" if c else "0/0"
        bands = "  ".join(f"{lo}〜{hi if hi < 10 ** 9 else ''}手 {rate(d, c)}"
                          for (lo, hi), d, c in zip(BETTER_BANDS, self.better_differed, self.better_checked))
        return (f"別の最善手の局面 {self.better_positions:,}局面  解析の最善手が本筋の手と違った局面: "
                f"全体 {rate(sum(self.better_differed), sum(self.better_checked))}  {bands}")

    def branch_summary(self) -> str:
        """枝分かれ局面のバケット別の数を、本筋の数と並べた文字列 (lock を持った状態で呼ぶ)。"""
        main_total = max(1, sum(self.main_buckets))
        parts = []
        for b in range(9):
            m, br = self.main_buckets[b], self.branch_buckets[b]
            if m or br:
                parts.append(f"{b}: {m:,}+{br:,} ({100 * m / main_total:.2f}%→{100 * (m + br) / max(1, main_total + self.branch_positions):.2f}%)")
        return (f"枝分かれ {self.branch_positions:,}局面 (MultiPV {self.branch_kinds['multipv']:,} / 玉 {self.branch_kinds['king']:,}、"
                f"親 {self.branch_parents:,}局面) バケット別 本筋+枝: " + "  ".join(parts))

    def close(self) -> None:
        # 書き込みに失敗した後 (ディスクがいっぱいなど) は、close の flush でも同じエラーになる。
        # 1 つのファイルで失敗しても残りは閉じ、エラーとして終わる
        for f in (self.out, self.branch_out, self.better_out, self.pack, self.kifu, self.io_log):
            if f is None:
                continue
            try:
                f.close()
            except OSError as e:
                log.error("%s を閉じるときに書き込みに失敗しました: %s", f.name, e)
                self.failed = True


def engine_options(cfg: argparse.Namespace, extra: list[str] | None = None) -> list[tuple[str, str]]:
    """--option に、先後別の --option-black / --option-white (extra) を上書きして USI オプションを作る。"""
    opts: dict[str, str] = {}
    for s in [*cfg.option, *(extra or [])]:
        if "=" not in s:
            raise SystemExit(f"--option は Name=Value 形式で指定してください: {s!r}")
        k, v = s.split("=", 1)
        opts[k.strip()] = v.strip()
    # 評価値の取り出しを単純にするため MultiPV=1 固定
    if opts.get("MultiPV", "1") != "1":
        log.warning("MultiPV は 1 に固定します")
    opts["MultiPV"] = "1"
    if "Threads" in opts:
        raise SystemExit("スレッド数は --option Threads ではなく --threads で指定してください")
    opts["Threads"] = str(cfg.threads)
    # 定跡は既定で使わない (全手を探索で指し、評価値も探索値にするため)。
    # --option BookFile=... や --option USI_OwnBook=true を指定すれば有効になる。
    opts.setdefault("USI_OwnBook", "false")
    if opts["USI_OwnBook"].lower() == "false" and "BookFile" not in opts:
        # やねうら王は USI_OwnBook=false でも isready のたびに BookFile の定跡ファイルを読みに行き、あれば
        # メモリに丸ごと読み込む (定跡ファイルの大きさだけ、エンジンのプロセスごとにメモリを使う。ファイルがないと
        # isready のたびに読みに行ってエラーを出す)。
        # 定跡を使わないなら読み込ませない (指し手・評価値は変わらない)
        opts["BookFile"] = "no_book"
    opts.setdefault("MaxMovesToDraw", str(cfg.max_moves))
    opts.setdefault("ConsiderationMode", "false")
    return list(opts.items())


def resolve_engine_specs(cfg: argparse.Namespace) -> dict[int, EngineSpec]:
    """--engine / --engine-black / --engine-white などから先手用・後手用の起動設定を決める。"""
    specs: dict[int, EngineSpec] = {}
    for side, name, ja in ((BLACK, "black", "先手用"), (WHITE, "white", "後手用")):
        path = getattr(cfg, f"engine_{name}") or cfg.engine
        if path is None:
            raise SystemExit("--engine (または --engine-black と --engine-white の両方) を指定してください")
        path = path.resolve()
        if not path.exists():
            raise SystemExit(f"{ja}エンジンが見つかりません: {path}")
        cwd = (getattr(cfg, f"engine_cwd_{name}") or cfg.engine_cwd or path.parent).resolve()
        opts = engine_options(cfg, getattr(cfg, f"option_{name}"))
        # 探索木の局面のファイルの相対パスは、本スクリプトを実行したフォルダから見た位置にする
        # (そのまま渡すとエンジンの作業フォルダから見た位置になる)
        opts = [(k, str(Path(v).resolve()) if k == SAMPLE_FILE_OPT and v else v) for k, v in opts]
        specs[side] = EngineSpec(path, cwd, tuple(opts))
    return specs


def check_sampling(cfg: argparse.Namespace) -> list[Path]:
    """探索木の局面の収集の指定を確かめ、書き出すファイルの元の名前 (tree.psv など) を返す。"""
    bases = []
    sides = ((BLACK, "先手用"), (WHITE, "後手用")) if cfg.separate_engines else ((BLACK, ""),)
    if all(sample_file_of(cfg.engine_specs[side]) is None for side, _ in sides):
        given = [f"--tree-sample-{key.replace('_', '-')}-{k}" for key, _, _ in SAMPLE_KIND_OPTS for k, _ in SAMPLE_KINDS
                 if getattr(cfg, f"tree_sample_{key}_{k}") is not None]
        if given:
            log.warning("--option %s=... がないので探索木の局面は集めません (%s は使われません)", SAMPLE_FILE_OPT, " ".join(given))
    for side, ja in sides:
        sp = cfg.engine_specs[side]
        base = sample_file_of(sp)
        if base is None:
            continue
        if not base.parent.is_dir():
            raise SystemExit(f"{SAMPLE_FILE_OPT} のフォルダがありません: {base.parent}")
        if base.resolve() in {cfg.output.resolve(), *([cfg.output_branch.resolve()] if cfg.output_branch else []),
                              *([cfg.output_better.resolve()] if cfg.output_better else [])}:
            raise SystemExit(f"{SAMPLE_FILE_OPT} に --output / --output-branch / --output-better と同じファイルは指定できません")
        rate = dict(sp.options).get(SAMPLE_RATE_OPT, "0")
        try:
            valid = 0.0 <= float(rate) <= 1.0
            ok = valid and float(rate) > 0.0
        except ValueError:
            valid = ok = False
        # --tree-sample-rate-<種類> のどれかが 0 より大きければ、--option の値が 0 でも集まる
        by_rate = sample_by_kind(cfg, sp).get(SAMPLE_RATE_OPT)
        if by_rate is not None and valid:
            ok = any(float(v) > 0.0 for k, v in by_rate.items() if k != "other" or sample_all_searches(cfg, sp))
            rate = " / ".join(f"{kja} {by_rate[k]}" for k, kja in SAMPLE_KINDS)
        if not ok:
            log.warning("%sエンジンの %s が %r なので、探索木の局面は集まりません (0 より大きく 1 以下を指定してください)",
                        ja, SAMPLE_RATE_OPT, rate)
        mode = sample_mode_of(sp)
        if mode not in ("Random", "DepthLeaf"):
            raise SystemExit(f"{SAMPLE_MODE_OPT} は Random か DepthLeaf を指定してください: {mode!r}")
        if base not in bases:
            bases.append(base)
    return bases


def report_sampling(cfg: argparse.Namespace) -> None:
    """探索木の局面の収集の設定を表示し、DepthLeaf で depth のない探索があれば警告する (思考量が決まってから呼ぶ)。"""
    sides = ((BLACK, "先手用"), (WHITE, "後手用")) if cfg.separate_engines else ((BLACK, ""),)
    for side, ja in sides:
        sp = cfg.engine_specs[side]
        if sample_file_of(sp) is None:
            continue
        mode = sample_mode_of(sp)
        rate = dict(sp.options).get(SAMPLE_RATE_OPT, "0")
        all_searches = sample_all_searches(cfg, sp)
        has_analysis = cfg.analysis_passes > 0 or bool(cfg.output_branch) or bool(cfg.output_better)
        if not all_searches and not has_analysis:
            log.warning("%sエンジンは解析の探索だけで探索木の局面を集める設定ですが、解析をしない "
                        "(--analysis-passes 0 で --output-branch / --output-better もない) ので、何も集まりません", ja)
        if mode == "DepthLeaf":
            used = [("解析", cfg.analysis_go_args)] if has_analysis else []
            if all_searches:
                used.append(("対局", cfg.play_go_args))
            for what, ga in used:
                if "depth" not in (ga or "").split():
                    log.warning("%sエンジンは %s=DepthLeaf ですが、%sの探索 (go %s) は depth の指定がないので、"
                                "探索木の局面は書き出されません", ja, SAMPLE_MODE_OPT, what, ga or "-")
        opts = dict(sp.options)
        leaf_desc = ""
        if mode == "DepthLeaf":
            leaf_desc = f", {SAMPLE_PER_SEARCH_OPT}={opts.get(SAMPLE_PER_SEARCH_OPT, '1')}" + "".join(
                f", {name}={opts.get(name, default)}" for name, default in SAMPLE_LEAF_OPTS)
            if opts.get("SearchTreeSampleWeight", "Uniform") not in ("Uniform", "Balanced"):
                raise SystemExit(f"SearchTreeSampleWeight は Uniform か Balanced を指定してください: "
                                 f"{opts.get('SearchTreeSampleWeight')!r}")
            if opts.get(SAMPLE_ROOT_OPT, "All") not in ("All", "BestMove"):
                raise SystemExit(f"{SAMPLE_ROOT_OPT} は All か BestMove を指定してください: {opts.get(SAMPLE_ROOT_OPT)!r}")
        elif any(name in opts for name, _ in SAMPLE_LEAF_OPTS):
            log.warning("%sエンジンの %s は Random なので、%s は使われません", ja, SAMPLE_MODE_OPT,
                        " / ".join(name for name, _ in SAMPLE_LEAF_OPTS if name in opts))
        by = sample_by_kind(cfg, sp)
        if mode != "DepthLeaf":
            unused = [n for n in (SAMPLE_PER_SEARCH_OPT, SAMPLE_ROOT_OPT) if n in by]
            if unused:
                log.warning("%sエンジンの %s は Random なので、--tree-sample-per-search-* / --tree-sample-root-* (%s) は"
                            "使われません", ja, SAMPLE_MODE_OPT, " / ".join(unused))
        if by:
            short = {SAMPLE_RATE_OPT: "Rate", SAMPLE_PER_SEARCH_OPT: "PerSearch", SAMPLE_ROOT_OPT: "Root"}
            leaf_desc += "  探索の種類ごと: " + " / ".join(
                f"{kja} " + " ".join(f"{short[n]}={by[n][k]}" for n in by) for k, kja in SAMPLE_KINDS)
        log.info("%s探索木の局面: %s=%s, %s=%s%s, 集める探索: %s", f"{ja}エンジンの" if ja else "", SAMPLE_MODE_OPT, mode,
                 SAMPLE_RATE_OPT, rate, leaf_desc, "すべて" if all_searches else "解析だけ")


def sample_files(bases: list[Path]) -> list[Path]:
    """プロセスごとのファイル (tree.w00.psv など。前回までの実行で書いたものも含む)。"""
    out: list[Path] = []
    for b in bases:
        out += sorted(p for p in b.parent.glob(f"{b.stem}.w*{b.suffix}") if p.is_file())
    return out


def worker_main(wid: int, shared: Shared, start_lines: list[str]) -> None:
    cfg = shared.cfg
    engine: Engines | None = None
    consecutive_errors = 0
    consecutive_timeouts = 0
    try:
        while True:
            spec: InputGame | None = None
            if shared.input_mode:
                if (spec := shared.take_input()) is None:
                    break
                game_no = spec.no
            elif (game_no := shared.take_game()) is None:
                break
            if engine is None:
                try:
                    engine = start_engines(cfg, wid, shared.io_log)
                except EngineError as e:
                    log.error("[w%d] エンジンの起動に失敗したため停止します: %s", wid, e)
                    shared.fail()
                    return
            rng = random.Random(cfg.seed * 1_000_003 + game_no + cfg.seed_salt * 0x9E3779B97F4A7C15)
            # --swap-colors: 奇数番の局は --engine-white 側の設定のエンジンが先手を指す
            seat = (WHITE, BLACK) if cfg.swap_colors and cfg.separate_engines and game_no % 2 else (BLACK, WHITE)
            try:
                t0 = time.monotonic()
                if spec is not None:
                    game = input_game(engine, spec, cfg)
                else:
                    game = play_game(engine, cfg, rng, start_lines, seat, game_no)
                t1 = time.monotonic()
                analyze_game(engine, game, cfg.analysis_go_args, cfg.analysis_use_book, cfg.analysis_passes,
                             cfg.analysis_order, cfg.analysis_engine)
                t2 = time.monotonic()
                branches: list[BranchRecord] | None = None
                if cfg.output_branch and not (cfg.skip_draw_games and game.result and game.result.winner is None):
                    branches = branch_game(engine, game, cfg, rng)
                t3 = time.monotonic()
                betters: tuple[list[BetterRecord], BetterStats] | None = None
                if cfg.output_better and not (cfg.skip_draw_games and game.result and game.result.winner is None):
                    betters = better_game(engine, game, cfg)
                t4 = time.monotonic()
            except ValueError as e:  # 開始局面ファイルの不備 (--input-psv では入力の対局の不備)
                consecutive_errors += 1
                log.error("game %d [w%d] を破棄: %s", game_no, wid, e)
                shared.finish_unwritten(game_no)
                if consecutive_errors >= 3:
                    log.error("[w%d] エラーが続いたため停止します", wid)
                    shared.fail()
                    return
                continue
            except EngineTimeout as e:
                # タイムアウトした対局は PSV にも棋譜にも書かず、局数にも数えずにやり直す。
                # エンジンは応答しない可能性があるので強制終了し、次の対局で起動し直す。
                consecutive_timeouts += 1
                log.warning("game %d [w%d]: タイムアウトしたため対局をなかったことにしてやり直します: %s",
                            game_no, wid, e)
                quit_engines(engine, force=True)
                engine = None
                shared.retry_game(timeout=True, game_no=game_no)
                if consecutive_timeouts >= cfg.max_consecutive_timeouts:
                    log.error("[w%d] タイムアウトが %d 局続いたため停止します", wid, consecutive_timeouts)
                    shared.fail()
                    return
                continue
            except EngineError as e:
                # エンジンの異常終了・非合法手なども、対局をなかったことにしてやり直す (エンジンは再起動する)
                consecutive_errors += 1
                log.error("game %d [w%d]: エンジンの異常のため対局をなかったことにしてやり直します: %s",
                          game_no, wid, e)
                quit_engines(engine, force=True)
                engine = None
                shared.retry_game(timeout=False, game_no=game_no)
                if consecutive_errors >= 3:
                    log.error("[w%d] エラーが続いたため停止します", wid)
                    shared.fail()
                    return
                continue
            consecutive_errors = 0
            consecutive_timeouts = 0
            if cfg.skip_draw_games and game.result and game.result.winner is None:
                log.info("game %d [w%d]: 引き分けのため書き出しません (%s)",
                         game_no, wid, game.result.reason)
                shared.finish_unwritten(game_no)
                continue
            arr, details = game_to_psv(game, cfg)
            pack = None
            if cfg.pack_out and not (cfg.pack_drop_max_moves and game.result and game.result.reason == "max_moves"):
                pack = game_to_pack(game, details, cfg)
            branch_out = None
            if branches is not None:
                b_rows, b_details, b_buckets = branches_to_psv(branches, cfg, rng)
                branch_out = (b_rows, b_details, b_buckets, branches)
            better_out = None
            if betters is not None:
                # 勝敗の抽選には別の乱数を使う (--output-better の有無で枝分かれ局面の勝敗が変わらないように)
                brng = random.Random(f"better-{cfg.seed}-{cfg.seed_salt}-{game_no}")
                bt_rows, bt_details = betters_to_psv(betters[0], cfg, brng)
                better_out = (bt_rows, bt_details, betters[1])
            shared.write(game_no, game, arr, details, t1 - t0, t2 - t1, wid, branch_out, t3 - t2, pack,
                         better_out, t4 - t3)
    except Exception:
        # 書き込みの失敗 (ディスクがいっぱいなど) や想定外の不具合。黙ってワーカーが消えると、
        # 残りのワーカーだけで続けたり「完了」と表示したりするので、全体を止めて知らせる
        log.exception("[w%d] 想定外のエラーのため全体を停止します", wid)
        shared.fail()
        if engine is not None:
            quit_engines(engine, force=True)
            engine = None
    finally:
        if engine is not None:
            quit_engines(engine)


def expand_input_paths(paths: list[Path]) -> list[Path]:
    """Windows のコマンドプロンプトは games*.psv を展開しないので、ワイルドカードはここで展開する。"""
    out: list[Path] = []
    for p in paths:
        if not p.exists() and any(ch in str(p) for ch in "*?["):
            matched = sorted(glob.glob(str(p)))
            if not matched:
                raise SystemExit(f"一致するファイルがありません: {p}")
            out += [Path(m) for m in matched]
        else:
            out.append(p)
    return out


def check_input_mode(cfg: argparse.Namespace, start_lines: list[str]) -> None:
    """--input-psv と一緒に使えない設定を確かめる。"""
    if cshogi is None:
        raise SystemExit("--input-psv には cshogi が必要です (pip install cshogi。AVX2 のない CPU では cshogi パッチの"
                         "setup.py でビルドしたもの)")
    for p in cfg.input_psv:
        if not p.is_file():
            raise SystemExit(f"入力 PSV がありません: {p}")
        if p.stat().st_size % PSV_STRUCT.size:
            log.warning("%s の大きさが 40 バイトの倍数ではありません。末尾の %d バイトは読みません",
                        p, p.stat().st_size % PSV_STRUCT.size)
    outs = [x.resolve() for x in (cfg.output, cfg.output_branch, cfg.output_better, cfg.pack_out) if x is not None]
    for p in cfg.input_psv:
        if p.resolve() in outs:
            raise SystemExit(f"入力 PSV と出力ファイルが同じです: {p}")
    if any(x is not None for x in (cfg.play_nodes, cfg.play_time, cfg.play_depth, cfg.play_clock, cfg.play_fischer)):
        raise SystemExit("--input-psv では対局しないので、--play-* は指定しないでください (思考量は --analysis-* で指定する)")
    if (cfg.analysis_nodes, cfg.analysis_time, cfg.analysis_depth) == (None, None, None):
        raise SystemExit("--input-psv では、解析の思考量を --analysis-nodes / --analysis-time / --analysis-depth で"
                         "指定してください")
    if cfg.analysis_passes < 1:
        raise SystemExit("--input-psv では --analysis-passes を 1 以上にしてください")
    # シャッフルした PSV では 1 局 1 局面ばかりになるので、エンジンを動かす前に先頭の局面で確かめる
    probe = PsvGameReader(cfg.input_psv)
    for _ in itertools.islice(probe, 2000):
        if probe.records >= 20000:
            break
    if probe.games >= 50 and probe.records < 2 * probe.games:
        raise SystemExit(f"入力 PSV の先頭 {probe.records:,} 局面を 1 局ずつに分けると {probe.games:,} 局になり、1 局あたり "
                         f"{probe.records / probe.games:.2f} 局面しかありません。シャッフルした PSV では対局の区切りがわからない"
                         "ので、kifu_convert.py などで作った未シャッフルの PSV を指定してください")
    if start_lines:
        raise SystemExit("--input-psv では --startpos-file は使えません (開始局面は入力 PSV の対局のもの)")
    if cfg.swap_colors:
        log.warning("--input-psv では先後を入れ替えて指すことがないので --swap-colors は無視します")
        cfg.swap_colors = False
    if cfg.games is not None and cfg.games < 1:
        raise SystemExit("--games は 1 以上を指定してください")


def load_start_lines(path: Path | None) -> list[str]:
    if path is None:
        return []
    lines = []
    # utf-8-sig: メモ帳などで BOM 付き UTF-8 で保存したファイルも読めるようにする
    for lineno, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        try:
            parse_start_line(s)  # 書式チェック
        except ValueError as e:
            raise SystemExit(f"開始局面ファイル {path} の {lineno} 行目を読めません: {e}") from None
        lines.append(s)
    if not lines:
        raise SystemExit(f"開始局面ファイルが空です: {path}")
    return lines


def parse_ply_range(s: str) -> tuple[int, int]:
    try:
        if "-" in s:
            a, b = (int(x) for x in s.split("-", 1))
        else:
            a = b = int(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"N か MIN-MAX の形式で指定してください: {s!r}") from None
    if a < 0 or b < a:
        raise argparse.ArgumentTypeError(f"不正な範囲です: {s!r}")
    return a, b


def parse_rescale(s: str) -> tuple[float, float]:
    try:
        a, b = (float(x) for x in s.split(":"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"S:S2 の形式で指定してください (例 1588:290): {s!r}") from None
    if not (a > 0 and b > 0 and math.isfinite(a) and math.isfinite(b)):
        raise argparse.ArgumentTypeError(f"S と S2 は正の値を指定してください: {s!r}")
    return a, b


def parse_clock(s: str) -> tuple[int, int]:
    """'X+Y' (秒、小数可) をミリ秒の (X, Y) にする。"""
    try:
        a, b = (float(x) for x in s.split("+"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"X+Y の形式で秒数を指定してください (例 60+1): {s!r}") from None
    if not (a >= 0 and b >= 0 and math.isfinite(a) and math.isfinite(b)):
        raise argparse.ArgumentTypeError(f"X と Y は 0 以上の秒数を指定してください: {s!r}")
    return round(a * 1000), round(b * 1000)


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


def fmt_sec(ms: int) -> str:
    return f"{ms / 1000:g}秒"


def go_args(nodes: int | None, movetime: int | None, depth: int | None) -> str:
    if nodes is not None:
        return f"nodes {nodes}"
    if movetime is not None:
        return f"movetime {movetime}"
    if depth is not None:
        return f"depth {depth}"
    raise ValueError("思考量が指定されていません")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="やねうら王の自己対局 + 逆順解析で tatara 用 PSV 教師データを生成する",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--engine", type=Path, default=None,
                   help="やねうら王の実行ファイル (先手・後手共通)。--engine-black と --engine-white を"
                        "両方指定するなら省略できる")
    p.add_argument("--engine-cwd", type=Path, default=None,
                   help="エンジンの作業ディレクトリ (EvalDir などの相対パスの基準)。"
                        "省略時は実行ファイルのあるディレクトリ")
    p.add_argument("--option", action="append", default=[], metavar="NAME=VALUE",
                   help="USI オプション (複数指定可、先手・後手共通)。例: --option USI_Hash=1024 --option EvalDir=eval "
                        "(Threads は --threads で指定。定跡は既定で無効: USI_OwnBook=false。そのときは BookFile=no_book も"
                        "既定にして、定跡ファイルをエンジンのメモリに読み込ませない)")
    eng = p.add_argument_group(
        "先手用・後手用エンジン (どれかを指定すると、先後が違う設定のとき別々のエンジンプロセスを使う)")
    for side, ja in (("black", "先手"), ("white", "後手")):
        eng.add_argument(f"--engine-{side}", type=Path, default=None,
                         help=f"{ja}用エンジンの実行ファイル (省略時は --engine)")
        eng.add_argument(f"--engine-cwd-{side}", type=Path, default=None,
                         help=f"{ja}用エンジンの作業ディレクトリ (省略時は --engine-cwd、それもなければ実行ファイルのあるディレクトリ)")
        eng.add_argument(f"--option-{side}", action="append", default=[], metavar="NAME=VALUE",
                         help=f"{ja}用エンジンだけに追加・上書きする USI オプション (複数指定可)")
        eng.add_argument(f"--score-rescale-{side}", type=parse_rescale, default=None, metavar="S:S2",
                         help=f"{ja}用エンジンが出した評価値の換算 (省略時は --score-rescale)。"
                              "先後で別々のエンジンを使うときだけ指定できる")
    eng.add_argument("--analysis-engine", choices=["mover", "black", "white"], default="mover",
                     help="棋譜解析に使うエンジン。mover=その局面の手番側のエンジン, "
                          "black=すべて --engine-black 側, white=すべて --engine-white 側 "
                          "(--swap-colors で先後を入れ替えた局でも同じエンジン)")
    eng.add_argument("--swap-colors", action="store_true",
                     help="1 局ごとに先後を入れ替える (偶数番の局は --engine-black 側が先手、奇数番の局は "
                          "--engine-white 側が先手)。--option-black などの設定・換算はエンジンについて回る")
    p.add_argument("--output", type=Path, required=True, help="出力 PSV ファイル (追記)")
    p.add_argument("--games", type=int, default=None,
                   help="対局数 (既定 100)。--input-psv では、この実行で解析する対局数の上限 (既定は入力のすべて)")
    p.add_argument("--workers", type=int, default=1,
                   help="並列に指す対局数 (1 対局につきエンジン 1 プロセス、先後で別々のエンジンなら 2 プロセス)")
    p.add_argument("--threads", type=int, default=4,
                   help="エンジン 1 プロセスあたりの探索スレッド数 (USI の Threads)。"
                        "2 以上だと探索が非決定的になり棋譜が散る")
    inp = p.add_argument_group(
        "棋譜 PSV の解析 (--input-psv): 対局の代わりに、kifu_convert.py などで作った未シャッフルの PSV の対局を解析する")
    inp.add_argument("--input-psv", type=Path, nargs="+", action="extend", default=[], metavar="PSV",
                     help="解析する PSV (複数可。並べた順に続けて読む。ワイルドカード可)。局面のつながりで 1 局ずつに分け、"
                          "勝敗は PSV の game_result を使う。--play-* は指定しない。思考量は --analysis-* で指定する")
    inp.add_argument("--input-score", choices=["ignore", "play"], default="ignore",
                     help="入力 PSV の評価値の扱い。ignore=使わない (評価値は解析だけで決める), play=対局時の評価値として "
                          "--score-select の候補に入れる (PSV の値のまま。--score-rescale の倍率は掛けない。"
                          "1 局の評価値がすべて 0 なら、評価値のない PSV とみなして使わない)")
    inp.add_argument("--input-append", action="store_true",
                     help="進み具合のファイル (出力.input-progress.json) がなく、出力ファイルにすでに中身があるときも追記する "
                          "(既定では、同じ入力を 2 度解析して重ならないよう止める)")
    play = p.add_argument_group("対局時の思考量 (どれか 1 つを必ず指定。--input-psv では指定しない)")
    g = play.add_mutually_exclusive_group()
    g.add_argument("--play-nodes", type=int, metavar="N", help="1 手あたりの探索ノード数 (go nodes N)")
    g.add_argument("--play-time", type=int, metavar="MS", help="1 手あたりの思考時間 ミリ秒 (go movetime MS)")
    g.add_argument("--play-depth", type=int, metavar="D", help="1 手あたりの探索深さ (go depth D)")
    g.add_argument("--play-clock", type=parse_clock, metavar="X+Y",
                   help="持ち時間制: 先手・後手それぞれ持ち時間 X 秒、使い切った後は 1 手 Y 秒の秒読み "
                        "(go btime wtime byoyomi)。例 60+1。Y=0 で切れ負け、X=0 で最初から秒読み。小数も可")
    g.add_argument("--play-fischer", type=parse_clock, metavar="X+Y",
                   help="フィッシャールール: 先手・後手それぞれ持ち時間 X 秒、1 手指すごとに Y 秒加算 "
                        "(go btime wtime binc winc)。例 60+1。小数も可")
    play.add_argument("--clock-margin", type=int, default=100, metavar="MS",
                      help="--play-clock / --play-fischer で、使える時間をこのミリ秒まで超えても時間切れにしない "
                           "(プロセス間通信や OS の遅れの分)。超えたら時間切れ負けとして終局する")
    ana = p.add_argument_group("逆順解析時の思考量 (省略時は対局時と同じ。--play-clock / --play-fischer のときは"
                               "解析するなら指定が必要)")
    g = ana.add_mutually_exclusive_group()
    g.add_argument("--analysis-nodes", type=int, metavar="N", help="1 局面あたりの探索ノード数")
    g.add_argument("--analysis-time", type=int, metavar="MS", help="1 局面あたりの思考時間 ミリ秒")
    g.add_argument("--analysis-depth", type=int, metavar="D", help="1 局面あたりの探索深さ")
    p.add_argument("--analysis-passes", type=int, default=1, metavar="N",
                   help="終局後の棋譜解析の回数。解析の向きは --analysis-order で指定する。0 で解析しない")
    p.add_argument("--analysis-order", choices=["alternate", "backward", "forward"], default="alternate",
                   help="棋譜解析の向き。alternate=奇数回目は終局側→開始局面、偶数回目は開始局面→終局側, "
                        "backward=毎回終局側→開始局面, forward=毎回開始局面→終局側")
    p.add_argument("--max-moves", type=int, default=320,
                   help="この手数を指し終えて詰んでいなければ引き分け (やねうら王 MaxMovesToDraw と同じ意味)")
    p.add_argument("--startpos-file", type=Path, default=None,
                   help="開始局面ファイル (1 行 1 局面: 'startpos moves ...' / 'sfen ...' / sfen 文字列)")
    p.add_argument("--startpos-order", choices=["random", "cycle", "first"], default="random",
                   help="開始局面ファイルからの選び方。random=毎局ランダム, cycle=局番号の順に 1 行ずつ "
                        "(各局面をほぼ同じ局数ずつ指す。やり直した対局の分だけ少しずれる), first=常に先頭の行")
    p.add_argument("--random-opening-ply", type=parse_ply_range, default="2", metavar="N|MIN-MAX",
                   help="開始局面から N 手をランダムな合法手で進める。'1-2' のように書くと局ごとに "
                        "1〜2 手からランダムに選ぶ。0 で無効 (これらの手の局面は教師に含めない)")
    p.add_argument("--random-opening-pieces", choices=["any", "pawn-rook", "multipv"], default="any",
                   help="ランダム手の選び方。any=すべての合法手, pawn-rook=歩と飛車の移動だけ (駒打ちは除く) で、"
                        "一度飛車を動かした側はそれ以降のランダム手を歩だけにする (先手・後手それぞれ。"
                        "開始局面ファイルの手順で飛車を動かした場合も含む), multipv=エンジンの MultiPV の上位 "
                        "--random-multipv 手のうち、最善手から --random-multipv-diff 以内の手から選ぶ (悪い手が混ざりにくい。"
                        "やねうら王の gensfen の random_multi_pv と同じ考え方)。指せる手がなければランダム手をそこで打ち切る")
    rmp = p.add_argument_group("--random-opening-pieces multipv の設定")
    rmp.add_argument("--random-multipv", type=int, default=8, metavar="N",
                     help="MultiPV の候補手の数")
    rmp.add_argument("--random-multipv-diff", type=int, default=150, metavar="CP",
                     help="最善手の評価値からこれ以上悪い手は候補にしない (USI の cp 単位、歩 = 100)")
    g = rmp.add_mutually_exclusive_group()
    g.add_argument("--random-multipv-depth", type=int, metavar="D",
                   help="MultiPV の探索深さ (省略時は対局時の思考量と同じ)")
    g.add_argument("--random-multipv-nodes", type=int, metavar="N", help="MultiPV の探索ノード数")
    rmp.add_argument("--record-random-moves", action=argparse.BooleanOptionalAction, default=True,
                     help="MultiPV のランダム手を指した局面も教師に書き出す (評価値は MultiPV 1 位の値。解析でも取り直す)。"
                          "ランダム手を増やしても序盤の局面が教師から抜けないようにするため。--no-record-random-moves で"
                          "書き出さない (any / pawn-rook のランダム手の局面は、不自然なので常に書き出さない)")
    br = p.add_argument_group(
        "枝分かれ局面 (--output-branch): 珍しい出力バケットの局面を増やす。本筋の対局と解析が終わった後に、"
        "1 手だけ別の手を指した局面を解析して別の PSV に書く (本筋の棋譜・評価値は変わらない)")
    br.add_argument("--output-branch", type=Path, default=None, metavar="PSV",
                    help="枝分かれ局面の出力 PSV (追記)。学習データには psv_shuffle で本筋と結合し、test 用には"
                         "本筋だけを使う。S-teacher (psv_fit_scale) も本筋だけで測る")
    br.add_argument("--branch-buckets", type=parse_buckets, default="0-7", metavar="LIST",
                    help="増やす出力バケット (BulletOu の k3k3 と同じ番号。8 = 両玉が自陣)。'0-7' や '0,1,3' の形")
    br.add_argument("--branch-per-position", type=int, default=2, metavar="N",
                    help="1 つの親局面から作る枝の最大数 (バケットを変える玉の手を優先)")
    br.add_argument("--branch-max-per-game", type=int, default=32, metavar="N",
                    help="1 局あたりの親局面の最大数 (候補からランダムに選ぶ。入玉で珍しいバケットが長く続く対局に"
                         "偏らないように)。0 で制限なし")
    br.add_argument("--branch-multipv", type=int, default=8, metavar="N", help="枝の候補を探す MultiPV の数")
    br.add_argument("--branch-max-score", type=int, default=2000, metavar="CP",
                    help="本筋の対局時の評価値の絶対値がこれを超える局面からは枝を出さない (USI の cp 単位)。"
                         "勝負が決まった局面は勝率がほぼ 0 か 1 で、学習の手がかりが少ないため。0 で制限なし")
    br.add_argument("--branch-diff", type=int, default=300, metavar="CP",
                    help="最善手からこれ以上悪い手は枝にしない (USI の cp 単位、歩 = 100)。玉の手は、玉の手と本筋の手を "
                         "searchmoves で読んだ中の最善 (MultiPV も読んだ局面ならその最善と高い方) と比べる")
    g = br.add_mutually_exclusive_group()
    g.add_argument("--branch-depth", type=int, metavar="D", help="枝の候補を探す MultiPV の探索深さ (既定 5)")
    g.add_argument("--branch-nodes", type=int, metavar="N", help="枝の候補を探す MultiPV の探索ノード数")
    br.add_argument("--branch-king-cross", action=argparse.BooleanOptionalAction, default=True,
                    help="バケットを変える玉の手 (指した後のバケットが --branch-buckets に入るもの) も、"
                         "最善手との差が --branch-diff 以内なら枝にする (両玉が自陣の局面からも枝が出る)")
    br.add_argument("--branch-analysis-passes", type=int, default=1, metavar="N",
                    help="枝分かれ局面を解析する回数 (思考量は --analysis-* と同じ。評価値の選び方は --score-select)")
    br.add_argument("--branch-result-scale", type=float, default=None, metavar="S",
                    help="枝分かれ局面の勝敗欄を、勝率 1 / (1 + exp(-評価値 / S)) で引いて決めるときの S "
                         "(--score-rescale 後の単位)。学習の wrm_target_scaling (S-teacher) と同じ値にする。"
                         "省略時は --score-mean-scale")
    bt = p.add_argument_group(
        "別の最善手の局面 (--output-better): 解析の最善手が本筋で指した手と違った局面から、その最善手を指した局面を"
        "解析して別の PSV に書く (本筋・枝分かれ局面の棋譜と評価値は変わらない)")
    bt.add_argument("--output-better", type=Path, default=None, metavar="PSV",
                    help="別の最善手の局面の出力 PSV (追記)。学習データには psv_shuffle で本筋と結合し、test 用には"
                         "本筋だけを使う。最善手は解析の最後の回のもの。序盤のランダムな手の局面からは作らない")
    bt.add_argument("--better-analysis-passes", type=int, default=1, metavar="N",
                    help="別の最善手の局面を解析する回数 (思考量は --analysis-* と同じ。評価値の選び方は --score-select)")
    bt.add_argument("--better-result-scale", type=float, default=None, metavar="S",
                    help="別の最善手の局面の勝敗欄を、勝率 1 / (1 + exp(-評価値 / S)) で引いて決めるときの S "
                         "(--score-rescale 後の単位)。学習の wrm_target_scaling (S-teacher) と同じ値にする。"
                         "省略時は --branch-result-scale (それもなければ --score-mean-scale)")
    p.add_argument("--seed", type=int, default=None,
                   help="ランダム序盤用の乱数 seed (局番号と組み合わせる)。省略時は実行ごとに変わる。"
                        "既存の出力に追記するときは、前回と同じ序盤にならないよう局番号の続きや既存の局面数を混ぜる")
    p.add_argument("--score-unit", choices=["internal", "cp"], default="internal",
                   help="PSV の score の単位。internal=やねうら王内部値 (歩=90、やねうら王の gensfen と同じ), "
                        "cp=USI 出力の cp (歩=100) のまま")
    p.add_argument("--score-select", choices=["maxabs", "mean", "mean-analysis", "last"], default="maxabs",
                   help="PSV に書く評価値の選び方。maxabs=対局時と全解析時のうち絶対値最大, "
                        "mean=対局時と全解析時の勝率平均 (確定した詰みがあれば詰みを優先), "
                        "mean-analysis=mean と同じだが対局時の評価値は使わず解析の評価値だけで平均, "
                        "last=最後の解析の評価値。score_select_compare.py で棋譜から比べられる")
    p.add_argument("--score-rescale", type=parse_rescale, default=None, metavar="S:S2",
                   help="エンジンの評価値を、勝率の係数 S の尺度から S2 の尺度に換算して書き出す "
                        "(評価値 × S2 / S。詰みと優等局面 / 劣等局面の ±31753 はそのまま)。S は psv_fit_scale.py で測った値で、"
                        "--score-unit の単位で指定する。例: --score-rescale 1588:290")
    p.add_argument("--score-mean-scale", type=float, default=None, metavar="SCALE",
                   help="mean / mean-analysis で使う評価値 → 勝率の係数: 勝率 = 1 / (1 + exp(-評価値 / SCALE))。"
                        "評価値の単位は --score-unit に従い、--score-rescale を使うときは換算後の単位。"
                        "学習側の設定に合わせる。省略時は --score-rescale の S2、それもなければ 600")
    p.add_argument("--mate-conflict", choices=["last", "skip"], default="last",
                   help="--score-select mean / mean-analysis で、手番側が詰ます詰みと詰まされる詰みが両方出た局面の扱い。"
                        "last=最後に出た詰みを採用, skip=その局面を書き出さない")
    p.add_argument("--prefer-exact", action=argparse.BooleanOptionalAction, default=True,
                   help="bestmove 直前の評価値が lowerbound/upperbound のとき、それより前の bound なしの評価値を使う。"
                        "bound 付きの値は「これ以上/以下」としか言っていないので、教師には確定した値を優先する (既定で有効)。"
                        "--no-prefer-exact で以前の動作 (bestmove 直前の最終評価値をそのまま使う。やねうら王の gensfen と同じ)")
    p.add_argument("--keep-unconfirmed-mates", action="store_true",
                   help="確定しない詰み (詰ます向きの upperbound / 詰まされる向きの lowerbound) も評価値の候補に残す "
                        "(以前の動作)。既定では候補から外し、候補が残らない局面は書き出さない")
    p.add_argument("--analysis-use-book", action="store_true",
                   help="逆順解析でもエンジン定跡を使う (既定は解析中だけ USI_OwnBook=false)")
    p.add_argument("--min-ply", type=int, default=1, help="gamePly がこれ未満の局面は書き出さない")
    p.add_argument("--skip-in-check", action="store_true", help="王手されている局面を書き出さない")
    p.add_argument("--skip-mate-scores", action="store_true", help="詰みスコアの局面を書き出さない")
    p.add_argument("--skip-draw-games", action="store_true", help="引き分けの対局を書き出さない")
    p.add_argument("--tree-sample-searches", choices=("auto", "analysis", "all"), default="auto",
                   help="探索木の局面 (--option SearchTreeSampleFile=...) を集める探索。analysis: 解析の探索 "
                        "(本筋・枝分かれ局面・--output-better の子局面) だけ。all: 対局と序盤の MultiPV も含むすべて。"
                        "auto (既定): SearchTreeSampleMode=DepthLeaf なら analysis、Random なら all")
    for kind, ja in (("main", "本筋の局面の解析"), ("branch", "枝分かれ局面 (--output-branch) の解析"),
                     ("better", "--output-better の子局面の解析")):
        p.add_argument(f"--tree-sample-rate-{kind}", type=sample_rate_arg, default=None, metavar="R",
                       help=f"{ja}の SearchTreeSampleRate (0〜1。DepthLeaf ではその探索で書き出すかどうかの確率)。"
                            "省略時は --option SearchTreeSampleRate の値")
        p.add_argument(f"--tree-sample-per-search-{kind}", type=nonneg_int_arg, default=None, metavar="N",
                       help=f"{ja}の SearchTreeSamplePerSearch (DepthLeaf で 1 回の探索から書き出す局面の上限。0 なら全部)。"
                            "省略時は --option SearchTreeSamplePerSearch の値 (なければ 1)")
        p.add_argument(f"--tree-sample-root-{kind}", choices=("All", "BestMove"), default=None,
                       help=f"{ja}で集める探索木の局面の SearchTreeSampleRoot (DepthLeaf だけ)。All: root のどの手の先からも。"
                            "BestMove: bestmove にした手の先からだけ。省略時は --option SearchTreeSampleRoot の値 (なければ All)")
    p.add_argument("--go-timeout", type=float, default=None,
                   help="1 回の go で bestmove を待つ秒数 (省略時は無制限)。超えた対局は PSV にも棋譜にも書かず、"
                        "局数にも数えずにやり直す (エンジンは再起動する)。--play-clock / --play-fischer の対局中は、"
                        "その手に使える時間にこの秒数を足した時間まで待つ")
    p.add_argument("--max-consecutive-timeouts", type=int, default=10, metavar="N",
                   help="1 つのワーカーでタイムアウトがこの局数続いたら停止する")
    p.add_argument("--isready-each-game", action=argparse.BooleanOptionalAction, default=True,
                   help="対局ごとに isready を送る。やねうら王は isready のたびに置換表の消去と探索スレッド"
                        "(探索の履歴を含む) の作り直しをするので、1 回に 50〜170 ミリ秒ほどかかる。"
                        "--no-isready-each-game なら最初の 1 回だけにし、以降の対局は usinewgame だけを送る "
                        "(今のやねうら王の usinewgame は何もしないので、置換表も探索の履歴も前局の内容が残る。"
                        "置換表は世代管理で順に上書きされる)")
    p.add_argument("--priority", choices=["normal", "below-normal", "idle"], default="normal",
                   help="本スクリプトとエンジンの CPU 優先度。below-normal にすると、生成中に PC で他の作業を"
                        "しても重くなりにくい (他に重い作業がなければ生成の速さは変わらない)")
    p.add_argument("--kifu-out", type=Path, default=None,
                   help="棋譜と局面ごとの評価値 (対局時/解析時/採用値) を JSONL で追記するファイル。"
                        "既に棋譜があれば、局番号は最後の局番号の続きから振る")
    p.add_argument("--pack-out", type=Path, default=None,
                   help="本筋の対局を、対局単位の棋譜 .pack にも追記するファイル (BulletOu の progress-train の --teacher に"
                        "使える)。指し手のある局面をすべて入れ、PSV に書かなかった局面の評価値は 32002 にする")
    p.add_argument("--pack-drop-max-moves", action="store_true",
                   help="最大手数で終わった対局を --pack-out に書かない (進行度の学習では、終局していない対局の"
                        "最後を「終盤」として教えないように付けるとよい)")
    p.add_argument("--engine-log", type=Path, default=None, help="USI 通信ログ (デバッグ用)")
    p.add_argument("--board", choices=["auto", "cshogi", "python"], default="auto",
                   help="盤面処理の実装。auto=cshogi が入っていれば cshogi、なければ純 Python, "
                        "cshogi=cshogi を使う (なければエラー), python=純 Python を使う")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    cfg = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if cfg.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    if cfg.board == "cshogi" and cshogi is None:
        raise SystemExit("cshogi が見つかりません (pip install cshogi)。--board python なら cshogi なしで動きます")
    cfg.board_impl = "cshogi" if cfg.board in ("auto", "cshogi") and cshogi is not None else "python"
    cfg.priority_flags = set_priority(cfg.priority)
    start_lines = load_start_lines(cfg.startpos_file)
    cfg.input_psv = expand_input_paths(cfg.input_psv)
    if cfg.input_psv:
        check_input_mode(cfg, start_lines)
        cfg.random_opening_ply = (0, 0)  # 序盤のランダム手は指さない (表示と確認のため)
        cfg.random_opening_pieces = "any"
        if cfg.games is None:
            cfg.games = 1 << 62  # 入力のすべて
    else:
        if all(x is None for x in (cfg.play_nodes, cfg.play_time, cfg.play_depth, cfg.play_clock, cfg.play_fischer)):
            raise SystemExit("対局時の思考量を --play-nodes / --play-time / --play-depth / --play-clock / --play-fischer の"
                             "どれかで指定してください (棋譜 PSV を解析するなら --input-psv)")
        if cfg.games is None:
            cfg.games = 100

    if cfg.threads < 1 or cfg.workers < 1:
        raise SystemExit("--threads と --workers は 1 以上を指定してください")
    if cfg.max_consecutive_timeouts < 1:
        raise SystemExit("--max-consecutive-timeouts は 1 以上を指定してください")
    if cfg.analysis_passes < 0:
        raise SystemExit("--analysis-passes は 0 以上を指定してください")
    cfg.engine_specs = resolve_engine_specs(cfg)
    cfg.separate_engines = cfg.engine_specs[BLACK] != cfg.engine_specs[WHITE]
    sample_bases = check_sampling(cfg)
    if sample_bases:
        # 例として、1 つ目のワーカーのエンジンが書くファイル名を表示する
        sides = [(BLACK, "b"), (WHITE, "w")] if cfg.separate_engines else [(BLACK, "")]
        ex = [per_process_sample_spec(cfg.engine_specs[side], 0, tag)[1] for side, tag in sides]
        log.info("探索木の局面は、エンジンのプロセスごとのファイルに追記します: %s など",
                 ", ".join(str(x) for x in ex if x is not None))

    if cfg.swap_colors and not cfg.separate_engines:
        log.warning("先手・後手が同じエンジンなので --swap-colors は意味がありません (無視します)")
    side_rescale = (cfg.score_rescale_black, cfg.score_rescale_white)
    if not cfg.separate_engines and any(r is not None for r in side_rescale):
        raise SystemExit("先手・後手が同じエンジンなので --score-rescale-black / --score-rescale-white は使えません。"
                         "--score-rescale を使ってください")
    rescale = tuple(r if r is not None else cfg.score_rescale for r in side_rescale)
    targets = {r[1] for r in rescale if r is not None}
    if len(targets) > 1:
        raise SystemExit("換算先の S2 は先手用・後手用で揃えてください (同じ尺度の教師にするため): "
                         + ", ".join(f"{r[0]:g}:{r[1]:g}" for r in rescale if r is not None))
    cfg.score_rescales = rescale
    cfg.score_factors = tuple(r[1] / r[0] if r is not None else 1.0 for r in rescale)
    if cfg.score_mean_scale is None:
        cfg.score_mean_scale = next(iter(targets)) if targets else 600.0
        if cfg.score_select in ("mean", "mean-analysis") and not targets:
            log.warning("--score-mean-scale が指定されていないので 600 を使います。psv_fit_scale.py で測った S "
                        "(学習の wrm_target_scaling と同じ値) を指定してください")
    if cfg.score_mean_scale <= 0:
        raise SystemExit("--score-mean-scale は正の値を指定してください")
    if cfg.score_select in ("last", "mean-analysis") and cfg.analysis_passes == 0:
        log.warning("--analysis-passes 0 で --score-select %s なので、対局時の評価値を使います", cfg.score_select)
    seed_given = cfg.seed is not None
    if cfg.seed is None:
        cfg.seed = int.from_bytes(os.urandom(4), "little")
    cfg.seed_salt = 0  # 同じ --seed で既存の出力に追記するとき、前回と同じ序盤を繰り返さないための値
    cfg.clock = None  # (mode, 持ち時間ms, 秒読み/加算ms)
    cfg.time_control_kif = None  # KIF の「持ち時間」に書く文字列
    if cfg.play_clock is not None or cfg.play_fischer is not None:
        mode = "byoyomi" if cfg.play_clock is not None else "fischer"
        main_ms, extra_ms = cfg.play_clock if cfg.play_clock is not None else cfg.play_fischer
        if mode == "byoyomi" and main_ms == 0 and extra_ms == 0:
            raise SystemExit("--play-clock は持ち時間か秒読みの少なくとも一方を 0 より大きくしてください")
        if mode == "fischer" and main_ms == 0:
            raise SystemExit("--play-fischer の持ち時間 X は 0 より大きくしてください (1 手目を指す時間がありません)")
        if cfg.clock_margin < 0:
            raise SystemExit("--clock-margin は 0 以上を指定してください")
        cfg.clock = (mode, main_ms, extra_ms)
        cfg.play_go_args = None
        if mode == "byoyomi":
            cfg.play_desc = (f"持ち時間 {fmt_sec(main_ms)} + 秒読み {fmt_sec(extra_ms)}" if extra_ms
                             else f"持ち時間 {fmt_sec(main_ms)} 切れ負け")
            cfg.time_control_kif = (f"{fmt_sec(main_ms)}+秒読み{fmt_sec(extra_ms)}" if extra_ms
                                    else f"{fmt_sec(main_ms)}切れ負け")
        else:
            cfg.play_desc = f"フィッシャー 持ち時間 {fmt_sec(main_ms)} + 1手 {fmt_sec(extra_ms)} 加算"
            cfg.time_control_kif = f"{fmt_sec(main_ms)}+1手ごとに{fmt_sec(extra_ms)}加算"
        cfg.play_desc += f" (時間切れの猶予 {cfg.clock_margin}ms)"
    elif cfg.input_psv:
        cfg.play_go_args = None
        cfg.play_desc = "なし (--input-psv)"
    else:
        cfg.play_go_args = go_args(cfg.play_nodes, cfg.play_time, cfg.play_depth)
        cfg.play_desc = f"go {cfg.play_go_args}"
        if cfg.play_time is not None:
            cfg.time_control_kif = f"1手{fmt_sec(cfg.play_time)}"
    if (cfg.analysis_nodes, cfg.analysis_time, cfg.analysis_depth) == (None, None, None):
        if cfg.clock is not None and cfg.analysis_passes > 0:
            raise SystemExit("--play-clock / --play-fischer で解析する (--analysis-passes 1 以上) ときは、"
                             "解析の思考量を --analysis-nodes / --analysis-time / --analysis-depth で指定してください")
        cfg.analysis_go_args = cfg.play_go_args or ""
    else:
        cfg.analysis_go_args = go_args(cfg.analysis_nodes, cfg.analysis_time, cfg.analysis_depth)

    cfg.random_multipv_go_args = None
    if cfg.random_opening_pieces == "multipv":
        if cfg.random_multipv < 2:
            raise SystemExit("--random-multipv は 2 以上を指定してください")
        if cfg.random_multipv_diff < 0:
            raise SystemExit("--random-multipv-diff は 0 以上を指定してください")
        if cfg.random_multipv_depth is not None or cfg.random_multipv_nodes is not None:
            cfg.random_multipv_go_args = go_args(cfg.random_multipv_nodes, None, cfg.random_multipv_depth)
        elif cfg.play_go_args is not None:
            cfg.random_multipv_go_args = cfg.play_go_args
        else:
            raise SystemExit("--play-clock / --play-fischer で --random-opening-pieces multipv を使うときは、"
                             "--random-multipv-depth か --random-multipv-nodes を指定してください")

    cfg.branch_go_args = None
    if cfg.output_branch:
        if cfg.output_branch.resolve() == cfg.output.resolve():
            raise SystemExit("--output-branch は --output と別のファイルにしてください")
        if not cfg.analysis_go_args:
            raise SystemExit("--output-branch を使うときは、枝分かれ局面の解析の思考量を "
                             "--analysis-nodes / --analysis-time / --analysis-depth で指定してください")
        for name in ("branch_per_position", "branch_multipv", "branch_analysis_passes"):
            if getattr(cfg, name) < 1:
                raise SystemExit(f"--{name.replace('_', '-')} は 1 以上を指定してください")
        if cfg.branch_max_per_game < 0 or cfg.branch_diff < 0:
            raise SystemExit("--branch-max-per-game と --branch-diff は 0 以上を指定してください")
        cfg.branch_go_args = go_args(cfg.branch_nodes, None, cfg.branch_depth if cfg.branch_depth is not None
                                     else (None if cfg.branch_nodes is not None else 5))
        if cfg.branch_result_scale is None:
            cfg.branch_result_scale = cfg.score_mean_scale
            log.warning("--branch-result-scale が指定されていないので %g を使います。学習の wrm_target_scaling "
                        "(本筋で測った S-teacher) と同じ値を指定してください", cfg.branch_result_scale)
        if cfg.branch_result_scale <= 0:
            raise SystemExit("--branch-result-scale は正の値を指定してください")

    if cfg.output_better:
        outs = [cfg.output.resolve()] + ([cfg.output_branch.resolve()] if cfg.output_branch else [])
        if cfg.output_better.resolve() in outs:
            raise SystemExit("--output-better は --output / --output-branch と別のファイルにしてください")
        if cfg.analysis_passes < 1:
            raise SystemExit("--output-better は解析の最善手を使うので、--analysis-passes を 1 以上にしてください")
        if not cfg.analysis_go_args:
            raise SystemExit("--output-better を使うときは、解析の思考量を "
                             "--analysis-nodes / --analysis-time / --analysis-depth で指定してください")
        if cfg.better_analysis_passes < 1:
            raise SystemExit("--better-analysis-passes は 1 以上を指定してください")
        if cfg.better_result_scale is None:
            cfg.better_result_scale = cfg.branch_result_scale or cfg.score_mean_scale
            log.warning("--better-result-scale が指定されていないので %g を使います。学習の wrm_target_scaling "
                        "(本筋で測った S-teacher) と同じ値を指定してください", cfg.better_result_scale)
        if cfg.better_result_scale <= 0:
            raise SystemExit("--better-result-scale は正の値を指定してください")

    if (not cfg.input_psv and cfg.games > 1 and not start_lines and cfg.random_opening_ply[1] == 0
            and cfg.threads == 1):
        log.warning("開始局面ファイル・ランダム序盤なし、かつ 1 スレッドです。"
                    "探索が決定的だと毎局同じ棋譜になります")
    cpus = os.cpu_count() or 1
    if cfg.workers * cfg.threads > cpus:
        log.warning("workers(%d) x threads(%d) = %d が論理 CPU 数 %d を超えています。"
                    "時間で思考量を決める場合 (movetime・持ち時間制) は 1 手あたりの探索量が減ります",
                    cfg.workers, cfg.threads, cfg.workers * cfg.threads, cpus)

    if sample_bases:
        report_sampling(cfg)

    def rescale_desc(r: tuple[float, float] | None) -> str:
        return f"換算 S={r[0]:g} → {r[1]:g} (×{r[1] / r[0]:.4f})" if r else "換算なし"

    if cfg.separate_engines:
        for side, ja in ((BLACK, "先手用"), (WHITE, "後手用")):
            sp = cfg.engine_specs[side]
            extra = getattr(cfg, f"option_{('black', 'white')[side]}")
            log.info("%sエンジン=%s cwd=%s%s %s", ja, sp.path, sp.cwd,
                     f" 追加オプション {' '.join(extra)}" if extra else "", rescale_desc(cfg.score_rescales[side]))
        log.info("解析に使うエンジン: %s%s (先後別エンジンのため 1 対局につき 2 プロセス、置換表も 2 つ確保します)",
                 {"mover": "手番側", "black": "先手用 (--engine-black 側)",
                  "white": "後手用 (--engine-white 側)"}[cfg.analysis_engine],
                 " / 1 局ごとに先後を入れ替え" if cfg.swap_colors else "")
    else:
        sp = cfg.engine_specs[BLACK]
        log.info("engine=%s cwd=%s", sp.path, sp.cwd)
    log.info("output=%s seed=%d 盤面処理=%s", cfg.output, cfg.seed, cfg.board_impl)
    log.info("評価値の選び方: %s%s (単位 %s)%s", cfg.score_select,
             f" scale={cfg.score_mean_scale:g} 詰みの食い違い={cfg.mate_conflict}"
             if cfg.score_select in ("mean", "mean-analysis") else "", cfg.score_unit,
             "" if cfg.separate_engines else " " + rescale_desc(cfg.score_rescales[BLACK]))
    if cfg.input_psv:
        total = sum(p.stat().st_size // PSV_STRUCT.size for p in cfg.input_psv)
        log.info("入力: %s (%d ファイル, %d 局面) 入力の評価値: %s / 進み具合: %s",
                 cfg.input_psv[0] if len(cfg.input_psv) == 1 else f"{cfg.input_psv[0]} ほか",
                 len(cfg.input_psv), total, {"ignore": "使わない", "play": "対局時の評価値として候補に入れる"}[cfg.input_score],
                 input_progress_path(cfg.output))
    log.info("対局: %s / 解析: go %s x %d回 (%s) / Threads=%d workers=%d ランダム序盤=%s手%s",
             cfg.play_desc, cfg.analysis_go_args or "-", cfg.analysis_passes, cfg.analysis_order,
             cfg.threads, cfg.workers,
             "%d" % cfg.random_opening_ply[0] if cfg.random_opening_ply[0] == cfg.random_opening_ply[1]
             else "%d〜%d" % cfg.random_opening_ply,
             {"pawn-rook": " (歩と飛車のみ、飛車を動かした側は歩のみ)",
              "multipv": f" (MultiPV {cfg.random_multipv} の上位から、最善手との差 {cfg.random_multipv_diff}cp 以内、"
                         f"go {cfg.random_multipv_go_args})"}.get(cfg.random_opening_pieces, ""))
    if cfg.output_branch:
        log.info("枝分かれ: output=%s バケット %s / 親 1 局 %s局面まで / 1 局面 %d 手まで / MultiPV %d (go %s) "
                 "最善手との差 %dcp 以内 / 親の評価値 |cp| %s / 玉の手でバケットを変える枝 %s / 解析 go %s x %d回 / "
                 "勝敗は σ(評価値/%g) で抽選",
                 cfg.output_branch, ",".join(map(str, sorted(cfg.branch_buckets))),
                 cfg.branch_max_per_game or "無制限", cfg.branch_per_position, cfg.branch_multipv,
                 cfg.branch_go_args, cfg.branch_diff,
                 f"{cfg.branch_max_score} 以下" if cfg.branch_max_score > 0 else "制限なし",
                 "あり" if cfg.branch_king_cross else "なし",
                 cfg.analysis_go_args, cfg.branch_analysis_passes, cfg.branch_result_scale)
    if cfg.output_better:
        log.info("別の最善手の局面: output=%s 解析 go %s x %d回 / 勝敗は σ(評価値/%g) で抽選",
                 cfg.output_better, cfg.analysis_go_args, cfg.better_analysis_passes, cfg.better_result_scale)
    if not cfg.isready_each_game or cfg.priority != "normal":
        log.info("isready: %s / 優先度: %s",
                 "対局ごと" if cfg.isready_each_game else "最初の 1 回だけ (以降は usinewgame のみ)", cfg.priority)
    if cfg.clock is not None:
        names = {o.split("=", 1)[0].strip() for o in cfg.option + cfg.option_black + cfg.option_white}
        if not {"NetworkDelay", "NetworkDelay2"} & names:
            log.info("やねうら王は通信の遅れを見込んで NetworkDelay / NetworkDelay2 (既定 120 / 1120 ミリ秒) だけ"
                     "早めに指します。短い持ち時間では --option NetworkDelay=0 --option NetworkDelay2=0 などで調整できます")

    shared = Shared(cfg)
    if cfg.input_psv:
        pass
    elif shared.next_game > 0:
        log.info("%s に前回までの棋譜があるので、局番号 %d から続けます", cfg.kifu_out, shared.next_game)
    elif seed_given and shared.existing_records > 0:
        # 局番号が 0 からになるので、そのままだと前回と同じ seed・局番号の組で同じ序盤 (1 スレッドの
        # 深さ・ノード指定なら同じ棋譜) を繰り返してしまう。既存の局面数を seed に混ぜて変える
        cfg.seed_salt = shared.existing_records
        log.info("%s に既存の局面が %d あるので、前回と同じ序盤にならないよう seed を変えて続けます",
                 cfg.output, shared.existing_records)
    threads = [
        threading.Thread(target=worker_main, args=(w, shared, start_lines), name=f"worker{w}",
                         daemon=True)
        for w in range(cfg.workers)
    ]
    for t in threads:
        t.start()
    try:
        while any(t.is_alive() for t in threads):
            for t in threads:
                t.join(timeout=0.5)
    except KeyboardInterrupt:
        log.warning("中断要求を受けました。進行中の対局が終わり次第終了します (もう一度 Ctrl+C で即終了)")
        shared.stop.set()
        try:
            for t in threads:
                t.join()
        except KeyboardInterrupt:
            pass
    finally:
        shared.close()
    if cfg.input_psv:
        log.info("%s", shared.input_summary())
        with shared.lock:
            log.info("入力の進み具合: %s", shared.input_progress())
        if shared.input_done_below >= shared.reader.next_no and not shared.input_inflight and not shared.failed:
            if shared.reader.records + shared.input_records_start >= shared.reader.total:
                log.info("入力 PSV をすべて解析し終えました (%s)", input_progress_path(cfg.output))
    log.info("完了: %d 局, %d 局面 → %s (%d bytes)%s", shared.games_done, shared.positions,
             cfg.output, cfg.output.stat().st_size if cfg.output.exists() else 0,
             "".join(f"  {label}でやり直した対局 {n}" for label, n in
                     (("タイムアウト", shared.timeouts), ("エンジンの異常", shared.engine_errors)) if n))
    if cfg.output_branch:
        log.info("%s → %s", shared.branch_summary(), cfg.output_branch)
    if cfg.output_better:
        log.info("%s → %s", shared.better_summary(), cfg.output_better)
    if sample_bases:
        files = sample_files(sample_bases)
        n = sum(p.stat().st_size // SAMPLE_RECORD for p in files)
        log.info("探索木の局面: %d ファイル, %d 局面 (前回までの分も含む) → %s", len(files), n,
                 ", ".join(str(b.with_name(f"{b.stem}.w*{b.suffix}")) for b in sample_bases))
    if shared.unconfirmed_skipped:
        log.info("評価値の候補がすべて確定しない詰みだったため書き出さなかった局面: %d", shared.unconfirmed_skipped)
    if shared.opening_games:
        log.info("%s", shared.opening_summary())
        expected = cfg.games * 10 ** (-shared.opening_log10_mean())  # 誕生日の問題による、同じ序盤になる対局の割合の目安
        if expected > 0.01:
            log.warning("手順の多さ 10^%.1f 通りに対して %d 局なので、同じ序盤の対局がおよそ %.0f%% 以上になる見込みです "
                        "(手順の入れ替わりがあるので実際はもっと多い)。--random-opening-ply / --random-multipv / "
                        "--random-multipv-diff を増やしてください", shared.opening_log10_mean(), cfg.games,
                        min(100.0, 100 * expected))
        if shared.opening_repeats / shared.opening_games > 0.01:
            log.warning("同じ序盤から始まった対局が 1%% を超えています。--threads 1 では探索が決定的なので、"
                        "それらは最後まで同じ棋譜になります。--random-opening-ply を増やすか、--random-multipv を"
                        "増やすか、--random-multipv-diff を広げてください")
    if cfg.clock is not None and shared.games_done:
        if cfg.separate_engines:
            log.info("時間切れ負け: %s %d局 / %s %d局",
                     cfg.engine_specs[BLACK].path.stem + " (--engine-black 側)", shared.time_losses[BLACK],
                     cfg.engine_specs[WHITE].path.stem + " (--engine-white 側)", shared.time_losses[WHITE])
        else:
            log.info("時間切れ負け: %d局", shared.time_losses[0])
    if cfg.separate_engines and shared.games_done and not cfg.input_psv:  # --input-psv の勝敗は棋譜のもの
        a, b, d = shared.engine_score
        names = [f"{cfg.engine_specs[s].path.stem} ({ja})" for s, ja in ((BLACK, "--engine-black 側"),
                                                                       (WHITE, "--engine-white 側"))]
        n = a + b + d
        log.info("エンジン別の勝敗: %s %d勝 / %s %d勝 / 引き分け %d (%s の勝率 %.1f%%%s)",
                 names[0], a, names[1], b, d, names[0], 100.0 * (a + 0.5 * d) / n,
                 "、先後入替あり" if cfg.swap_colors else "、先後固定のため先手有利の分も含む")
    if shared.failed:
        log.error("エラーのため途中で停止しました (上のエラーを確認してください)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
