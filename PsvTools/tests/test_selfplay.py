#!/usr/bin/env python3
"""yo_selfplay_psv.py と psv_rescore.py の自動テスト。偽のエンジン (fake_engine.py) を使って、スクリプトを実際に動かす。

    python -m unittest discover -s tests          (PsvTools のフォルダで。1〜2 分)

必要なもの: numpy、cshogi (なければ全部飛ばす)
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import io
import json
import logging
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
sys.path.insert(0, str(TOOLS))

from psvlib import psv_common as common  # noqa: E402
import psv_rescore  # noqa: E402
from psvlib import usi_engine  # noqa: E402
import yo_selfplay_psv as selfplay  # noqa: E402
from psvlib.shogi_board import Position  # noqa: E402

try:
    import cshogi
except ImportError:
    cshogi = None

ENGINE = str(HERE / "fake_engine.py")
PLAY = ["--engine", ENGINE, "--threads", "1", "--play-depth", "1", "--analysis-depth", "1", "--seed", "7"]
ANALYZE = ["--engine", ENGINE, "--threads", "1", "--analysis-depth", "1"]
RESCORE = ["--engine", ENGINE, "--depth", "1", "--no-dedup", "--result-scale", "500", "--check-sample", "10"]


def command(script: str, *args: object) -> list[str]:
    return [sys.executable, str(TOOLS / script), *map(str, args)]


def kill_after(cmd: list[str], seconds: float, delay: float, until: Path | None = None) -> int:
    """cmd を動かし、(until ができてから) seconds 秒たったら強制終了する。終了コードを返す (先に終わっていれば 0)。"""
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={**os.environ, "FAKE_DELAY": str(delay)})
    limit = time.monotonic() + 60
    while until is not None and not until.exists() and p.poll() is None and time.monotonic() < limit:
        time.sleep(0.02)
    try:
        p.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        p.kill()
    return p.wait()


@unittest.skipIf(cshogi is None, "cshogi がない")
class Base(unittest.TestCase):
    source: Path  # 偽のエンジンで作った教師 (対局の順の PSV)
    source_kifu: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls._cls_tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.source = Path(cls._cls_tmp.name) / "source.psv"
        cls.source_kifu = cls.source.with_suffix(".jsonl")
        cls.run_main(selfplay, *PLAY, "--games", 40, "--output", cls.source, "--kifu-out", cls.source_kifu)

    @classmethod
    def tearDownClass(cls) -> None:
        gc.collect()
        cls._cls_tmp.cleanup()

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        gc.collect()  # Windows では開いたままのファイル (memmap) があると消せない
        self._tmp.cleanup()

    @staticmethod
    def run_main(module, *args: object, code: int = 0) -> str:
        """main() を動かして、表示された文字をすべて返す。"""
        out = io.StringIO()
        handler = logging.StreamHandler(out)
        root = logging.getLogger()
        root.addHandler(handler)
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                got = module.main([str(a) for a in args])
        finally:
            root.removeHandler(handler)
        assert got == code, f"終了コード {got}\n{out.getvalue()}"
        return out.getvalue()

    def fails(self, pattern: str, module, *args: object) -> None:
        """メッセージ pattern を出して、始める前に止まる。"""
        with self.assertRaisesRegex(SystemExit, pattern):
            self.run_main(module, *args)

    def records(self, path: Path) -> np.ndarray:
        """PSV のレコードを並べ替えたもの (書いた順によらずに比べる用)。"""
        return np.sort(np.fromfile(path, dtype="V40"))

    def check_pair(self, psv: Path, kifu: Path) -> list[dict]:
        """PSV と棋譜の局が 1 つずつ対応している (局面数がすべて一致する)。"""
        games = [json.loads(ln) for ln in kifu.read_text(encoding="utf-8").splitlines()]
        written = [n for g in games if (n := sum(p["written"] for p in g["plies"]))]
        ply = common.plies_of(np.fromfile(psv, np.uint8).reshape(-1, 40))
        starts = np.flatnonzero(common.is_game_start(ply, None))
        self.assertEqual(np.diff(np.append(starts, len(ply))).tolist(), written)
        numbers = [g["game"] for g in games]
        self.assertEqual(len(set(numbers)), len(numbers))
        return games


class OutputTests(Base):
    def test_wrong_kind_of_file_is_not_touched(self) -> None:
        for option, src in (("--pack-out", self.source), ("--kifu-out", self.source), ("--output-better", self.source_kifu),
                            ("--output-branch", self.source_kifu)):
            path = self.dir / "teacher.dat"
            path.write_bytes(src.read_bytes())
            extra = ["--branch-depth", 1] if option == "--output-branch" else []
            with self.subTest(option):
                self.fails("ではない", selfplay, *PLAY, "--output", self.dir / "o.psv", option, path, *extra)
                self.assertEqual(path.read_bytes(), src.read_bytes())
        path.write_bytes(self.source_kifu.read_bytes())
        self.fails("ではない", selfplay, *PLAY, "--output", path)
        self.assertEqual(path.read_bytes(), self.source_kifu.read_bytes())

    def test_same_file_twice(self) -> None:
        o = self.dir / "o.psv"
        for option in ("--pack-out", "--kifu-out", "--output-better"):
            with self.subTest(option):
                self.fails("同じ", selfplay, *PLAY, "--output", o, option, self.dir / "x" / ".." / "o.psv")
        src = self.dir / "in.psv"
        src.write_bytes(self.source.read_bytes())
        self.fails("同じ", selfplay, *ANALYZE, "--input-psv", src, "--output", o, "--kifu-out", src)
        self.assertEqual(src.read_bytes(), self.source.read_bytes())

    def test_append(self) -> None:
        o, k, p = self.dir / "o.psv", self.dir / "o.jsonl", self.dir / "o.pack"
        args = [*PLAY, "--output", o, "--kifu-out", k, "--pack-out", p]
        self.run_main(selfplay, *args, "--games", 5)
        first = o.read_bytes()
        self.run_main(selfplay, *args, "--games", 4)
        self.assertEqual(o.read_bytes()[:len(first)], first)
        self.assertEqual(len(self.check_pair(o, k)), 9)
        self.assertEqual(selfplay.scan_pack(p), (9, p.stat().st_size))


class OptionTests(Base):
    def test_misspelled_option(self) -> None:
        o = self.dir / "o.psv"
        self.fails("EvalDri.*EvalDir", selfplay, *PLAY, "--output", o, "--option", "EvalDri=eval")
        self.fails("EvalDri", selfplay, *PLAY, "--output", o, "--option-white", "EvalDri=eval")
        self.fails("FVSCALE", psv_rescore, self.source, *RESCORE, "--output", o, "--option", "FVSCALE=20")
        self.assertFalse(o.exists())

    def test_option_names_ignore_case(self) -> None:
        self.run_main(selfplay, *PLAY, "--games", 1, "--output", self.dir / "o.psv", "--option", "evaldir=eval")

    def test_seed_does_not_repeat_after_a_million_games(self) -> None:
        self.assertNotEqual(selfplay.game_rng(5, 0, 1_000_003).random(), selfplay.game_rng(6, 0, 0).random())
        self.assertEqual(selfplay.game_rng(5, 0, 9).random(), random.Random(5 * 1_000_003 + 9).random())


class RandomOpeningTests(Base):
    def test_only_even_numbers_are_accepted(self) -> None:
        for text, want in (("0", (0, 0)), ("2", (2, 2)), ("10-16", (10, 16)), ("0-4", (0, 4))):
            self.assertEqual(selfplay.parse_even_ply_range(text), want)
        for text in ("1", "1-2", "2-3", "11-15"):
            with self.assertRaisesRegex(argparse.ArgumentTypeError, "偶数"):
                selfplay.parse_even_ply_range(text)

    def test_only_even_plies_are_played(self) -> None:
        """範囲の中の偶数がすべて選ばれ、奇数は選ばれない (教師の最初の局面の手数 = ランダム手の数 + 1)。"""
        kifu = self.dir / "a.jsonl"
        self.run_main(selfplay, *PLAY, "--games", 60, "--random-opening-ply", "2-6",
                      "--output", self.dir / "a.psv", "--kifu-out", kifu)
        self.assertEqual(self.random_plies(kifu), {2, 4, 6})

    @staticmethod
    def random_plies(kifu: Path) -> set[int]:
        got = set()
        for line in kifu.read_text(encoding="utf-8").splitlines():
            game = json.loads(line)
            got.add(game["plies"][0]["ply"] - 1)
        return got


class SelfplayResumeTests(Base):
    def test_killed_many_times(self) -> None:
        o, k, p, b = (self.dir / n for n in ("o.psv", "o.jsonl", "o.pack", "b.psv"))
        args = [*PLAY, "--workers", 3, "--output", o, "--kifu-out", k, "--pack-out", p, "--output-better", b]
        rng = random.Random(1)
        for _ in range(6):
            kill_after(command("yo_selfplay_psv.py", *args, "--games", 100000), rng.uniform(0.3, 1.0), 0.0003,
                       selfplay.selfplay_progress_path(o))
        self.run_main(selfplay, *args, "--games", 3)
        games = self.check_pair(o, k)
        self.assertGreater(len(games), 10)
        self.assertEqual(selfplay.scan_pack(p), (len(games), p.stat().st_size))
        self.assertEqual(b.stat().st_size // 40, sum(bool(x.get("psv")) for g in games for x in g["better"]))

    def test_stopped_between_two_files(self) -> None:
        """1 局を書いている途中の、どのファイルの後で止まっても、続きから正しく追記できる (最初の 1 局でも)。"""
        for stop_at in range(1, 13):
            with self.subTest(stop_at):
                d = self.dir / str(stop_at)
                d.mkdir()
                o, k, p, b = (d / n for n in ("o.psv", "o.jsonl", "o.pack", "b.psv"))
                args = [*PLAY, "--output", o, "--kifu-out", k, "--pack-out", p, "--output-better", b]
                write, calls = selfplay.OutputFiles.write, [0]

                def stop(files, key, data):
                    calls[0] += 1
                    if calls[0] == stop_at:
                        write(files, key, data[:len(data) // 2])
                        raise OSError("ここで止まる")
                    write(files, key, data)

                with mock.patch.object(selfplay.OutputFiles, "write", stop):
                    self.run_main(selfplay, *args, "--games", 5, code=1)
                self.run_main(selfplay, *args, "--games", 2)
                games = self.check_pair(o, k)
                self.assertEqual(len(games), (stop_at - 1) // 4 + 2)
                self.assertEqual(selfplay.scan_pack(p), (len(games), p.stat().st_size))

    def test_orphan_game_without_progress_file(self) -> None:
        """進み具合のファイルがない (前の版の) 出力でも、棋譜のない最後の 1 局を取り除く。"""
        psv = self.source.read_bytes()
        lines = self.source_kifu.read_bytes().splitlines(keepends=True)
        end = np.cumsum([ln.count(b'"written": true') for ln in lines]) * 40
        o, k = self.dir / "o.psv", self.dir / "o.jsonl"
        for n in range(2, len(lines)):
            o.write_bytes(psv[:end[n]])
            k.write_bytes(b"".join(lines[:n]))
            with self.subTest(n), self.assertLogs(level="WARNING"):
                selfplay.trim_orphan_game(o, k)
            self.assertEqual(o.stat().st_size, end[n - 1])

    def test_replaced_output_is_not_cut(self) -> None:
        """出力を別のファイルに差し替えたら、前回の記録で切り詰めない。"""
        o = self.dir / "o.psv"
        self.run_main(selfplay, *PLAY, "--games", 2, "--output", o)
        o.write_bytes(self.source.read_bytes())
        self.assertIn("前回の記録", self.run_main(selfplay, *PLAY, "--games", 1, "--output", o))
        self.assertEqual(o.read_bytes()[:self.source.stat().st_size], self.source.read_bytes())

    def test_ctrl_c(self) -> None:
        """1 回目の Ctrl+C は進行中の対局を書き終えてから、2 回目はすぐに止まる。どちらも続きから再開できる。"""
        for presses in (1, 2):
            with self.subTest(presses):
                o, k = self.dir / f"{presses}.psv", self.dir / f"{presses}.jsonl"
                args = [*PLAY, "--workers", 2, "--output", o, "--kifu-out", k]
                write, calls = selfplay.OutputFiles.write, [0]

                def press(files, key, data):
                    write(files, key, data)
                    calls[0] += 1
                    if calls[0] == 5:
                        for _ in range(presses):
                            os.kill(os.getpid(), signal.SIGINT) if os.name != "nt" else signal.raise_signal(signal.SIGINT)
                            time.sleep(0.3)

                with mock.patch.object(selfplay.OutputFiles, "write", press):
                    out = self.run_main(selfplay, *args, "--games", 100000)
                self.assertIn("中断要求", out)
                n = len(self.check_pair(o, k))
                self.run_main(selfplay, *args, "--games", 2)
                self.assertEqual(len(self.check_pair(o, k)), n + 2)


class InputResumeTests(Base):
    def test_killed_many_times(self) -> None:
        a, b, ka, k = (self.dir / n for n in ("a.psv", "b.psv", "a.jsonl", "b.jsonl"))
        args = [*ANALYZE, "--workers", 2, "--input-psv", self.source]
        self.run_main(selfplay, *args, "--output", a, "--kifu-out", ka)
        rng = random.Random(2)
        for _ in range(4):
            kill_after(command("yo_selfplay_psv.py", *args, "--output", b, "--kifu-out", k), rng.uniform(0.2, 0.8), 0.001,
                       selfplay.input_progress_path(b))
        self.run_main(selfplay, *args, "--output", b, "--kifu-out", k)
        self.assertTrue(np.array_equal(self.records(a), self.records(b)))
        games = [sorted(re.sub(r'"time_ms": \d+', "", ln) for ln in f.read_text(encoding="utf-8").splitlines()) for f in (ka, k)]
        self.assertEqual(games[0], games[1])

    def test_lost_progress_uses_backup(self) -> None:
        """停電で進み具合のファイルが壊れても、控えから続ける。"""
        a, b = self.dir / "a.psv", self.dir / "b.psv"
        args = [*ANALYZE, "--input-psv", self.source]
        self.run_main(selfplay, *args, "--output", a)
        with mock.patch.object(selfplay.OutputFiles, "BACKUP_SEC", 0.0):
            self.run_main(selfplay, *args, "--output", b, "--games", 10)
        progress = selfplay.input_progress_path(b)
        progress.write_bytes(b"")
        self.assertIn("控え", self.run_main(selfplay, *args, "--output", b))
        self.assertTrue(np.array_equal(self.records(a), self.records(b)))
        progress.write_bytes(b"")
        progress.with_name(progress.name + ".bak").unlink(missing_ok=True)
        self.fails("再開できません", selfplay, *args, "--output", b)


class RescoreTests(Base):
    def tree(self, name: str) -> list[str]:
        return ["--option", f"SearchTreeSampleFile={self.dir / name}", "--option", "SearchTreeSampleRate=1",
                "--option", "SearchTreeSampleSeed=1"]

    def interrupt(self, *args: object, at: int = 5, presses: int = 1) -> str:
        """at 番目のチャンクを書いた後、数える前に Ctrl+C を押す。

        Ctrl+C を押したときに終わっているチャンクは最後まで書くので、同時に渡すチャンク (エンジンの数 × 4) が多いと、残りが
        全部終わっていて、途中で止まらないことがある。エンジンの数は既定では CPU の数で決まるので、ここでは 1 にする。"""
        merge, calls = psv_rescore.merge_stats, [0]

        def press(stats, res):
            calls[0] += 1
            if calls[0] == at:
                for _ in range(presses):
                    signal.raise_signal(signal.SIGINT)
            merge(stats, res)

        with mock.patch.object(psv_rescore, "merge_stats", press):
            return self.run_main(psv_rescore, "--workers", 1, *args, code=1)

    def test_ctrl_c_does_not_duplicate(self) -> None:
        a, b = self.dir / "a.psv", self.dir / "b.psv"
        self.run_main(psv_rescore, self.source, *RESCORE, "--output", a, *self.tree("ta.psv"))
        args = [self.source, *RESCORE, "--output", b, *self.tree("tb.psv")]
        self.interrupt(*args)
        self.assertIn("再開: ", self.interrupt(*args, at=3, presses=2))
        self.run_main(psv_rescore, *args)
        self.assertEqual(a.read_bytes(), b.read_bytes())
        self.assertEqual((self.dir / "ta.psv").read_bytes(), (self.dir / "tb.psv").read_bytes())
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()),
                         ["a.psv", "a.psv.tree.json", "b.psv", "b.psv.tree.json", "ta.psv", "tb.psv"])

    def test_killed_many_times(self) -> None:
        a, b = self.dir / "a.psv", self.dir / "b.psv"
        self.run_main(psv_rescore, self.source, *RESCORE, "--output", a, *self.tree("ta.psv"))
        args = [self.source, *RESCORE, "--workers", 2, "--output", b, *self.tree("tb.psv")]
        with mock.patch.object(psv_rescore.Search, "SAVE_SEC", 0.0):
            self.interrupt(*args)
        for sec in (0.5, 1.0, 1.5):
            kill_after(command("psv_rescore.py", *args), sec, 0.002)
        if psv_rescore.progress_path(b).exists():
            self.run_main(psv_rescore, *args)
        self.assertEqual(a.read_bytes(), b.read_bytes())
        self.assertEqual((self.dir / "ta.psv").read_bytes(), (self.dir / "tb.psv").read_bytes())

    def test_shared_tree(self) -> None:
        """途中のまま残っている探索の tree.psv には、別の探索は書かない。終われば、後ろに追記できる。"""
        a = [self.source, *RESCORE, "--output", self.dir / "a.psv", *self.tree("t.psv")]
        b = [self.source, *RESCORE, "--output", self.dir / "b.psv", *self.tree("t.psv"), "--max-positions", 600]
        tree = self.dir / "t.psv"
        self.interrupt(*a)
        before = tree.read_bytes()
        self.fails("別の探索", psv_rescore, *b)
        self.assertEqual(tree.read_bytes(), before)
        self.run_main(psv_rescore, *a)
        first = tree.read_bytes()
        self.interrupt(*b, at=2)
        self.fails("別の探索", psv_rescore, *a, "--force")
        self.run_main(psv_rescore, *b)
        self.assertEqual(tree.read_bytes()[:len(first)], first)
        self.assertGreater(tree.stat().st_size, len(first))
        # 取りやめた探索 (進み具合のファイルを消した) の記録は、ほかの探索を止めない
        self.interrupt(*a, "--force")
        psv_rescore.progress_path(self.dir / "a.psv").unlink()
        self.run_main(psv_rescore, *b, "--force")

    def test_changed_settings(self) -> None:
        o = self.dir / "o.psv"
        args = [self.source, *RESCORE, "--output", o]
        self.interrupt(*args)
        before = o.read_bytes()
        self.fails("設定が違う", psv_rescore, *args, "--score-rescale", "500:1000")
        self.fails("設定が違う", psv_rescore, *args, "--option", "FV_SCALE=20")
        self.fails("設定が違う", psv_rescore, *args, "--depth", 2)
        self.assertEqual(o.read_bytes(), before)
        self.run_main(psv_rescore, *args, "--depth", 2, "--allow-changed-settings")
        self.assertFalse(psv_rescore.progress_path(o).exists())

    def test_old_progress_file(self) -> None:
        o = self.dir / "o.psv"
        o.write_bytes(self.source.read_bytes()[:400])
        psv_rescore.progress_path(o).write_text('{"version": 1}', encoding="utf-8")
        self.fails("--force", psv_rescore, self.source, *RESCORE, "--output", o)
        self.assertEqual(o.stat().st_size, 400)

    def test_engine_dies(self) -> None:
        """エンジンが 1 回異常終了しても、結果は変わらない。"""
        a, b = self.dir / "a.psv", self.dir / "b.psv"
        self.run_main(psv_rescore, self.source, *RESCORE, "--output", a)
        with mock.patch.dict(os.environ, FAKE_CRASH="100", FAKE_ONCE=str(self.dir / "once")):
            self.run_main(psv_rescore, self.source, *RESCORE, "--output", b)
        self.assertTrue((self.dir / "once").exists())
        self.assertEqual(a.read_bytes(), b.read_bytes())


class BoardTests(Base):
    def test_python_board_matches_cshogi(self) -> None:
        """cshogi を使わない盤面が、cshogi と同じ局面・同じ記録になる。"""
        a, b = self.dir / "a.psv", self.dir / "b.psv"
        self.run_main(selfplay, *PLAY, "--games", 10, "--output", a)
        self.run_main(selfplay, *PLAY, "--games", 10, "--output", b, "--board", "python")
        self.assertEqual(a.read_bytes(), b.read_bytes())
        rng, board = random.Random(3), cshogi.Board()
        for _ in range(5):
            board.reset()
            pos = Position(board.sfen())
            for _ in range(120):
                moves = [cshogi.move_to_usi(m) for m in board.legal_moves]
                if not moves:
                    break
                usi = rng.choice(moves)
                board.push_usi(usi)
                pos.push_usi(usi)
                buf = np.zeros(32, np.uint8)
                board.to_psfen(buf)
                self.assertEqual(pos.pack(), buf.tobytes())


class EngineTests(unittest.TestCase):
    def test_score_parsing(self) -> None:
        for line in ("info depth 9 score cp 120 pv 7g7f", "info depth 9 score mate 5", "info depth 9 score mate -4 lowerbound"):
            with self.subTest(line):
                self.assertIsNotNone(usi_engine.parse_info_score(line))
        self.assertIsNone(usi_engine.parse_info_score("info depth 9 nodes 100"))


if __name__ == "__main__":
    unittest.main()
