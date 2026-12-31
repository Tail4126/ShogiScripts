#!/usr/bin/env python3
"""kifu_convert.py と selfplay_match.py の自動テスト。ランダムな対局と、偽のエンジン (fake_engine.py) を使う。

    python -m unittest discover -s tests          (PsvTools のフォルダで)

必要なもの: numpy、cshogi (なければ全部飛ばす)
"""

from __future__ import annotations

import contextlib
import gc
import io
import json
import logging
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
sys.path.insert(0, str(TOOLS))

import kifu_convert  # noqa: E402
from psvlib import kifu_formats as kf  # noqa: E402
import selfplay_match  # noqa: E402
import yo_selfplay_psv as selfplay  # noqa: E402

try:
    import cshogi
except ImportError:
    cshogi = None

ENGINE = str(HERE / "fake_engine.py")
CSA = "V2\nN+A\nN-B\nPI\n+\n{}\n%TORYO\n"


def run_main(module, *args: object, code: int = 0) -> str:
    """main() を動かして、表示された文字をすべて返す。"""
    out = io.StringIO()
    handler = logging.StreamHandler(out)
    root = logging.getLogger()
    level = root.level
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            got = module.main([str(a) for a in args])
    finally:
        root.removeHandler(handler)
        root.setLevel(level)
    assert got == code, f"終了コード {got}\n{out.getvalue()}"
    return out.getvalue()


def random_moves(rng: random.Random, board, n: int) -> list[str]:
    out = []
    for _ in range(n):
        moves = list(board.legal_moves)
        if not moves:
            break
        out.append(cshogi.move_to_usi(m := rng.choice(moves)))
        board.push(m)
    return out


def random_games(seed: int, n: int) -> list[kf.KGame]:
    """いろいろな開始局面・終局理由・評価値・消費時間の対局。"""
    rng = random.Random(seed)
    games = []
    for i in range(n):
        board = cshogi.Board(rng.choice([kf.STARTPOS, *kf.HANDICAP_SFENS.values()]))
        if i % 4 == 0:  # 途中の局面から
            random_moves(rng, board, rng.randrange(1, 60))
        if board.is_game_over():
            board = cshogi.Board(kf.STARTPOS)
        sfen = board.sfen().rsplit(" ", 1)[0] + f" {max(1, int(board.sfen().split()[3]))}"
        board = cshogi.Board(sfen)
        g = kf.KGame(source=f"g{i}", sfen=sfen, moves=random_moves(rng, board, rng.randrange(1, 150)),
                     names=["先手A, 1.0", "後手B"], game_no=i)
        stm = board.turn
        if board.is_game_over():
            kf.set_result(g, 1 - stm, "mate")
        else:
            reason = rng.choice(["resign", "time_loss", "illegal", "declaration", "repetition", "perpetual_check", "max_moves"])
            winner = {"resign": 1 - stm, "time_loss": 1 - stm, "illegal": 1 - stm, "declaration": stm,
                      "perpetual_check": rng.randrange(2)}.get(reason)
            kf.set_result(g, winner, reason, draw=winner is None)
        if i % 3:
            g.scores = {k: rng.randrange(-3000, 3000) or 1 for k in range(len(g.moves))}
        if i % 2:
            g.times = {k: rng.randrange(1, 90) * 1000 for k in range(len(g.moves))}
        games.append(g)
    return games


@unittest.skipIf(cshogi is None, "cshogi がない")
class Base(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        gc.collect()  # Windows では開いたままのファイル (memmap) があると消せない
        self._tmp.cleanup()

    def convert(self, *args: object) -> str:
        return run_main(kifu_convert, *args)

    def write(self, name: str, text: str | bytes) -> Path:
        path = self.dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
        return path

    def jsonl(self, path: Path) -> list[dict]:
        return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines()]


class FormatTests(Base):
    def test_round_trip(self) -> None:
        """どの形式に書いて読み直しても、その形式で書ける情報は変わらない。"""
        games = random_games(1, 60)
        src = self.write("src.jsonl", "".join(json.dumps(kf.game_to_jsonl(g, g.game_no, set(range(999))), ensure_ascii=False) + "\n"
                                              for g in games))
        lost = {"kif": "", "kifu": "", "ki2": "time", "ki2u": "time", "csa": "ply score", "hcpe": "ply reason time name",
                "hcpe3": "ply reason time name", "pack": "time name"}
        for fmt, no in lost.items():
            with self.subTest(fmt):
                out = self.dir / fmt / ("" if fmt in kf.KIFU_TEXT else f"x.{fmt}")
                self.convert(src, "--to", fmt, "-o", out)
                self.convert(out, "--to", "kifujsonl", "-o", self.dir / f"{fmt}.jsonl")
                back = self.jsonl(self.dir / f"{fmt}.jsonl")
                self.assertEqual(len(back), len(games))
                for g, b in zip(games, back):
                    n = len(g.moves)
                    self.assertEqual(b["position"].split(" moves ")[1].split(), g.moves)
                    self.assertEqual(b["winner"], g.result)
                    got = {p["ply"] - b["plies"][0]["ply"]: p for p in b["plies"]}
                    if "ply" not in no:
                        self.assertEqual(b["plies"][0]["ply"], g.start_ply)
                    if "reason" not in no and (fmt, g.reason) != ("pack", "illegal"):  # .pack には反則の番号がない
                        self.assertEqual(b["reason"], g.reason)
                    if "score" not in no:
                        self.assertEqual({k: p["score"] for k, p in got.items() if k < n and p["score"] is not None}, g.scores)
                    if "time" not in no:
                        self.assertEqual({k: p["time_ms"] for k, p in got.items() if k < n and "time_ms" in p}, g.times)
                    if "name" not in no:
                        self.assertEqual([b["black"], b["white"]], g.names)

    def test_jobs_do_not_change_output(self) -> None:
        games = random_games(2, 40)
        src = self.write("src.jsonl", "".join(json.dumps(kf.game_to_jsonl(g, g.game_no, set(range(999)))) + "\n" for g in games))
        self.convert(src, "--to", "psv", "sfen", "kif", "-o", self.dir / "src")
        with mock.patch.object(kifu_convert, "LINE_CHUNK", 20000), mock.patch.object(kifu_convert, "ALONE_SIZE", 5000):
            for name in ("src.jsonl", "src/games.sfen", "src/games.psv"):
                self.convert(self.dir / name, "--to", "kifujsonl", "pack", "hcpe3", "-o", self.dir / "one", "--force")
                self.convert(self.dir / name, "--to", "kifujsonl", "pack", "hcpe3", "-o", self.dir / "two", "--force", "--jobs", 2,
                             "--chunk", 500)
                for ext in ("jsonl", "pack", "hcpe3"):
                    self.assertEqual((self.dir / f"one/games.{ext}").read_bytes(), (self.dir / f"two/games.{ext}").read_bytes(), name)
            for n in ("one", "two"):  # 分けられないファイルが間に入っても、順番は変わらない
                self.convert(self.dir / "one/games.pack", self.dir / "src.jsonl", self.dir / "one/games.hcpe3", "--to", "sfen",
                             "-o", self.dir / f"{n}.sfen", "--jobs", 1 if n == "one" else 2)
            self.assertEqual((self.dir / "one.sfen").read_bytes(), (self.dir / "two.sfen").read_bytes())


class BrokenInputTests(Base):
    def test_broken_kifu_is_skipped(self) -> None:
        bad = {"hand.csa": "V2\nP+00\nP-xxFU\n+\n+7776FU\n", "sq.csa": "V2\nPIaaHI\n+\n+7776FU\n",
               "rate.csa": "V2\n'black_rate:x:1.2.3\nPI\n+\n+7776FU\n%TORYO\n", "time.csa": "V2\nPI\n+\n+7776FU\nTinf\n%TORYO\n",
               "bod.kif": "先手：A\n|" + "・" * 9 + "|一\n手数----指手---------消費時間--\n   1 ７六歩(77)\n",
               "bin.kif": "\0\1\2"}
        for name, text in bad.items():
            self.write("in/" + name, text)
        for i in range(5):
            self.write(f"in/ok{i}.csa", CSA.format("+7776FU"))
        self.write("in/x.sfen", "position startpos moves 7g7f resign\nposition sfen abc b - 1 moves 7g7f\nstartpos moves 2g2f resign\n")
        self.write("in/y.jsonl", '{"game": 0, "position": "position startpos moves 7g7f", "winner": "black"}\n'
                                 '{"game": 1, "position": "position sfen abc b - 1 moves 7g7f"}\n{"game": 2, "position": 5}\n'
                                 '{"game": 3, "position": "position startpos moves 7g7f", "plies": [{"ply": "x"}]}\n')
        for jobs in (1, 2):
            out = self.convert(self.dir / "in", "--to", "psv", "-o", self.dir / f"{jobs}.psv", "--jobs", jobs)
            self.assertIn("8 局を書きました", out)
            self.assertIn("壊れています", out)

    def test_broken_position_is_skipped(self) -> None:
        """玉の升や駒の符号が壊れた局面があっても、Python ごと落ちずに、ほかの対局を書く。"""
        src = self.write("src.sfen", "".join(f"startpos moves {' '.join(g.moves)} resign\n" for g in random_games(3, 30)
                                             if g.sfen == kf.STARTPOS) * 6)
        self.convert(src, "--to", "psv", "hcpe", "hcpe3", "pack", "-o", self.dir)
        n = len(src.read_text(encoding="utf-8").splitlines())
        for fmt, size in (("psv", 40), ("hcpe", 38), ("hcpe3", None), ("pack", None)):
            for fill in (b"\xff", b"\x00"):
                data = bytearray((self.dir / f"games.{fmt}").read_bytes())
                at = {"psv": 0, "hcpe": 0, "hcpe3": 0, "pack": 1}[fmt]
                if size:
                    at = size * (len(data) // size // 2)
                data[at:at + 32] = fill * 32
                bad = self.write(f"bad.{fmt}", bytes(data))
                with self.subTest(fmt, fill=fill):
                    out = self.convert(bad, "--to", "sfen", "-o", self.dir / "bad.sfen", "--force")
                    self.assertIn("壊れ", out)
                    left = len((self.dir / "bad.sfen").read_text(encoding="utf-8").splitlines())
                    self.assertGreaterEqual(left, n - 2)

    def test_illegal_move_drops_only_that_game(self) -> None:
        src = self.write("src.sfen", "startpos moves 7g7f 3c3d 2g2f resign\n" * 5)
        for fmt, size, move in (("psv", 40, 34), ("hcpe", 38, 34)):
            self.convert(src, "--to", fmt, "-o", self.dir / f"a.{fmt}")
            data = bytearray((self.dir / f"a.{fmt}").read_bytes())
            data[size * 4 + move:size * 4 + move + 2] = b"\x01\x01"
            self.convert(self.write(f"b.{fmt}", bytes(data)), "--to", "sfen", "-o", self.dir / f"{fmt}.sfen")
            lines = (self.dir / f"{fmt}.sfen").read_text(encoding="utf-8").splitlines()
            self.assertGreaterEqual(lines.count("position startpos moves 7g7f 3c3d 2g2f"), 4, fmt)

    def test_truncated_file(self) -> None:
        src = self.write("src.sfen", "startpos moves 7g7f 3c3d 2g2f resign\n" * 5)
        for fmt in ("hcpe3", "pack"):
            self.convert(src, "--to", fmt, "-o", self.dir / f"a.{fmt}")
            self.convert(self.write(f"b.{fmt}", (self.dir / f"a.{fmt}").read_bytes()[:-9]), "--to", "sfen", "-o", self.dir / f"{fmt}.sfen")
            self.assertEqual(len((self.dir / f"{fmt}.sfen").read_text(encoding="utf-8").splitlines()), 4)

    def test_no_partial_file_is_left(self) -> None:
        src = self.write("src.sfen", "startpos moves 7g7f resign\n" * 5)
        with mock.patch.object(kifu_convert.Outputs, "emit", side_effect=KeyboardInterrupt), self.assertRaises(SystemExit):
            self.convert(src, "--to", "psv", "pack", "-o", self.dir / "out")
        self.assertEqual(list((self.dir / "out").iterdir()), [])


class NameTests(Base):
    def names(self, out: str) -> dict[str, str]:
        return {p.name: p.read_text(encoding="cp932") for p in (self.dir / out).iterdir()}

    def test_same_names(self) -> None:
        """名前が重なっても (大文字と小文字だけの違いも)、1 局も失わない。"""
        moves = ("+7776FU", "+2726FU", "+1716FU", "+9796FU")
        for name, m in zip(("a/x.csa", "b/x.csa", "b/x_2.csa", "c/X.csa"), moves):
            self.write("in/" + name, CSA.format(m))
        for force in ([], ["--force"]):
            shutil.rmtree(self.dir / "out", ignore_errors=True)
            self.convert(self.dir / "in", "--to", "csa", "-o", self.dir / "out", *force)
            files = self.names("out")
            self.assertEqual(len({n.lower() for n in files}), 4)
            for m in moves:
                self.assertEqual(sum(f"\n{m}\n" in t for t in files.values()), 1)

    def test_odd_names(self) -> None:
        self.write("k#1/g#5.csa", CSA.format("+7776FU"))
        self.convert(self.dir / "k#1", "--to", "kif", "-o", self.dir / "out")
        with zipfile.ZipFile(self.dir / "a.zip", "w") as z:
            z.writestr("root.csa", CSA.format("+7776FU"))
            z.writestr("d/two.csa", CSA.format("+7776FU") + "/\n" + CSA.format("+2726FU"))
        self.convert(self.dir / "a.zip", "--to", "kif", "-o", self.dir / "out")
        self.assertEqual(set(self.names("out")), {"g#5.kif", "root.kif", "two.kif", "two_2.kif"})

    def test_comma_in_name(self) -> None:
        self.write("c.csa", "V2\nN+Engine, 9.96\nN-B\n$EVENT:final,2\nPI,+\n+7776FU,T3\n%TORYO\n")
        self.convert(self.dir / "c.csa", "--to", "kif", "-o", self.dir / "out")
        text = self.names("out")["c.kif"]
        self.assertIn("先手：Engine, 9.96\n", text)
        self.assertIn("棋戦：final,2\n", text)
        self.assertIn("( 0:03/00:00:03)", text)

    def test_lost_characters_are_reported(self) -> None:
        src = self.write("u.kifu", "先手：A🙂\n後手：B\n手数----指手---------消費時間--\n   1 ７六歩(77)\n   2 投了\n")
        self.assertIn("「?」にした対局", self.convert(src, "--to", "kif", "-o", self.dir))
        self.assertNotIn("「?」にした対局", self.convert(src, "--to", "kifu", "-o", self.dir / "out"))


class ZeroScoreTests(Base):
    """--zero-as-no-score: floodgate の「'** 0」(定跡の手など) を評価値なしとみなす。"""
    MOVES = "+7776FU -3334FU +2726FU -8384FU +2625FU -8485FU +6978KI -4132KI".split()

    def scores(self, stars: list[str | None], *opts: str) -> tuple[dict[int, int], str]:
        """各手の後に「'** 値」(None なら書かない) を書いた CSA を JSONL にし、それを PSV にして、手数 → 評価値にする。"""
        body = "".join(f"{m}\nT1\n" + (f"'** {s}\n" if s is not None else "") for m, s in zip(self.MOVES, stars))
        csa = self.write("g.csa", "V2\nN+a\nN-b\nPI\n+\n" + body + "%TORYO\n")
        self.convert(csa, "--to", "kifujsonl", "-o", self.dir / "g.jsonl", "--force")
        log = self.convert(self.dir / "g.jsonl", "--to", "psv", "-o", self.dir / "g.psv", "--force", *opts)
        a = np.fromfile(self.dir / "g.psv", dtype=np.uint8).reshape(-1, 40)
        return {int(r[36]) + 256 * int(r[37]): int(r[32:34].copy().view("<i2")[0]) for r in a}, log

    def test_book_then_scores(self) -> None:
        """先手・後手それぞれで最初から続く 0 だけを除き、その後の 0 は残す。評価値のない手は飛ばして数える。"""
        stars = ["0", "0", None, "0", "50", "0", "0", "-20"]  # 先手は 5 手目、後手は 8 手目から 0 でない
        both = ("--skip-no-score", "--zero-as-no-score")
        self.assertEqual(self.scores(stars, "--skip-no-score")[0], {2: 0, 3: 0, 5: 0, 6: -50, 7: 0, 8: 0})
        got, log = self.scores(stars, *both)
        self.assertEqual(got, {6: -50, 8: 0})  # 8 = 先手の 7 手目の 0 (5 手目より後なので残る)
        self.assertRegex(log, r"評価値なしとみなした局面 \(--zero-as-no-score\): 4 局面")

    def test_side_always_zero(self) -> None:
        got, _ = self.scores(["10", "0"] * 4, "--skip-no-score", "--zero-as-no-score")
        self.assertEqual(got, {2: -10, 4: -10, 6: -10, 8: -10})
        got, _ = self.scores(["0"] * 8, "--skip-no-score", "--zero-as-no-score")
        self.assertEqual(got, {})

    def test_warns_without_skip(self) -> None:
        got, log = self.scores(["0", "0", "30", "40"] + [None] * 4, "--zero-as-no-score")
        self.assertEqual(got, {1: 0, 2: 0, 3: 0, 4: -30, 5: 40, 6: 0, 7: 0, 8: 0})
        self.assertIn("--skip-no-score も付けて", log)

    def test_jsonl_keeps_zero(self) -> None:
        """kifujsonl には 0 のまま書き、一緒に書いた psv に書いた局面だけが written になる。"""
        self.scores(["0", "0", "30", "40"] + [None] * 4)
        self.convert(self.dir / "g.csa", "--to", "psv", "kifujsonl", "-o", self.dir / "both",
                     "--skip-no-score", "--zero-as-no-score")
        d = self.jsonl(self.dir / "both" / "games.jsonl")[0]
        self.assertEqual([p.get("play") for p in d["plies"]][:4], ["cp 0", "cp 0", "cp 30", "cp -40"])  # 指した側から見た値
        self.assertEqual([p["ply"] for p in d["plies"] if p.get("written")], [4, 5])


class SelfplayKifuTests(Base):
    def setUp(self) -> None:
        super().setUp()
        self.psv, self.kifu = self.dir / "s.psv", self.dir / "s.jsonl"
        run_main(selfplay, "--engine", ENGINE, "--threads", 1, "--play-depth", 1, "--analysis-depth", 2, "--seed", 7,
                 "--games", 10, "--random-opening-ply", 4, "--skip-in-check", "--output", self.psv, "--kifu-out", self.kifu,
                 "--output-better", self.dir / "b.psv")

    def test_only_written_positions_return(self) -> None:
        """棋譜を PSV に戻すと、書き出した局面だけの元の PSV になる (KIF・CSA を通しても)。"""
        want = self.psv.read_bytes()
        self.convert(self.kifu, "--to", "psv", "-o", self.dir / "a.psv")
        self.assertEqual((self.dir / "a.psv").read_bytes(), want)
        for fmt in ("kif", "ki2", "csa"):
            self.convert(self.kifu, "--to", fmt, "-o", self.dir / fmt)
            self.convert(self.dir / fmt, "--to", "psv", "-o", self.dir / f"{fmt}.psv")
            self.assertEqual((self.dir / f"{fmt}.psv").read_bytes(), want, fmt)
        self.assertIn("PSV に書かなかった", self.convert(self.kifu, "--to", "psv", "-o", self.dir / "n.psv"))
        self.convert(self.kifu, "--to", "psv", "-o", self.dir / "all.psv", "--all-positions")
        self.assertGreater((self.dir / "all.psv").stat().st_size, len(want))

    def test_jsonl_to_jsonl(self) -> None:
        self.convert(self.kifu, "--to", "kifujsonl", "-o", self.dir / "t.jsonl", "--game", 3)
        a, b = self.jsonl(self.kifu)[3], self.jsonl(self.dir / "t.jsonl")[0]
        self.assertEqual((a["game"], a["better"]), (b["game"], b["better"]))
        self.assertEqual([p["ply"] for p in a["plies"] if p["written"]], [p["ply"] for p in b["plies"] if p["written"]])
        self.assertIn("別の最善手", self.convert(self.kifu, "--to", "kif", "-o", self.dir / "k"))


class MatchTests(Base):
    def setUp(self) -> None:
        super().setUp()
        rng = random.Random(4)
        lines = [f"startpos moves {' '.join(random_moves(rng, cshogi.Board(), 10))}" for _ in range(60)]
        self.openings = self.write("open.txt", "\n".join(lines) + "\n")
        self.kifu = self.dir / "kifu"

    def args(self, *more: object, games: int = 40) -> list[object]:
        return ["--engine1", ENGINE, "--engine2", ENGINE, "--option1", "EvalDir=a", "--option2", "EvalDir=b", "--nodes", 9,
                "--openings", self.openings, "--kifu-dir", self.kifu, "--games", games, *more]

    def result(self) -> dict:
        return json.loads((self.kifu / "match.json").read_text(encoding="utf-8"))

    def scores(self, d: dict) -> tuple:
        return d["w"], d["d"], d["l"], d["elo"], d["by_color"], [(g["game"], g["digest"]) for g in d["games"]]

    def test_killed_and_resumed(self) -> None:
        """途中で強制終了しても、続きから指せば、最後まで続けて指したのと同じ結果になる。"""
        run_main(selfplay_match, *self.args(games=60))
        want = self.scores(self.result())
        self.kifu = self.dir / "kifu2"
        for _ in range(3):
            p = subprocess.Popen([sys.executable, str(TOOLS / "selfplay_match.py"), *map(str, self.args("--concurrency", 2, games=60))],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={**os.environ, "FAKE_DELAY": "0.002"})
            limit = time.monotonic() + 60
            while len(list(self.kifu.glob("*.csa"))) < 3 and time.monotonic() < limit:
                time.sleep(0.05)
            time.sleep(1.0)
            p.kill()
            p.wait()
        run_main(selfplay_match, *self.args("--concurrency", 2, games=60))
        self.assertEqual(self.scores(self.result()), want)
        self.assertIn("終わっています", run_main(selfplay_match, *self.args(games=60)))

    def test_more_games(self) -> None:
        run_main(selfplay_match, *self.args(games=20))
        self.assertIn("再開", run_main(selfplay_match, *self.args(games=40)))
        a = self.scores(self.result())
        self.kifu = self.dir / "kifu2"
        run_main(selfplay_match, *self.args(games=40))
        self.assertEqual(self.scores(self.result()), a)

    def test_ctrl_c(self) -> None:
        finish, calls = selfplay_match.Match.finish_game, [0]

        def press(match, entry):
            finish(match, entry)
            calls[0] += 1
            if calls[0] == 5:
                signal.raise_signal(signal.SIGINT) if os.name == "nt" else os.kill(os.getpid(), signal.SIGINT)
                time.sleep(0.5)

        with mock.patch.object(selfplay_match.Match, "finish_game", press):
            out = run_main(selfplay_match, *self.args("--concurrency", 2))
        self.assertIn("中断します", out)
        n = len(self.result()["games"])
        self.assertTrue(5 <= n < 40)
        run_main(selfplay_match, *self.args())
        self.assertEqual(len(self.result()["games"]), 40)

    def test_other_conditions_are_not_mixed(self) -> None:
        run_main(selfplay_match, *self.args(games=4))
        before = self.result()
        for more in (["--nodes", 10], ["--option1", "FV_SCALE=20"], ["--seed", 5]):
            with self.assertRaisesRegex(SystemExit, "条件が違う"):
                run_main(selfplay_match, *self.args(*more, games=8))
        self.assertEqual(self.result(), before)
        run_main(selfplay_match, *self.args("--nodes", 10, "--restart", games=2))
        self.assertEqual(sorted(p.name for p in self.kifu.iterdir()), ["game00000.csa", "game00001.csa", "match.json"])

    def test_existing_files_are_not_overwritten(self) -> None:
        kifu = self.write("kifu/game00000.csa", CSA.format("+7776FU"))
        for more in ([], ["--restart"]):
            with self.assertRaisesRegex(SystemExit, "別の対局の棋譜"):
                run_main(selfplay_match, *self.args(*more))
            (self.kifu / "match.json").unlink(missing_ok=True)
        self.assertEqual(kifu.read_text(encoding="utf-8"), CSA.format("+7776FU"))
        old = self.write("old.json", '{"w": 1, "games": [{"game": 0}]}')
        with self.assertRaisesRegex(SystemExit, "前の版"):
            run_main(selfplay_match, *self.args("--json", old))
        self.assertIn('"w": 1', old.read_text(encoding="utf-8"))
        with self.assertRaisesRegex(SystemExit, "書ける場所"):
            run_main(selfplay_match, *self.args("--kifu-dir", self.dir / "k3", "--json", self.dir / "none" / "a.json"))

    def test_repeated_games_are_not_counted(self) -> None:
        self.openings = self.write("one.txt", "startpos moves 7g7f\n")
        out = run_main(selfplay_match, *self.args(games=100), code=1)
        d = self.result()
        self.assertEqual((d["w"] + d["d"] + d["l"], d["repeated_games"]), (2, selfplay_match.MAX_REPEATS))
        self.assertIn("--openings", out)

    def test_misspelled_option(self) -> None:
        with self.assertRaisesRegex(SystemExit, "EvalDri.*EvalDir"):
            run_main(selfplay_match, *self.args("--option1", "EvalDri=x"))
        self.assertFalse(self.kifu.exists())

    def test_engine_without_eval(self) -> None:
        """評価関数を読めないなら、エンジンの最後の出力を見せて、すぐに止まる。"""
        with mock.patch.dict(os.environ, FAKE_NO_EVAL="1"):
            self.assertIn("nn.bin", run_main(selfplay_match, *self.args(), code=1))

    def test_max_plies(self) -> None:
        """--max-plies は開始局面の手数を含み、エンジンにも伝わる。"""
        board = cshogi.Board()
        self.openings = self.write("sfen.txt", "sfen " + board.sfen().rsplit(" ", 1)[0] + " 41 moves 7g7f\n")
        with mock.patch.object(selfplay_match.EngineSpec, "settings", lambda s: dict(s.options)):
            run_main(selfplay_match, *self.args("--max-plies", 50, games=2))
        d = self.result()
        self.assertEqual({g["plies"] for g in d["games"] if g["reason"] == "最大手数"} | {50}, {50})
        self.assertEqual(d["settings"]["engine1"]["MaxMovesToDraw"], "50")
        self.assertTrue(all(g["plies"] >= 41 for g in d["games"]))

    def test_statistics_while_playing(self) -> None:
        """集計している間に別のスレッドが結果を足しても、例外にならない。"""
        args = selfplay_match.build_parser().parse_args(["--engine1", "a", "--engine2", "b", "--games", "2000"])
        match = selfplay_match.Match(args, {}, None, ["a", "b"])
        errors: list[Exception] = []

        def work(first: int) -> None:
            try:
                for i in range(first, 2000, 4):
                    with match.lock:
                        match.finish_game({"game": i, "pair": i // 2, "engine1_color": "black", "result_engine1": "win", "sec": 1.0,
                                           "reason": "投了", "plies": 9, "digest": str(i)})
            except Exception as e:
                errors.append(e)

        interval = sys.getswitchinterval()
        sys.setswitchinterval(1e-5)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
        finally:
            sys.setswitchinterval(interval)
        self.assertEqual((errors, match.stats.w), ([], 2000))

    def test_repetition(self) -> None:
        def play(sfen: str, moves: str, times: int):
            board = cshogi.Board(sfen)
            rep = selfplay_match.RepetitionChecker(board)
            for u in moves.split() * times:
                board.push_usi(u)
                if (end := rep.push(board)) is not None:
                    return end
            return None

        self.assertEqual(play(kf.STARTPOS, "2h3h 8b7b 3h2h 7b8b", 3), (None, "千日手"))
        self.assertIsNone(play(kf.STARTPOS, "2h3h 8b7b 3h2h 7b8b", 2))
        # 先手の飛車が王手をかけ続ける
        self.assertEqual(play("4k4/9/9/9/9/9/9/9/K3R4 w - 1", "5a4a 5i4i 4a5a 4i5i", 3), (selfplay_match.WHITE, "連続王手の千日手"))
        self.assertEqual(play("4r3k/9/9/9/9/9/9/9/4K4 b - 1", "5i4i 5a4a 4i5i 4a5a", 3), (selfplay_match.BLACK, "連続王手の千日手"))


if __name__ == "__main__":
    unittest.main()
