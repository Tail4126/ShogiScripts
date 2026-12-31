#!/usr/bin/env python3
"""psv_*.py の自動テスト。小さな PSV をその場で作って、スクリプトを実際に動かして確かめる。

    python -m unittest discover -s tests          (PsvTools のフォルダで。数秒)

必要なもの: numpy (cshogi を使うテストは、cshogi がなければ飛ばす)
"""

from __future__ import annotations

import collections
import contextlib
import gc
import io
import json
import logging
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import psv_check  # noqa: E402
from psvlib import psv_common as common  # noqa: E402
import psv_drop_maxmoves  # noqa: E402
import psv_dup_stats  # noqa: E402
import psv_exclude  # noqa: E402
import psv_fit_scale  # noqa: E402
import psv_shuffle  # noqa: E402
import psv_split  # noqa: E402

try:
    import cshogi
except ImportError:
    cshogi = None

REC = np.dtype([("sfen", "u1", 32), ("score", "<i2"), ("move", "<u2"), ("ply", "<u2"), ("result", "i1"), ("pad", "u1")])


def records(n: int, rng: np.random.Generator, n_positions: int | None = None) -> np.ndarray:
    """でたらめな局面の PSV。n_positions を渡すと、その数の局面から選ぶ (重複ができる)。"""
    a = np.zeros(n, dtype=REC)
    pool = rng.integers(0, 256, (n_positions or n, 32), dtype=np.uint8)
    a["sfen"] = pool if n_positions is None else pool[rng.integers(0, n_positions, n)]
    a["score"] = rng.integers(-3000, 3001, n)
    a["ply"] = rng.integers(1, 200, n)
    a["result"] = rng.integers(-1, 2, n)
    return a


def game(first_ply: int, n: int, black_result: int, rng: np.random.Generator) -> np.ndarray:
    """1 局分の PSV (局面はでたらめ。手数・手番・勝敗の向きだけは正しい)。"""
    a = records(n, rng)
    turn = np.arange(n) & 1
    a["sfen"][:, 0] = (a["sfen"][:, 0] & 0xFE) | turn
    a["ply"] = first_ply + np.arange(n)
    a["result"] = np.where(turn == 0, black_result, -black_result)
    return a


def write_kifu(path: Path, games: list[tuple[int, str]]) -> None:
    """(書き出した局面数, 終局理由) の JSONL (yo_selfplay_psv.py の --kifu-out と同じ書き方)。"""
    with open(path, "w", newline="\n") as f:
        for i, (n, reason) in enumerate(games, 1):
            f.write(json.dumps({"game": i, "reason": reason, "plies": [{"written": True}] * n}) + "\n")


class ToolTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.rng = np.random.default_rng(1)
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)

    def run_tool(self, tool, *args) -> tuple[int, str]:
        """(終了コード, 画面の表示)。SystemExit のメッセージも表示に含める。"""
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            try:
                rc = tool.main([str(a) for a in args])
            except SystemExit as e:
                rc = 1
                out.write(str(e))
        gc.collect()  # Windows では、memmap が開いたままだとファイルを書き直せない
        return rc, out.getvalue()

    def save(self, name: str, arr: np.ndarray) -> Path:
        path = self.dir / name
        arr.tofile(path)
        return path

    def load(self, name: str) -> np.ndarray:
        return np.fromfile(self.dir / name, dtype=REC)

    def assert_no_tmp(self) -> None:
        self.assertEqual([p.name for p in self.dir.rglob("*") if ".tmp" in p.name or "bucket" in p.name], [])


class CommonTest(ToolTest):
    def test_game_start(self) -> None:
        ply = np.array([5, 6, 6, 3, 9], dtype=np.uint16)  # 同じ手数でも、小さくなっても、新しい対局
        self.assertEqual(common.is_game_start(ply, None).tolist(), [True, False, True, True, False])
        self.assertEqual(common.is_game_start(ply, 5).tolist(), [True, False, True, True, False])
        self.assertEqual(common.is_game_start(ply, 4).tolist(), [False, False, True, True, False])

    def test_group_records(self) -> None:
        a = records(3000, self.rng, 700).view(np.uint8).reshape(-1, 40)
        first, inv, grouped = common.group_records(a, want_order=True)
        seen: dict[bytes, int] = {}
        want = [seen.setdefault(r[:32].tobytes(), len(seen)) for r in a]
        self.assertEqual(inv.tolist(), want)
        self.assertEqual(first.tolist(), [want.index(g) for g in range(len(seen))])
        self.assertEqual(grouped.tolist(), np.argsort(want, kind="stable").tolist())
        # ハッシュが全部ぶつかっても結果は同じ
        with mock.patch.object(common, "sfen_hash", lambda w, seed=0: np.zeros(len(w), np.uint64)):
            for x, y in zip(common.group_records(a, want_order=True), (first, inv, grouped)):
                self.assertTrue(np.array_equal(x, y))

    def test_align_random(self) -> None:
        """局の抜け・切れ目の見落としを乱数で作り、正しい対応が見つかるか。"""
        for seed in range(300):
            rng = np.random.default_rng(seed)
            true_len = rng.integers(20, 200, 300)
            for g in range(1, 300):  # 隣どうしが同じ局面数だと、どちらが抜けたのか決められない
                true_len[g] += true_len[g] == true_len[g - 1]
            head = int(rng.integers(0, 40))
            in_js = np.ones(300, dtype=bool)
            in_js[:head] = False  # 先頭は JSONL なしで生成した分
            lost = rng.choice(np.arange(head + 40, 290, 7), 2, replace=False)
            in_js[lost[0]] = False
            in_psv = np.ones(300, dtype=bool)
            in_psv[lost[1]] = False
            # PSV に続けて書かれた局どうしの切れ目を、いくつか見落とす (直後 3 局で確かめるので、抜けた局の近くは避ける)
            order = np.flatnonzero(in_psv)
            hidden = np.zeros(len(order), dtype=bool)
            for k in rng.choice(np.arange(head + 1, len(order)), 8, replace=False):
                near = order[max(0, k - 2):k + 5]
                hidden[k] = not np.isin(near, lost).any() and not (np.diff(near) > 1).any()
            group = np.cumsum(~hidden) - 1
            al = common.align_games(np.bincount(group, weights=true_len[order]).astype(np.int64), true_len[in_js])
            got = set(zip(order[al.psv].tolist(), np.flatnonzero(in_js)[al.js].tolist()))
            both = set(np.flatnonzero(in_js & in_psv).tolist())
            self.assertEqual(got, {(g, g) for g in both}, f"seed {seed}")
            self.assertEqual(al.lens.tolist(), true_len[order].tolist(), f"seed {seed}")

    def test_input_list(self) -> None:
        for name in ("あ.psv", "b.psv"):
            self.save(name, records(1, self.rng))
        lst = self.dir / "list.txt"
        for encoding in ("utf-8", "utf-8-sig", "cp932"):
            lst.write_bytes('# 説明\n"あ.psv"\n\n b.psv \nb.psv\n'.encode(encoding))
            got = common.collect_inputs([], [lst])
            self.assertEqual([p.name for p in got], ["あ.psv", "b.psv"])
        got = common.collect_inputs([self.dir / "*.psv"], None)
        self.assertEqual(len(got), 2)
        with self.assertRaisesRegex(SystemExit, "見つかりません"):
            common.collect_inputs([self.dir / "none.psv"], None)

    def test_check_outputs(self) -> None:
        a = self.save("a.psv", records(1, self.rng))
        new = self.dir / "new.psv"
        common.check_outputs([new, None], [a], False)
        for outs, force, message in (([a], True, "入力と出力が同じ"), ([new, self.dir / "x" / ".." / "new.psv"], True, "2 つの出力"),
                                     ([a], False, "既にあります")):
            with self.assertRaisesRegex(SystemExit, message):
                common.check_outputs(outs, [a] if force else [], force)

    def test_replacing(self) -> None:
        path = self.dir / "o.bin"
        path.write_bytes(b"old")
        with self.assertRaises(KeyboardInterrupt), common.replacing(path) as tmp, open(tmp, "wb") as f:
            f.write(b"half")
            raise KeyboardInterrupt
        self.assertEqual(path.read_bytes(), b"old")
        self.assert_no_tmp()

    def test_disk_space(self) -> None:
        usage = collections.namedtuple("usage", "total used free")(0, 0, 100)
        with mock.patch.object(common.shutil, "disk_usage", return_value=usage):
            common.check_disk_space([(self.dir, 60, "a"), (self.dir / "new" / "sub", 40, "b")])
            with self.assertRaisesRegex(SystemExit, "空きが足りません"):
                common.check_disk_space([(self.dir, 60, "a"), (self.dir / "new" / "sub", 41, "b")])  # 同じドライブは足す
            common.check_disk_space([(self.dir, 1000, "a")], skip=True)


class ShuffleTest(ToolTest):
    def shuffle(self, *args, out: str = "s.psv", seed: int = 5) -> np.ndarray:
        rc, text = self.run_tool(psv_shuffle, *args, "-o", self.dir / out, "--seed", seed, "--force")
        self.assertEqual(rc, 0, text)
        self.assert_no_tmp()
        return self.load(out)

    def test_same_records(self) -> None:
        a = records(60000, self.rng)
        p = self.save("a.psv", a)
        for mem in (1000, 1):  # メモリ上 / 一時ファイル
            s = self.shuffle(p, "--memory-mib", mem)
            self.assertFalse(np.array_equal(s, a))
            self.assertTrue(np.array_equal(np.sort(s.view("V40")), np.sort(a.view("V40"))))
            self.assertTrue(np.array_equal(s, self.shuffle(p, "--memory-mib", mem)))  # 同じ seed なら同じ

    def test_dedup_brute_force(self) -> None:
        a = records(60000, self.rng, 9000)
        a["score"][self.rng.random(len(a)) < 0.003] = 31990   # 手番側が詰ます
        a["score"][self.rng.random(len(a)) < 0.003] = -31980  # 詰まされる
        a["sfen"][:9000] = a["sfen"][0]                       # とても多い局面 (小分けにしても小さくならない)
        p = self.save("a.psv", a)
        groups = collections.defaultdict(list)
        for r in a:
            groups[r["sfen"].tobytes()].append((int(r["score"]), int(r["result"])))
        for mem in (1000, 1):
            s = self.shuffle(p, "--memory-mib", mem, "--dedup-mode", "mean", "--dedup-result", "majority")
            want = {}
            for key, v in groups.items():
                win, loss = [x for x, _ in v if x >= 31754], [x for x, _ in v if x <= -31754]
                if win and loss:
                    continue  # 詰みが食い違う局面は出力しない
                use = win or loss or [x for x, _ in v]
                want[key] = (sum(use) / len(use), int(np.sign(sum(x for _, x in v))))
            self.assertEqual({r["sfen"].tobytes() for r in s}, set(want))
            self.assertEqual(len(s), len(want))
            for r in s:
                mean, result = want[r["sfen"].tobytes()]
                self.assertLessEqual(abs(int(r["score"]) - mean), 0.5001)
                self.assertEqual(int(r["result"]), result)

    def test_max_abs(self) -> None:
        """--max-abs: 詰みでない V 以上のレコードはまとめる前に、詰みのある局面はまとめた後に除く。"""
        a = records(40000, self.rng, 9000)
        a["score"] = self.rng.integers(-3000, 3001, len(a))
        a["score"][self.rng.random(len(a)) < 0.05] = 28000
        a["score"][self.rng.random(len(a)) < 0.05] = -28001
        a["score"][self.rng.random(len(a)) < 0.03] = 31990
        a["score"][self.rng.random(len(a)) < 0.03] = -31980
        a["score"][self.rng.random(len(a)) < 0.02] = 27999
        p = self.save("a.psv", a)
        groups = collections.defaultdict(list)
        for r in a:
            groups[r["sfen"].tobytes()].append(int(r["score"]))
        want = {}
        for key, v in groups.items():
            rest = [x for x in v if abs(x) < 28000]
            if rest and max(map(abs, v)) < 31754:
                want[key] = sum(rest) / len(rest)
        plain = a[np.abs(a["score"].astype(int)) < 28000]
        for mem in (1000, 1):
            for conflict in ("skip", "last"):
                s = self.shuffle(p, "--memory-mib", mem, "--dedup-mode", "mean", "--dedup-mate-conflict", conflict, "--max-abs", 28000)
                self.assertEqual({r["sfen"].tobytes() for r in s}, set(want))
                self.assertEqual(len(s), len(want))
                for r in s:
                    self.assertLessEqual(abs(int(r["score"]) - want[r["sfen"].tobytes()]), 0.5001)
            s = self.shuffle(p, "--memory-mib", mem, "--max-abs", 28000)  # まとめないとき
            self.assertTrue(np.array_equal(np.sort(s.view("V40")), np.sort(plain.view("V40"))))
        # --lambda で変わる前の score で判定する (V が小さくても、変えた後の値では除かない)
        base = ("--dedup-mode", "mean", "--dedup-space", "winrate", "--dedup-scale", 600, "--dedup-result-prior", 5, "--max-abs", 2000)
        n = [len(self.shuffle(p, *base, *lam)) for lam in ((), ("--lambda", 0.5))]
        self.assertEqual(n[0], n[1])
        self.assertEqual(len(self.shuffle(p, "--max-abs", 1, out="z.psv")), int(np.count_nonzero(a["score"] == 0)))

    def test_eval_only(self) -> None:
        real, extra = records(2000, self.rng, 900), records(2000, self.rng)
        extra["sfen"][:1000] = real["sfen"][:1000]
        real["result"], extra["result"] = 1, -1
        p, q = self.save("a.psv", real), self.save("b.psv", extra)
        known = {x.tobytes() for x in real["sfen"]}
        for mem in (1000, 1):
            s = self.shuffle(p, "--eval-only", q, "--memory-mib", mem, "--dedup-mode", "mean")
            self.assertFalse(s["pad"].any())
            for r in s:  # 実際の対局のレコードがある局面の勝敗は、--eval-only の側からは選ばれない
                self.assertEqual(int(r["result"]), 1 if r["sfen"].tobytes() in known else -1)

    def test_lambda_target(self) -> None:
        p = np.linspace(0.001, 0.999, 999)
        lam, scale = 0.8875, 545.0
        score, result = psv_shuffle.lambda_target(p, 1 - p, lam, scale)
        target = lam / (1 + np.exp(-score / scale)) + (1 - lam) * (result + 1) / 2
        self.assertLess(np.abs(target - p).max(), 0.0005)  # score を整数にする誤差だけ

    def test_bad_options(self) -> None:
        p = self.save("a.psv", records(10, self.rng))
        out = self.dir / "s.psv"
        rc, text = self.run_tool(psv_shuffle, p, "-o", out, "--memory-mib", 0)
        self.assertIn("--memory-mib は 1 以上", text)
        usage = collections.namedtuple("usage", "total used free")(0, 0, 100)
        with mock.patch.object(common.shutil, "disk_usage", return_value=usage):
            rc, text = self.run_tool(psv_shuffle, p, "-o", out)
            self.assertIn("空きが足りません", text)
            rc, text = self.run_tool(psv_shuffle, p, "-o", out, "--no-disk-check")
            self.assertEqual(rc, 0, text)


class ExcludeTest(ToolTest):
    def test_brute_force(self) -> None:
        test, train = records(5000, self.rng, 3000), records(5000, self.rng)
        train["sfen"][::3] = test["sfen"][: len(train["sfen"][::3])]
        p, q = self.save("t.psv", test), self.save("x.psv", train)
        known = {x.tobytes() for x in train["sfen"]}
        want = test[[x.tobytes() not in known for x in test["sfen"]]]
        for mem in (1000, 1):  # 1 MiB なら、いくつかの組に分かれる
            with mock.patch.object(psv_exclude, "CHUNK", 1024):
                rc, text = self.run_tool(psv_exclude, p, "--exclude", q, "-o", self.dir / "o.psv", "--memory-mib", mem, "--force")
            self.assertEqual(rc, 0, text)
            self.assertTrue(np.array_equal(self.load("o.psv"), want))
        self.assertIn("1 以上", self.run_tool(psv_exclude, p, "--exclude", q, "--dry-run", "--memory-mib", 0)[1])

    def test_collision(self) -> None:
        """ハッシュがぶつかっても、違う局面は取り除かない。"""
        test = records(50, self.rng)
        train = records(50, self.rng)
        train["sfen"][:20] = test["sfen"][:20]
        p, q = self.save("t.psv", test), self.save("x.psv", train)
        with mock.patch.object(psv_exclude, "sfen_hash", lambda w, seed=0: np.zeros(len(w), np.uint64)):
            rc, text = self.run_tool(psv_exclude, p, "--exclude", q, "-o", self.dir / "o.psv")
        self.assertEqual(rc, 0, text)
        self.assertTrue(np.array_equal(self.load("o.psv"), test[20:]))


class GameTest(ToolTest):
    """対局の順に並んだ PSV を使うスクリプト。"""

    def make(self, second_ply: int | None = None, second_result: int = 0) -> tuple[Path, Path, list[np.ndarray]]:
        """40 局の PSV と JSONL。second_ply を渡すと、20 局目 (1〜30 手) の次の局がその手数から始まる。"""
        games = [game(1 + i % 5, 50 + 7 * i % 60, (1, -1, 0)[i % 3], self.rng) for i in range(40)]
        reasons = ["max_moves" if i % 6 == 2 else "repetition" if i % 3 == 2 else "resign" for i in range(40)]
        if second_ply is not None:
            games[19] = game(1, 30, 0, self.rng)
            games[20] = game(second_ply, 40, second_result, self.rng)
            reasons[19], reasons[20] = "repetition", "max_moves" if second_result == 0 else "resign"
        kifu = self.dir / "a.jsonl"
        write_kifu(kifu, [(len(g), r) for g, r in zip(games, reasons)])
        self.reasons = reasons
        return self.save("a.psv", np.concatenate(games)), kifu, games

    def check(self, *args) -> tuple[int, str]:
        return self.run_tool(psv_check, *args, "--sample", -1)

    def test_boundaries(self) -> None:
        """次の対局が、同じ手数や、もっと大きい手数から始まるとき (JSONL があれば全部正しく分かれる)。"""
        for second_ply, second_result in ((None, 0), (30, 0), (31, 0), (60, 0), (60, 1)):
            with self.subTest(second_ply=second_ply, second_result=second_result):
                psv, kifu, games = self.make(second_ply, second_result)
                rc, text = self.check(psv, "--kifu", kifu)
                self.assertEqual(rc, 0, text)
                self.assertIn("局数     40 ", text)
                self.assertIn("40 局は、PSV の局ごとの局面数とすべて一致", text)
                rc, text = self.check(psv, "--kifu", kifu, "--fix")
                self.assertIn("取り除くものはありません", text)
                rc, text = self.run_tool(psv_drop_maxmoves, psv, "-o", self.dir / "d.psv", "--kifu", kifu,
                                         "--kifu-out", self.dir / "d.jsonl", "--force")
                self.assertEqual(rc, 0, text)
                want = [g for g, r in zip(games, self.reasons) if r != "max_moves"]
                self.assertTrue(np.array_equal(self.load("d.psv"), np.concatenate(want)))
                rc, text = self.check(self.dir / "d.psv", "--kifu", self.dir / "d.jsonl")
                self.assertEqual(rc, 0, text)

    def test_fix(self) -> None:
        psv, kifu, games = self.make()
        lines = kifu.read_bytes().splitlines(keepends=True)
        games[10]["pad"][3] = 1                      # 壊れた局面のある局
        lines[25] = b"{broken\n"                     # 読めない行 (その局は PSV からも除く)
        self.save("a.psv", np.concatenate(games + [games[0][:5]]))  # 最後に、JSONL にない書きかけの局
        with open(psv, "ab") as f:
            f.write(b"\0" * 7)
        kifu.write_bytes(b"".join(lines) + b'{"game": 41, "rea')
        rc, text = self.check(psv, "--kifu", kifu, "--fix")
        self.assertEqual(rc, 1)
        want = [g for i, g in enumerate(games) if i not in (10, 25)]
        self.assertTrue(np.array_equal(self.load("a.fixed.psv"), np.concatenate(want)), text)
        self.assertEqual((self.dir / "a.fixed.jsonl").read_bytes(), b"".join(x for i, x in enumerate(lines) if i not in (10, 25)))
        rc, text = self.check(self.dir / "a.fixed.psv", "--kifu", self.dir / "a.fixed.jsonl")
        self.assertEqual(rc, 0, text)
        self.assert_no_tmp()

    def test_fix_unrelated_kifu(self) -> None:
        psv, _, _ = self.make()
        other = self.dir / "other.jsonl"
        for lens in ([7] * 50, self.rng.integers(50, 110, 50).tolist()):  # 2 つ目は、局面数がたまたま同じ局がある
            write_kifu(other, [(n, "resign") for n in lens])
            rc, text = self.check(psv, "--kifu", other, "--fix")
            self.assertEqual(rc, 1)
            self.assertIn("対応しないので修復しません", text)
            self.assertFalse((self.dir / "other.fixed.jsonl").exists() or (self.dir / "a.fixed.psv").exists())

    def test_fix_output_checked_first(self) -> None:
        psv, kifu, _ = self.make()
        self.save("a.fixed.psv", records(1, self.rng))
        with mock.patch.object(psv_check, "scan", side_effect=AssertionError("検査の前に確かめる")):
            self.assertIn("既にあります", self.check(psv, "--fix")[1])
            self.assertIn("見つかりません", self.check(psv, "--kifu", self.dir / "none.jsonl")[1])

    def test_damage_is_reported(self) -> None:
        psv, kifu, games = self.make()
        games[5]["result"][10] = -games[5]["result"][10] or 1
        self.save("a.psv", np.concatenate(games))
        rc, text = self.check(psv, "--kifu", kifu)
        self.assertEqual(rc, 1)
        self.assertIn("勝敗の向き", text)

    def test_drop_without_kifu(self) -> None:
        games = [game(1, n, r, self.rng) for n, r in ((320, 0), (100, 0), (320, 1), (319, 0), (50, -1))]
        psv = self.save("a.psv", np.concatenate(games))
        for chunk in (1 << 22, 97):  # 対局が、読む塊の境目をまたぐとき
            with mock.patch.object(psv_drop_maxmoves, "CHUNK", chunk):
                rc, text = self.run_tool(psv_drop_maxmoves, psv, "-o", self.dir / "d.psv", "--force")
            self.assertEqual(rc, 0, text)
            self.assertTrue(np.array_equal(self.load("d.psv"), np.concatenate([games[1], games[2], games[4]])))

    def test_split(self) -> None:
        psv, _, games = self.make(30)
        edges = np.cumsum([0] + [len(g) for g in games])
        whole = np.concatenate(games)
        train, test = self.dir / "tr.psv", self.dir / "te.psv"
        for tail in (1, 30, 500, 1200):
            for window in (65536, 7):
                with mock.patch.object(psv_split, "WINDOW", window):
                    rc, text = self.run_tool(psv_split, psv, "--tail", tail, "--train", train, "--test", test, "--force")
                self.assertEqual(rc, 0, text)
                cut = edges[edges <= len(whole) - tail].max()
                self.assertTrue(np.array_equal(self.load("tr.psv"), whole[:cut]))
                self.assertTrue(np.array_equal(self.load("te.psv"), whole[cut:]))
        rc, text = self.run_tool(psv_split, psv, "--parts", 5, "--prefix", self.dir / "p")
        self.assertEqual(rc, 0, text)
        parts = [self.load(f"p{i}.psv") for i in range(1, 6)]
        self.assertTrue(np.array_equal(np.concatenate(parts), whole))
        self.assertTrue(set(np.cumsum([len(x) for x in parts]).tolist()) <= set(edges.tolist()))

    def test_split_same_output(self) -> None:
        psv, _, _ = self.make()
        out = self.dir / "same.psv"
        rc, text = self.run_tool(psv_split, psv, "--tail", 100, "--train", out, "--test", out, "--force")
        self.assertIn("2 つの出力が同じファイル", text)
        self.assertFalse(out.exists())


@unittest.skipIf(cshogi is None, "cshogi がない")
class CshogiTest(ToolTest):
    def real_game(self, first_ply: int, n: int, black_result: int) -> np.ndarray:
        """合法手をでたらめに指した 1 局。"""
        a = np.zeros(n, dtype=REC)
        b = cshogi.Board()
        buf = np.zeros(32, dtype=np.uint8)
        for i in range(n):
            moves = list(b.legal_moves)
            m = moves[int(self.rng.integers(len(moves)))]
            b.to_psfen(buf)
            a[i] = (buf, 0, cshogi.move16_to_psv(cshogi.move16(m)), first_ply + i, black_result if b.turn == 0 else -black_result, 0)
            b.push(m)
        return a

    def test_share_in_check(self) -> None:
        """王手の局面の割合 (4 局面のうち、飛車の利きが玉に当たっているのは 1 局面)。"""
        a = np.zeros(4, dtype=REC)
        buf = np.zeros(32, dtype=np.uint8)
        for i, turn in enumerate("wbbb"):
            rook = "4R4" if i == 0 else "3R5"
            board = cshogi.Board(f"4k4/9/9/9/{rook}/9/9/9/4K4 {turn} r2b4g4s4n4l18p 1")
            self.assertEqual(board.is_check(), i == 0)
            board.to_psfen(buf)
            a[i] = (buf, 0, 0, 10 + i, 0, 0)
        rc, text = self.run_tool(psv_check, self.save("c.psv", a), "--sample", 0, "--positions-only")
        self.assertEqual(rc, 0, text)
        self.assertIn("王手の局面    25.00% (1 / 4 局面。", text)

    def test_count(self) -> None:
        """--count: 王手の局面と |score| の大きい局面を除いた数。"""
        a = np.zeros(8, dtype=REC)
        buf = np.zeros(32, dtype=np.uint8)
        # 王手は 0・2 番目。score の境目 (3000 ちょうどは除く、2999 は残す) と、abs が int16 に収まらない -32768
        for i, score in enumerate((0, 3000, -3000, 2999, -2999, -32768, 0)):
            turn, rook = ("w", "4R4") if i in (0, 2) else ("b", "3R5")
            board = cshogi.Board(f"4k4/9/9/9/{rook}/9/9/9/4K4 {turn} r2b4g4s4n4l18p 1")
            self.assertEqual(board.is_check(), i in (0, 2))
            board.to_psfen(buf)
            a[i] = (buf, score, 0, 10 + i, 0, 0)
        a[7] = a[6]
        psv = self.save("c.psv", a)
        for opts, rest in ((), 8), (("--skip-in-check",), 6), (("--max-abs", 3000), 5), (("--skip-in-check", "--max-abs", 3000), 4):
            rc, text = self.run_tool(psv_check, psv, "--count", *opts)
            self.assertEqual(rc, 0, text)
            self.assertIn(f"残り     {rest} (", text)
            if "--max-abs" in opts:  # score_drop_abs の局面は BulletOu のバッチに入る
                self.assertIn(f"1 回読むときの局面数   {6 if '--skip-in-check' in opts else 8}", text)
        self.assertIn("上の 2 つの両方: 1 局面", text)

        # 並列に数えても同じ。塊の切れ目で数え落とさない
        with mock.patch.object(psv_check, "PARALLEL_MIN", 1), mock.patch.object(psv_check, "CHECK_BLOCK", 3):
            self.assertEqual(self.run_tool(psv_check, psv, "--count", "--skip-in-check", "--max-abs", 3000, "--jobs", 2)[1], text)

        # 壊れたレコード (玉の升が範囲外、すべて 0) は数えず、終了コードは 1
        a["sfen"][3][:2] = 0xFF
        a[4:5] = np.zeros(1, dtype=REC)
        rc, text = self.run_tool(psv_check, self.save("bad.psv", a), "--count", "--skip-in-check", "--max-abs", 3000)
        self.assertEqual(rc, 1, text)
        self.assertIn("残り     2 (", text)
        self.assertIn("読めない局面 (壊れているので数えない): 2 局面", text)

        for opts, message in ((("--skip-in-check",), "--count と一緒に"), (("--max-abs", 3000), "--count と一緒に"),
                              (("--count", "--fix"), "一緒には使えません"), (("--count", "--max-abs", 0), "1 以上")):
            rc, text = self.run_tool(psv_check, psv, *opts)
            self.assertEqual(rc, 1, text)
            self.assertIn(message, text)

    def test_shuffle_skip_in_check(self) -> None:
        """psv_shuffle.py --skip-in-check: 王手の局面と読めない局面だけを除く。並列でも出力は同じ。"""
        a = np.concatenate([self.real_game(1, 60, 1) for _ in range(40)])
        a["score"] = np.arange(len(a)) % 100
        a["sfen"][5][:2] = 0xFF  # 玉の升が範囲外
        a["sfen"][9] = 0
        a["score"][::50] = 28000
        board, keep = cshogi.Board(), []
        for i, r in enumerate(a):
            if i not in (5, 9):
                board.set_psfen(r["sfen"].copy())
            keep.append(i not in (5, 9) and not board.is_check() and r["score"] < 28000)
        self.assertGreater(len(a) - sum(keep), 60)
        p, q = self.save("a.psv", a), self.save("b.psv", a[keep])
        for mem in (1000, 1):
            outs = []
            for src, opts in ((q, ()), (p, ("--skip-in-check", "--max-abs", 28000, "--jobs", 1)),
                              (p, ("--skip-in-check", "--max-abs", 28000, "--jobs", 2))):
                with mock.patch.object(psv_shuffle, "FILTER_BLOCK", 100):
                    rc, text = self.run_tool(psv_shuffle, src, "-o", self.dir / "s.psv", "--seed", 3, "--force",
                                             "--memory-mib", mem, "--dedup-mode", "median", "--dedup-result", "majority", *opts)
                self.assertEqual(rc, 0, text)
                outs.append(self.load("s.psv"))
            self.assertTrue(np.array_equal(outs[1], outs[2]))
            self.assertTrue(np.array_equal(np.sort(outs[0].view("V40")), np.sort(outs[1].view("V40"))))

    def test_check_positions(self) -> None:
        games = [self.real_game(1, 30, 1), self.real_game(31, 25, 1), self.real_game(1, 40, -1)]
        psv = self.save("a.psv", np.concatenate(games))
        kifu = self.dir / "a.jsonl"
        write_kifu(kifu, [(len(g), "resign") for g in games])
        # 2 局目が 1 局目のちょうど次の手数から始まる: 棋譜がないと局面のつながりの誤りに見えるが、棋譜があれば分かる
        rc, text = self.run_tool(psv_check, psv, "--sample", 0)
        self.assertIn("次のレコードの局面と違う", text)
        rc, text = self.run_tool(psv_check, psv, "--sample", 0, "--kifu", kifu)
        self.assertEqual(rc, 0, text)
        games[2]["move"][5] = 0x3FFF
        games[2]["sfen"][9] = 0xFF  # 玉の升が範囲外
        self.save("a.psv", np.concatenate(games))
        rc, text = self.run_tool(psv_check, psv, "--sample", 0, "--kifu", kifu)
        self.assertIn("合法でない: 1 件", text)
        self.assertIn("読めない: 1 件", text)

    def test_dup_stats(self) -> None:
        g = self.real_game(1, 40, 1)
        psv = self.save("a.psv", np.concatenate([g, g[:20], g[:5]]))
        out, start = self.dir / "a.tsv", self.dir / "a.txt"
        for mem in (1000, 1):
            rc, text = self.run_tool(psv_dup_stats, psv, "--out", out, "--startpos-out", start, "--scale", 545,
                                     "--memory-mib", mem, "--force")
            self.assertEqual(rc, 0, text)
            rows = [x.split("\t") for x in out.read_text("utf-8-sig").splitlines()[1:]]
            self.assertEqual([int(r[1]) for r in rows], [3] * 5 + [2] * 15)
            self.assertEqual(len(start.read_text("utf-8").splitlines()), 21)
        before = psv.read_bytes()
        self.assertIn("同じファイル", self.run_tool(psv_dup_stats, psv, "--out", psv, "--force")[1])
        self.assertEqual(psv.read_bytes(), before)
        with self.assertLogs("psv_dup_stats", "WARNING") as logs:
            logging.disable(logging.NOTSET)
            self.run_tool(psv_dup_stats, psv, "--estimate-prior")
        self.assertIn("--scale が指定されていない", "\n".join(logs.output))


class FitScaleTest(ToolTest):
    def test_known_scale(self) -> None:
        """S = 600 で勝敗を引いた PSV から、S を推定し直す。"""
        a = records(200_000, self.rng)
        p = 1 / (1 + np.exp(-a["score"] / 600))
        a["result"] = np.where(self.rng.random(len(a)) < p, 1, -1)
        a["score"][:500] = 31753  # 勝敗と結びつかない上限値は使わない
        psv = self.save("a.psv", a)
        rc, text = self.run_tool(psv_fit_scale, psv, "--bootstrap", 0, "--report-dir", self.dir / "rep")
        self.assertEqual(rc, 0, text)
        s = float(text.split("推定した S = ")[1].split()[0])
        self.assertAlmostEqual(s, 600, delta=12)


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent.parent)
    unittest.main()
