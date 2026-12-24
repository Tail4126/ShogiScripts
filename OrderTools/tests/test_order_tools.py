#!/usr/bin/env python3
"""指し手の並べ替え・LMR の解析のスクリプトと、gen_logs.py・score_select_compare.py の自動テスト。
作り物のログと、偽のエンジン (PsvTools のテストの fake_engine.py) を使う。

    python -m unittest discover -s tests          (OrderTools のフォルダで)

必要なもの: numpy、scipy。cshogi・lightgbm がなければ、それを使うテストは飛ばす
"""

from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
sys.path.insert(0, str(TOOLS))

HAVE = {name: importlib.util.find_spec(name) is not None for name in ("scipy", "cshogi", "lightgbm")}
if not HAVE["scipy"]:
    raise unittest.SkipTest("scipy がない")

from orderlib import cpp, logs, model  # noqa: E402  (numpy より先に読み込む)

import numpy as np  # noqa: E402

# PsvTools と同じフォルダにまとめて置いたときは同じ tests フォルダに、別のフォルダのときは隣の PsvTools にある
FAKE_ENGINE = next((p for p in (HERE / "fake_engine.py", TOOLS.parent / "PsvTools" / "tests" / "fake_engine.py")
                    if p.is_file()), None)
START_MS = 1_790_000_000_000  # 作り物のログの時刻 (ミリ秒)


def run(script: str, *args: object, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(TOOLS / script), *map(str, args)], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=600,
                          env={**os.environ, "PYTHONIOENCODING": "utf-8", **(env or {})})


def write_order_logs(folder: Path, n_games: int, nodes: int, seed: int = 0, bonus=None, threads: int = 1) -> None:
    """MOVE_ORDER_LOG のログ (形式 v3) を作る。カットした手は、元の式のスコア + bonus(特徴量の辞書) に乱数を足して選ぶ。"""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    limits = {"main": 7000, "pawn": 7000, "lowply": 7000, **{f"ch{k}": 20000 for k in range(6)}}
    seq = 0
    for g in range(n_games):
        for _ in range(threads):
            n = rng.integers(5, 30, nodes)
            total = int(n.sum())
            F = np.zeros((total, logs.NF), dtype=np.int16)
            for j, c in enumerate(logs.FEAT_NAMES):
                if c in limits:
                    F[:, j] = rng.integers(-limits[c], limits[c], total)
                elif c in ("check", "drop", "promote"):
                    F[:, j] = rng.random(total) < 0.15
                elif c == "pt":
                    F[:, j] = rng.integers(1, 9, total)
                elif c in logs.THREAT_NAMES:
                    F[:, j] = np.where(rng.random(total) < 0.2, 300, 0)
                else:
                    F[:, j] = rng.integers(0, 9, total)
            F[:, logs.FEAT_NAMES.index("promote")] *= F[:, logs.FEAT_NAMES.index("drop")] == 0
            rows = np.zeros((nodes, 10), dtype=np.int64)
            rows[:, logs.C_N] = n
            rows[:, logs.C_DEPTH] = rng.integers(3, 12, nodes)
            rows[:, logs.C_PLY] = rng.integers(0, 12, nodes)
            rows[:, logs.C_FLAGS] = logs.FL_CUTOFF | logs.FL_EXPLORE
            d = logs.Nodes(rows, F, None)
            value = logs.current_score(d)
            s = value / 12000.0 + rng.gumbel(size=total)
            if bonus is not None:
                s += bonus({c: F[:, j].astype(float) for j, c in enumerate(logs.FEAT_NAMES)})
            start = START_MS + g * 10_000 + seq
            path = folder / f"moveorder_{start}_77_{seq}.bin"
            seq += 1
            with open(path, "wb") as f:
                for k in range(nodes):
                    a, b = d.starts[k], d.starts[k] + n[k]
                    f.write(np.array([0x334C4F4D], "<u4").tobytes())
                    f.write(np.array([n[k], int(np.argmax(s[a:b])), rows[k, logs.C_DEPTH], rows[k, logs.C_PLY], n[k],
                                      rows[k, logs.C_FLAGS]], "<i2").tobytes())
                    rec = np.zeros(n[k], dtype=[("move", "<u4"), ("value", "<i4"), ("f", "<i2", (logs.NF,))])
                    rec["move"], rec["value"], rec["f"] = np.arange(n[k]), value[a:b], F[a:b]
                    f.write(rec.tobytes())
            close = (START_MS + (g + 1) * 10_000 - 100) * 1_000_000  # 同じ対局のファイルは、同じころに閉じる
            os.utime(path, ns=(close, close))


class Temp(unittest.TestCase):
    def setUp(self) -> None:
        t = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(t.cleanup)
        self.dir = Path(t.name)
        quiet = contextlib.redirect_stdout(io.StringIO())  # 進み具合の表示を出さない
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)


class Library(Temp):
    def test_file_games(self) -> None:
        """Threads=3 のログは、3 ファイルで 1 局になる"""
        write_order_logs(self.dir, 4, 3, threads=3)
        paths = logs.find_logs([str(self.dir), str(self.dir / "*.bin")])
        self.assertEqual(len(paths), 12)  # 重ねて指定しても 1 回だけ
        np.testing.assert_array_equal(logs.file_games(paths), np.repeat(np.arange(4), 3))

    def test_split_keeps_games_together(self) -> None:
        rows = np.zeros((3000, 10), dtype=np.int64)
        rows[:, logs.C_GAME] = np.repeat(np.arange(30), 100)
        masks, unit, is_game = logs.split_by_game(rows, (0.2, 0.1), 0)
        self.assertTrue(is_game)
        np.testing.assert_array_equal(sum(m.astype(int) for m in masks), 1)
        games = [set(unit[m]) for m in masks]
        self.assertFalse(games[0] & games[1] or games[0] & games[2] or games[1] & games[2])
        self.assertAlmostEqual(masks[1].mean(), 0.2, delta=0.04)

    def test_margin_is_per_game(self) -> None:
        """同じ対局のノードの差がそろっているとき、誤差はノードの数ではなく対局の数で決まる"""
        rng = np.random.default_rng(0)
        unit = np.repeat(np.arange(40), 500)
        diff = rng.normal(size=40)[unit]
        _, margin = model.paired_delta(np.zeros(len(diff)), diff, model.Units(unit, True))
        self.assertAlmostEqual(margin, 2 * diff.std() / np.sqrt(40), delta=0.03)
        _, margin = model.paired_delta(np.zeros(20000), rng.normal(size=20000), model.Units(unit, True))
        self.assertAlmostEqual(margin, 2 / np.sqrt(20000), delta=0.005)
        self.assertGreater(model.margin_factor(3), 4)  # 対局が少なければ広げる

    def test_design(self) -> None:
        """ブロックごとの計算が、行列を丸ごと作って掛けたものと同じ"""
        write_order_logs(self.dir, 1, 200)
        d = logs.load_nodes(logs.find_logs([str(self.dir)]), logs.scan_headers(logs.find_logs([str(self.dir)]), False))
        main, ch0, check = (d.col(c).astype(float) for c in ("main", "ch0", "check"))
        lowply = np.where(d.ply_m < logs.LOW_PLY_HISTORY_SIZE, d.col("lowply") / (1.0 + d.ply_m), 0.0)
        design, scales = model.make_design(d, ["main", "lowply", "check", "check*main", "main_neg"])
        w = np.array([0.3, -0.2, 0.1, 0.4, 0.7])
        want = np.stack([main, lowply, check, check * main, np.minimum(main, 0)], axis=1) @ (w / scales)
        np.testing.assert_allclose(model.Model(design).z(w), want, atol=1e-9)

    def test_gradients(self) -> None:
        write_order_logs(self.dir, 1, 60)
        paths = logs.find_logs([str(self.dir)])
        d = logs.load_nodes(paths, logs.scan_headers(paths, False))
        m = model.Model(model.make_design(d, ["main", "ch0", "check", "ch0*main"])[0])
        w, x = np.ones(len(d)), np.array([0.3, -0.2, 0.1, 0.4])
        for f, a in ((model.nll_and_grad, (1e-3, 0.0)), (model.smooth_rank_loss_and_grad, (0.1, "mrr"))):
            g = f(x, m, d, w, *a)[1]
            for k in range(4):
                e = np.eye(4)[k] * 1e-5
                num = (f(x + e, m, d, w, *a)[0] - f(x - e, m, d, w, *a)[0]) / 2e-5
                self.assertAlmostEqual(g[k], num, places=5)


class Folders(Temp):
    """PsvTools の部品 (psvlib と psv_fit_scale.py) を探す場所"""

    def setUp(self) -> None:
        super().setUp()
        import psvlib
        self.psvtools = Path(psvlib.__file__).resolve().parents[1]

    def put(self, order: Path | None, psv: Path | None) -> None:
        ignore = shutil.ignore_patterns("__pycache__")
        if order is not None:
            shutil.copytree(TOOLS / "orderlib", order / "orderlib", ignore=ignore)
            for name in ("gen_logs.py", "score_select_compare.py", "fit_move_order.py"):
                shutil.copy(TOOLS / name, order)
        if psv is not None:
            shutil.copytree(self.psvtools / "psvlib", psv / "psvlib", ignore=ignore)
            shutil.copy(self.psvtools / "psv_fit_scale.py", psv)

    def python(self, *args: object, path: Path | None = None) -> subprocess.CompletedProcess:
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        if path is not None:
            env["PYTHONPATH"] = str(path)
        return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, encoding="utf-8",
                              errors="replace", cwd=self.dir, env={**env, "PYTHONIOENCODING": "utf-8"})

    def check(self, order: Path, psv: Path, path: Path | None = None) -> None:
        """order のスクリプトが動き、psv にある psvlib を使う"""
        for name in ("gen_logs.py", "score_select_compare.py", "fit_move_order.py"):
            r = self.python(order / name, "--help", path=path)
            self.assertEqual(r.returncode, 0, r.stderr)
        (order / "where.py").write_text("import orderlib, psvlib, psv_fit_scale\nprint(psvlib.__file__)\nprint(psv_fit_scale.__file__)\n",
                                        encoding="utf-8")
        r = self.python(order / "where.py", path=path)
        self.assertEqual(r.returncode, 0, r.stderr)
        lib, script = (Path(x).resolve() for x in r.stdout.splitlines())
        self.assertEqual((lib.parents[1], script.parent), (psv.resolve(), psv.resolve()))

    def test_layouts(self) -> None:
        """PsvTools の中身と同じフォルダに置いても、隣の PsvTools フォルダに置いても動く。
        Python がモジュールを探す場所に別の psvlib があっても、近くにあるほうを使う。"""
        other = self.dir / "other"
        self.put(None, other)
        one, two, three = self.dir / "one", self.dir / "two", self.dir / "three"
        self.put(one, one)
        self.put(two / "OrderTools", two / "PsvTools")
        self.put(three / "OrderTools", None)
        self.check(one, one, other)
        self.check(two / "OrderTools", two / "PsvTools", other)
        self.check(three / "OrderTools", other, other)

    def test_psvtools_not_found(self) -> None:
        """どこにもなければ、そう知らせる。Windows では venv のフォルダのすぐ下からも探すので、
        そこに PsvTools を置いた環境でも調べられるように、-S (venv のフォルダなどを探さない) で動かす。"""
        self.put(self.dir / "OrderTools", None)
        for name in ("gen_logs.py", "fit_move_order.py"):
            r = self.python("-S", self.dir / "OrderTools" / name, "--help")
            self.assertEqual(r.returncode, 1)
            self.assertIn("psvlib フォルダが見つかりません", r.stderr)


class Fit(Temp):
    def test_fit_and_check(self) -> None:
        """学習 → 学習した式で値を付けたログ → --check で一致"""
        write_order_logs(self.dir / "l", 20, 150)
        r = run("fit_move_order.py", self.dir / "l", "--json", self.dir / "a.json", "--no-cache")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("検算 (元の式の再現): 不一致 0", r.stdout)
        self.assertIn(cpp.PASTE_FILE, r.stdout)
        self.assertNotIn("generate_and_score", r.stdout)
        self.assertIn("誤差は対局ごと", r.stdout)
        res = json.loads((self.dir / "a.json").read_text(encoding="utf-8"))
        c = dict(zip(res["features"], res["int_coefs"]))
        self.assertAlmostEqual(c["main"] / c["ch0"], 2.0, delta=0.5)  # 元の式と同じ比

        paths = logs.find_logs([str(self.dir / "l")])
        rows = logs.scan_headers(paths, False)
        d = logs.load_nodes(paths, rows)
        value = model.json_score(res, d)
        pos = 0
        for p in paths:  # 値を、学習した式のものに書き換える
            raw = bytearray(Path(p).read_bytes())
            for ofs, n in logs.scan_headers([p], False)[:, [logs.C_OFS, logs.C_N]]:
                for k in range(n):
                    raw[ofs + 16 + 44 * k + 4:ofs + 16 + 44 * k + 8] = int(value[pos]).to_bytes(4, "little", signed=True)
                    pos += 1
            Path(p).write_bytes(raw)
        r = run("fit_move_order.py", self.dir / "l", "--check", self.dir / "a.json", "--no-cache")
        self.assertIn("完全に一致", r.stdout, r.stderr)

    def test_output_is_checked_first(self) -> None:
        write_order_logs(self.dir / "l", 1, 5)
        r = run("fit_move_order.py", self.dir / "l", "--json", self.dir / "none" / "a.json", "--no-cache")
        self.assertEqual(r.returncode, 1)
        self.assertIn("に書けません", r.stderr)

    def test_hybrid(self) -> None:
        write_order_logs(self.dir / "l", 20, 150)
        r = run("fit_move_order_hybrid.py", self.dir / "l", "--split-depth", "6,9", "--mlp-epochs", "2", "--no-cache",
                "--mlp-static", "full", "--lin-prior", "t2", "--out-dir", self.dir / "o")
        self.assertEqual(r.returncode, 0, r.stderr)
        h = json.loads((self.dir / "o" / "hybrid.json").read_text(encoding="utf-8"))
        self.assertIn(h["split_depth"], (6, 9))
        self.assertTrue(all(c["gain_margin"] > 0 for c in h["candidates"]))
        self.assertIn(f"MIN_DEPTH = {h['split_depth']};", (self.dir / "o" / "movepick_mlp.h").read_text(encoding="utf-8"))
        code = (self.dir / "o" / "movepick_quiet.cpp").read_text(encoding="utf-8")
        self.assertEqual(code.count("{"), code.count("}"))

    def test_choose_split(self) -> None:
        import fit_move_order_hybrid as hybrid
        noise = np.array([1.0, -1.0, 1.0, -1.0])
        r = [{"split_depth": d, "gain": g, "influence": k * noise} for d, g, k in ((6, 0.5, 0.02), (8, 0.45, 0.0), (10, 0.0, 0.0))]
        best, chosen = hybrid.choose_split(r)  # 6 と 8 の差は誤差の範囲、10 は悪い
        self.assertEqual((best["split_depth"], chosen["split_depth"]), (6, 8))

    @unittest.skipUnless(HAVE["lightgbm"], "lightgbm がない")
    def test_analyze_lgbm(self) -> None:
        """王手のときに main が強く効くように作ったログでは、それを見つける。元の式どおりのログでは、何も勧めない"""
        opts = ("--no-cache", "--rounds", 40, "--shap-rows", 500)
        write_order_logs(self.dir / "a", 30, 200, bonus=lambda f: f["check"] * f["main"] / 1500)
        r = run("analyze_lgbm.py", self.dir / "a", "--json", self.dir / "a.json", *opts)
        self.assertEqual(r.returncode, 0, r.stderr)
        sel = json.loads((self.dir / "a.json").read_text(encoding="utf-8"))["selected"]
        self.assertIn("check*main", sel["names"])
        self.assertTrue(sel["confirmed"])
        self.assertIn("fit_move_order.py で試すには", r.stdout)
        write_order_logs(self.dir / "b", 30, 200)
        r = run("analyze_lgbm.py", self.dir / "b", *opts)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("fit_move_order.py で試すには", r.stdout)


@unittest.skipUnless(HAVE["lightgbm"], "lightgbm がない")
class Lmr(Temp):
    def write(self, name: str, n: int, seed: int, old: bool = False) -> None:
        import analyze_lmr as lmr
        rng = np.random.default_rng(seed)
        a = np.zeros(n, dtype=lmr.REC)
        a["depth"], a["newDepth"], a["d"] = rng.integers(4, 12, n), 6, rng.integers(2, 7, n)
        a["moveCount"], a["statScore"] = rng.integers(2, 40, n), rng.integers(-30000, 30000, n)
        a["eval"], a["alpha"] = rng.integers(-500, 500, n), rng.integers(-500, 500, n)
        a["flags"] = rng.integers(0, 1 << 16, n)
        a["rFinal"] = 3000 - a["statScore"] // 10
        good = rng.random(n) < 1 / (1 + np.exp(1.5 - a["statScore"] / 8000))
        a["result"] = lmr.R_ORACLE | np.where(good, lmr.R_ORACLE_FH | lmr.R_REDUCED_FH, 0)
        a["nodeStart"] = 0 if old else np.arange(1, n + 1)
        (self.dir / name).write_bytes(np.array([lmr.MAGIC, lmr.VERSION, 96, 0], "<u4").tobytes() + a.tobytes() + b"half")

    def test_analyze_lmr(self) -> None:
        for k in range(12):
            self.write(f"lmr_{k}.bin", 800, k)
        self.write("lmr_old.bin", 800, 99, old=True)
        (self.dir / "lmr_junk.bin").write_bytes(b"x" * 400)
        r = run("analyze_lmr.py", self.dir, self.dir / "lmr_3.bin", "--rounds", 30, "--shap-rows", 500, "--out-dir", self.dir / "o")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("12 files (12 局), 9,600 判断", r.stdout)
        self.assertIn("LMR のログではないファイル 1 個", r.stderr)
        self.assertIn("取り直してください", r.stderr)
        with open(self.dir / "o" / "direction.csv", encoding="utf-8-sig", newline="") as f:
            self.assertEqual({len(x) for x in csv.reader(f)}, {5})

    def test_only_old_logs(self) -> None:
        self.write("lmr_old.bin", 800, 1, old=True)
        r = run("analyze_lmr.py", self.dir)
        self.assertEqual(r.returncode, 1)
        self.assertIn("使えるレコードがありません", r.stderr)


@unittest.skipUnless(HAVE["cshogi"] and FAKE_ENGINE, "cshogi か fake_engine.py がない")
class GenLogs(Temp):
    GAMES = ("startpos moves 7g7f 3c3d 2g2f", "position startpos moves 2g2f 8c8d", "startpos")

    def gen(self, text: str, *args: object, name: str = "p.txt", env: dict | None = None) -> subprocess.CompletedProcess:
        (self.dir / name).write_text(text, encoding="utf-8")
        return run("gen_logs.py", "--engine", FAKE_ENGINE, "--positions", self.dir / name, "--go", "depth 1",
                   "--log-dir", self.dir / "log", *args, env=env)

    def test_replay(self) -> None:
        r = self.gen("# 説明\n\n" + "\n".join(self.GAMES) + "\n")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("3/3 lines, 8/8 searches", r.stdout)
        self.assertIn("1/1 lines, 2/2 searches", self.gen("\n".join(self.GAMES), "--max-lines", 1, "--step", 2).stdout)

    def test_bad_lines(self) -> None:
        r = self.gen("startpos moves 7g7f 7g7f\nsfen broken\n" + "\n".join(self.GAMES))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("5/5 lines, 10/10 searches", r.stdout)  # 1 行目は 2 回探索してから止まる
        self.assertIn("途中までになった行: 2", r.stdout)

    def test_jsonl(self) -> None:
        rows = [json.dumps({"position": g, "plies": []}) for g in self.GAMES]
        r = self.gen("\n".join([rows[0], "{broken}", rows[1], rows[2][:20]]), name="k.jsonl")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("2/2 lines, 7/7 searches", r.stdout)
        self.assertIn("読めない行 1 行", r.stderr)

    def test_engine_trouble(self) -> None:
        once = {"FAKE_ONCE": str(self.dir / "once")}
        r = self.gen("\n".join(self.GAMES), env={"FAKE_CRASH": "2", **once})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("3/3 lines, 5/5 searches", r.stdout)
        (self.dir / "once").unlink()
        r = self.gen("\n".join(self.GAMES), "--go-timeout", 1, env={"FAKE_HANG": "2", **once})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("3/3 lines, 5/5 searches", r.stdout)
        r = self.gen("startpos\n" * 20, env={"FAKE_NO_EVAL": "1"})
        self.assertEqual(r.returncode, 1)
        self.assertIn("行続いたので、やめます", r.stderr)

    def test_selfplay(self) -> None:
        r = self.gen("startpos\nstartpos moves 7g7f\n", "--mode", "selfplay", "--plies", 6)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("2/2 lines, 12 searches", r.stdout)

    def test_wrong_arguments(self) -> None:
        r = self.gen("startpos\n", "--option", "FV_SCAL=20")
        self.assertEqual(r.returncode, 1)
        self.assertIn("FV_SCALE", r.stderr)
        self.assertEqual(self.gen("startpos\n", "--step", 0).returncode, 2)


class ScoreSelect(Temp):
    def test_unknown_winner_is_not_a_draw(self) -> None:
        rng = np.random.default_rng(0)

        def game(winner: object) -> str:
            plies = [{"ply": k + 1, "play": f"cp {rng.integers(-900, 900)}", "analyses": [f"cp {rng.integers(-900, 900)}", "cp 35281" if k == 5 else "cp 90"]}
                     for k in range(20)]
            return json.dumps({"position": "position startpos moves 7g7f", "winner": winner, "plies": plies})

        rows = [game(w) for w in ["black", "white", "draw"] * 10 + ["?", None]]
        (self.dir / "k.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
        r = run("score_select_compare.py", self.dir / "k.jsonl")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("30 局 / 局面 600 ", r.stdout)
        self.assertIn("欠けのない 570 局面", r.stdout)
        self.assertIn("勝敗の分からない対局 2 局", r.stdout)


if __name__ == "__main__":
    unittest.main()
