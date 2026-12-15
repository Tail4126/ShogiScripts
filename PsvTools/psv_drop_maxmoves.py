#!/usr/bin/env python3
"""シャッフル前の PSV から、最大手数で引き分けになった対局を取り除く。

yo_selfplay_psv.py は 1 局分の局面をまとめて書き出すので、シャッフル前のファイルでは
同じ対局の局面が連続している (psv_split.py と同じく、gamePly が前の局面より小さくなった所を
新しい対局の始まりとみなす)。

最大手数の引き分けの見分け方:
  - --kifu を指定したとき: 同じ生成の JSONL の終局理由 (reason が "max_moves") で決める。
    PSV と JSONL の局の並びと局ごとの局面数を (psv_check.py と同じ方法で) 位置合わせし、食い違ったら
    何も書かずに止まる (psv_check.py --kifu --fix で直してから使う)。JSONL が PSV の後ろの方だけに
    対応している (前半を --kifu-out なしで生成した) ときは、JSONL のない前半を下の PSV だけの方法で決める。
  - --kifu がないとき: PSV だけで決める。対局の全局面の勝敗が引き分け (0) で、
    最後の局面の gamePly が --max-moves - --ply-margin 以上なら最大手数の引き分けとみなす。
    千日手で 320 手近くまで続いた対局をまれに取り違えるが、量は無視できる。

大きな入力 (数十億局面): 対局ごとの値は 1 局 40 バイトほどの配列で持つ (以前は 1 局 250 バイトほど使い、
数千万局では足りなくなった)。対局の切れ目が多すぎる (シャッフル後のファイル) ときは止める。

千日手 (repetition) の引き分けは残す。シャッフル (psv_shuffle.py) や psv_split.py の前にかける。

例:
  python psv_drop_maxmoves.py teacher.psv -o teacher_nomax.psv --kifu teacher.jsonl --kifu-out teacher_nomax.jsonl
  python psv_drop_maxmoves.py teacher.psv -o teacher_nomax.psv             (PSV だけで判定)
"""

import argparse
import json
from array import array
import logging
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

RECORD = 40          # PackedSfenValue 1 件のバイト数
PLY_OFS = 36         # gamePly (uint16) の位置
RESULT_OFS = 38      # game_result (int8: 1 勝ち / 0 引き分け / -1 負け) の位置
CHUNK = 1 << 22      # 一度に読み書きする局面数 (4M 局面 = 160MB)

# psv_check.py と同じ、JSONL の行を丸ごと json.loads せずに読むための正規表現
_RE_GAME = re.compile(rb'^\{"game": (-?\d+), ')
_RE_REASON = re.compile(rb'"reason": "((?:[^"\\]|\\.)*)", "plies": \[')
_WRITTEN = b'"written": true'


def record_count(path: Path) -> int:
    size = path.stat().st_size
    if size % RECORD:
        logging.warning("%s の大きさが %d バイトの倍数ではありません。末尾の書きかけ %d バイトは無視します",
                        path, RECORD, size % RECORD)
    return size // RECORD


def progress(msg: str, done: float, t0: float, last: list[float]) -> None:
    now = time.monotonic()
    if now - last[0] >= 1.0:
        last[0] = now
        print(f"\r  {msg} {done:.1%} ({now - t0:.0f}s)", end="", file=sys.stderr, flush=True)


def find_games(mm: np.memmap, total: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """各対局の (先頭の局面番号, 最後の gamePly, 全局面が引き分けか) を返す。

    チャンクごとに numpy でまとめて計算する (以前は対局ごとに Python のループを回していた)。
    1 局あたり 8 + 2 + 1 バイト (以前は 24 バイト) なので、数千万局でもメモリに収まる。
    対局の切れ目が多すぎる (シャッフル後のファイルなど) ときは止める。
    """
    starts = [np.array([0], dtype=np.int64)]
    all_draw_parts = []  # 対局ごとの「勝敗が 0 でない局面がない」(チャンクをまたぐ対局は足し合わせてから)
    last_ply_parts = []
    t0, last = time.monotonic(), [0.0]
    prev_ply = None
    carry_nonzero = 0
    n_games = 1
    for lo in range(0, total, CHUNK):
        hi = min(total, lo + CHUNK)
        block = np.asarray(mm[lo:hi])
        ply = np.ascontiguousarray(block[:, PLY_OFS:PLY_OFS + 2]).view("<u2").ravel()
        nz = (block[:, RESULT_OFS] != 0).astype(np.int64)
        # このチャンクの中の対局の始まり (チャンク先頭は前のチャンクの最後と比べる)
        if prev_ply is None:
            local = np.nonzero(ply[1:] < ply[:-1])[0] + 1
        else:
            local = np.nonzero(ply < np.concatenate(([prev_ply], ply[:-1])))[0]
        # 境目で区切った区間ごとに nonzero を足す。最初の区間は前のチャンクから続く対局の分
        cuts = np.concatenate(([0], local, [hi - lo]))
        seg = np.add.reduceat(nz, cuts[:-1]) if len(nz) else np.zeros(0, dtype=np.int64)
        seg[cuts[:-1] == cuts[1:]] = 0  # 空の区間 (チャンク先頭がちょうど対局の始まり)
        if len(local):
            done = seg[:-1].copy()  # このチャンクの中で終わった対局 (先頭は前のチャンクから続いていた対局)
            done[0] += carry_nonzero
            all_draw_parts.append(done == 0)
            # 終わった対局の最後の gamePly (チャンクの先頭で終わったなら前のチャンクの最後の局面)
            last_ply_parts.append(np.where(local > 0, ply[np.maximum(local - 1, 0)].astype(np.int64),
                                           -1 if prev_ply is None else prev_ply).astype(np.int32))
            carry_nonzero = int(seg[-1])
        else:
            carry_nonzero += int(seg[0])
        starts.append(local.astype(np.int64) + lo)
        n_games += len(local)
        if n_games > (1 << 20) and n_games * 4 > hi:
            raise SystemExit(f"対局の切れ目が多すぎます ({hi:,} 局面で {n_games:,} 局)。シャッフル後のファイルではありませんか。"
                             "このスクリプトはシャッフル前の PSV (yo_selfplay_psv.py の出力) に使ってください")
        prev_ply = int(ply[-1])
        progress("対局の切れ目を探しています", hi / total, t0, last)
    all_draw_parts.append(np.array([carry_nonzero == 0]))
    last_ply_parts.append(np.array([prev_ply], dtype=np.int32))
    print(file=sys.stderr)
    starts_a = np.concatenate(starts)
    del starts
    return starts_a, np.concatenate(last_ply_parts), np.concatenate(all_draw_parts)


def align_games(psv_len: np.ndarray, js_len: np.ndarray, window: int = 16, run: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """PSV の局ごとの局面数と JSONL の局ごとの書き出し局面数 (0 の局を除く) を位置合わせする。

    yo_selfplay_psv.py は PSV と JSONL に同じ順で 1 局ずつ書くので、両方に入っている局は同じ順に並ぶ。
    片方にしかない局 (--kifu-out なしで生成した分、書き込みの途中で止まった局など) を飛ばしながら、
    局面数の並びが一致する所を対応させる。戻り値は対応した (PSV の局番号, JSONL の局番号) の配列。

      1. JSONL の最初の局から run 局の並びが PSV のどこから始まるかを探す (見つからなければ JSONL の次の局から)
      2. そこから両方を順に進め、食い違ったら、両方を合わせて window 局まで飛ばして run 局の並びが
         再び一致する所を探す (飛ばす局数の合計が少ない方を優先)。JSONL の先頭の方は逆向きに同じことをする
    """
    n_p, n_j = len(psv_len), len(js_len)
    empty = np.zeros(0, dtype=np.int64)
    if n_p == 0 or n_j == 0:
        return empty, empty

    start = None
    for j0 in range(min(n_j, 256)):
        k = min(run, n_j - j0)
        cand = np.nonzero(psv_len == js_len[j0])[0]
        for t in range(1, k):
            cand = cand[cand + t < n_p]
            cand = cand[psv_len[cand + t] == js_len[j0 + t]]
            if len(cand) == 0:
                break
        if len(cand):
            start = (int(cand[0]), j0)
            break
    if start is None:
        return empty, empty

    def walk(pl: np.ndarray, jl: np.ndarray, i: int, j: int) -> list[tuple[int, int, int]]:
        """(i, j) から両方を進めて、一致した区間 (PSV の位置, JSONL の位置, 長さ) を返す。"""
        np_, nj_ = len(pl), len(jl)
        out: list[tuple[int, int, int]] = []
        while i < np_ and j < nj_:
            n = min(np_ - i, nj_ - j, 1 << 16)
            eq = pl[i:i + n] == jl[j:j + n]
            k = n if eq.all() else int(np.argmin(eq))
            if k:
                out.append((i, j, k))
                i += k
                j += k
                continue
            # 飛ばした先で一致が長く続く所にする (同じ長さなら飛ばす局数の合計が少ない方)。run 局一致すれば
            # そこで決める。3 局以上続く所がなければ (末尾まで一致して届く短い所を除いて) 位置合わせをやめる
            found = None
            best = (0, 0, None)  # (一致した局数, -飛ばした局数, (di, dj))
            for s_ in range(1, 2 * window + 1):
                for di in range(max(0, s_ - window), min(s_, window) + 1):
                    dj = s_ - di
                    r = min(run, np_ - i - di, nj_ - j - dj)
                    if r <= 0:
                        continue
                    eq2 = pl[i + di:i + di + r] == jl[j + dj:j + dj + r]
                    m = r if eq2.all() else int(np.argmin(eq2))
                    ok = m >= 3 or (m == r and m > 0)
                    if ok and (m, -s_) > best[:2]:
                        best = (m, -s_, (di, dj))
                if best[0] >= run:
                    break
            found = best[2]
            if found is None:
                break
            i += found[0]
            j += found[1]
        return out

    o, j0 = start
    ranges = walk(psv_len, js_len, o, j0)
    if j0 > 0 and o > 0:
        # JSONL の先頭の方は、見つけた所から逆向きに位置合わせする (先頭近くで局が抜けているとき)
        back = walk(psv_len[:o][::-1].copy(), js_len[:j0][::-1].copy(), 0, 0)
        ranges = sorted([(o - a - k, j0 - b - k, k) for a, b, k in back]) + ranges
    if not ranges:
        return empty, empty
    mp = np.concatenate([np.arange(a, a + k, dtype=np.int64) for a, _, k in ranges])
    mj = np.concatenate([np.arange(b, b + k, dtype=np.int64) for _, b, k in ranges])
    return mp, mj


def read_kifu(path: Path) -> tuple[np.ndarray, np.ndarray, list[str], int]:
    """JSONL の各行の (PSV に書いた局面数, 終局理由の番号) を読む。書きかけの最後の行は読まない。

    戻り値: (局面数 int32, 終局理由の番号 uint16, 終局理由の一覧, 読んだバイト数)。
    1 局 6 バイトの配列で持つ (以前は Python のタプルで 1 局 200 バイトほど使い、数千万局では足りなくなった)。
    """
    written = array("i")
    reason_ids = array("H")
    reasons: dict[str, int] = {}
    size = path.stat().st_size
    t0, last = time.monotonic(), [0.0]
    done = 0
    complete_bytes = 0
    with path.open("rb", buffering=1 << 20) as f:
        for line in f:
            done += len(line)
            if not line.endswith(b"\n"):
                logging.warning("JSONL の最後の行は書きかけなので読みません")
                break
            complete_bytes = done
            s = line.rstrip(b"\r\n")
            if not s.strip():
                continue
            mg, mr = _RE_GAME.match(s), _RE_REASON.search(s)
            if mg and mr and s.endswith(b"}"):
                reason, w = json.loads(b'"' + mr.group(1) + b'"'), s.count(_WRITTEN)
            else:
                try:
                    g = json.loads(s)
                    reason, w = str(g.get("reason", "?")), sum(1 for d in g["plies"] if d.get("written"))
                except (ValueError, KeyError, TypeError, AttributeError):
                    raise SystemExit(f"{path} の {len(written) + 1:,} 行目 (空行を除く) が読めません。"
                                     f"psv_check.py <PSV> --kifu {path} --fix で直したファイルを使ってください") from None
            rid = reasons.get(reason)
            if rid is None:
                rid = reasons[reason] = len(reasons)
            written.append(w)
            reason_ids.append(rid)
            if size > (1 << 28):
                progress("棋譜を読んでいます", done / size, t0, last)
    if size > (1 << 28):
        print(file=sys.stderr)
    w_a = np.frombuffer(written, dtype=np.int32).copy() if len(written) else np.zeros(0, dtype=np.int32)
    r_a = np.frombuffer(reason_ids, dtype=np.uint16).copy() if len(reason_ids) else np.zeros(0, dtype=np.uint16)
    return w_a, r_a, list(reasons), complete_bytes


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="シャッフル前の PSV から最大手数で引き分けになった対局を取り除く (千日手の引き分けは残す)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("input", type=Path, help="シャッフル前の PSV (yo_selfplay_psv.py の出力)")
    p.add_argument("-o", "--output", type=Path, required=True, help="取り除いた後の PSV")
    p.add_argument("--kifu", type=Path, default=None,
                   help="同じ生成の --kifu-out の JSONL。指定すると終局理由で正確に判定する")
    p.add_argument("--kifu-out", type=Path, default=None,
                   help="取り除いた対局を除いた JSONL を書く (--kifu が必要。psv_check.py --kifu で突き合わせるとき用)")
    p.add_argument("--max-moves", type=int, default=320, help="生成のときの --max-moves (--kifu がないときの判定用)")
    p.add_argument("--ply-margin", type=int, default=2,
                   help="--kifu がないとき、最後の gamePly が max-moves - この値 以上の引き分けを最大手数とみなす")
    p.add_argument("--force", action="store_true", help="出力ファイルが既にあっても上書きする")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    src = args.input
    if not src.is_file():
        raise SystemExit(f"入力が見つかりません: {src}")
    if args.kifu_out is not None and args.kifu is None:
        raise SystemExit("--kifu-out には --kifu が必要です")
    outs = [args.output] + ([args.kifu_out] if args.kifu_out else [])
    for o in outs:
        if o.exists() and o.resolve() in (src.resolve(), args.kifu.resolve() if args.kifu else None):
            raise SystemExit(f"出力が入力と同じファイルです: {o}")
        if o.exists() and not args.force:
            raise SystemExit(f"出力ファイルが既にあります (上書きするなら --force): {o}")

    total = record_count(src)
    if total == 0:
        raise SystemExit("局面が 1 つもありません")
    mm = np.memmap(src, dtype=np.uint8, mode="r", shape=(total, RECORD))
    logging.info("入力 %s: %s 局面", src, f"{total:,}")
    starts, last_ply, all_draw = find_games(mm, total)
    n_games = len(starts)
    lengths = np.diff(np.append(starts, total)).astype(np.int32)
    logging.info("対局 %s 局 (うち全局面が引き分けの対局 %s 局)", f"{n_games:,}", f"{int(all_draw.sum()):,}")

    if args.kifu is not None:
        kifu_w, kifu_reason, reason_names, kifu_bytes = read_kifu(args.kifu)
        # 1 局面も書かなかった対局は PSV に現れないので除いて突き合わせる
        w_rows = np.flatnonzero(kifu_w > 0)  # 書いた局の JSONL の行番号 (空行を除く)
        js_len = kifu_w[w_rows].astype(np.int64)
        mp, mj = align_games(lengths, js_len)
        if not len(mp):
            raise SystemExit(f"PSV と JSONL が対応しません (PSV {n_games:,} 局 / JSONL {len(w_rows):,} 局)。"
                             "ファイルの組み合わせを確認するか、--kifu を付けずに PSV だけで判定してください")
        head = int(mp[0])
        matched = np.zeros(n_games, dtype=bool)
        matched[mp] = True
        extra_psv = np.nonzero(~matched)[0]
        extra_psv = extra_psv[extra_psv >= head]
        n_extra_js = len(w_rows) - len(mj)
        tail_only = len(extra_psv) == 1 and int(extra_psv[0]) == n_games - 1 and n_extra_js == 0
        if (len(extra_psv) and not tail_only) or n_extra_js:
            raise SystemExit(f"PSV と JSONL の局の並びが合いません (JSONL にない局 {len(extra_psv):,} / PSV にない局 "
                             f"{n_extra_js:,})。psv_check.py {src} --kifu {args.kifu} --fix で直したファイルを使うか、"
                             "--kifu を付けずに PSV だけで判定してください")
        heuristic = all_draw & (last_ply >= args.max_moves - args.ply_margin)
        drop = heuristic.copy()  # JSONL のない局 (先頭の分と、書きかけで止まった最後の 1 局) は PSV だけで決める
        max_id = reason_names.index("max_moves") if "max_moves" in reason_names else -1
        drop[mp] = kifu_reason[w_rows[mj]] == max_id
        if np.any(drop[mp] & ~all_draw[mp]):
            raise SystemExit("JSONL で max_moves なのに PSV で勝敗が付いている対局があります。ファイルの組み合わせを確認してください")
        if head:
            logging.info("JSONL のない PSV の先頭 %s 局は PSV だけで判定します (うち最大手数 %s 局)",
                         f"{head:,}", f"{int(heuristic[:head].sum()):,}")
        if tail_only:
            logging.warning("PSV の最後の 1 局が JSONL にありません (書き込みの途中で止めた局)。PSV だけで判定します")
        logging.info("JSONL %s 局を PSV と突き合わせました (すべて一致)", f"{len(mj):,}")
    else:
        drop = all_draw & (last_ply >= args.max_moves - args.ply_margin)

    keep_games = ~drop
    n_drop, pos_drop = int(drop.sum()), int(lengths[drop].sum(dtype=np.int64))
    draw_kept = int((all_draw & keep_games).sum())

    # 残す対局の連続した区間をまとめてコピーする (区間は numpy で求め、memmap の範囲をそのまま書く)
    tmp = args.output.with_name(args.output.name + ".tmp")
    t0, last = time.monotonic(), [0.0]
    written_pos = 0
    edge = np.diff(np.concatenate(([0], keep_games.astype(np.int8), [0])))
    run_a, run_b = np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)  # 残す対局の区間 [run_a, run_b)
    with open(tmp, "wb") as out:
        for k0, k1 in zip(run_a.tolist(), run_b.tolist()):
            a, b = int(starts[k0]), int(starts[k1]) if k1 < n_games else total
            for lo in range(a, b, CHUNK):
                hi = min(b, lo + CHUNK)
                out.write(mm[lo:hi])
                written_pos += hi - lo
                progress("書き出しています", written_pos / max(1, total - pos_drop), t0, last)
    print(file=sys.stderr)
    os.replace(tmp, args.output)

    logging.info("取り除いた対局 %s 局 (%.2f%%)、局面 %s (%.2f%%)", f"{n_drop:,}", 100 * n_drop / n_games,
                 f"{pos_drop:,}", 100 * pos_drop / total)
    logging.info("残した引き分け (千日手など) %s 局", f"{draw_kept:,}")
    logging.info("出力 %s: %s 局 %s 局面", args.output, f"{n_games - n_drop:,}", f"{written_pos:,}")

    if args.kifu_out is not None:
        drop_rows = set(w_rows[mj[drop[mp]]].tolist())
        tmpk = args.kifu_out.with_name(args.kifu_out.name + ".tmp")
        with args.kifu.open("rb", buffering=1 << 20) as f, open(tmpk, "wb") as out:
            row = -1
            read = 0
            for line in f:
                read += len(line)
                if read > kifu_bytes:
                    break
                if not line.rstrip(b"\r\n").strip():
                    continue
                row += 1
                if row not in drop_rows:
                    out.write(line)
        os.replace(tmpk, args.kifu_out)
        logging.info("棋譜 %s: %s 局を除いて書き出しました", args.kifu_out, f"{len(drop_rows):,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
