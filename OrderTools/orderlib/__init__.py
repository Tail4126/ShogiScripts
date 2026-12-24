"""OrderTools のスクリプトが共通で使う部品 (これだけを実行しても何もしない)。

  logs.py    MOVE_ORDER_LOG のログの読み込み、対局ごとの分割、元の式の再現
  model.py   線形モデルとテーブルの学習、評価の指標、対局ごとの誤差
  cpp.py     movepick_quiets.h に貼る C++ コードの出力
  blas.py    BLAS のスレッド数の設定

orderlib を読み込むと、PsvTools の部品 (psvlib フォルダと psv_fit_scale.py) も読み込めるようになる。探す場所は、
  1. OrderTools のスクリプトと同じフォルダ (PsvTools と OrderTools の中身を、1 つのフォルダにまとめて置いたとき)
  2. 隣の PsvTools フォルダ (リポジトリ ShogiScripts と同じ置き方のとき)
  3. Python がふだんモジュールを探す場所 (PYTHONPATH や、Windows では venv のフォルダのすぐ下も入る)
"""

import importlib.util
import sys
from pathlib import Path


def _find_psvtools():
    tools = Path(__file__).resolve().parents[1]
    psvtools = tools.parent / "PsvTools"
    if (tools / "psvlib").is_dir():
        return  # スクリプトと同じフォルダは、Python が最初に探す
    if (psvtools / "psvlib").is_dir():
        sys.path.insert(1, str(psvtools))  # ほかの場所に別の版があっても、隣のものを使う
    elif importlib.util.find_spec("psvlib") is None:
        sys.exit(f"error: PsvTools の psvlib フォルダが見つかりません。{tools} に PsvTools の中身も置くか、"
                 f"{psvtools} に PsvTools を置いてください")


_find_psvtools()
