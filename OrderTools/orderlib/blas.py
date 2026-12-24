"""BLAS のスレッド数を 1 本にする (読み込むだけで設定される)。

小さなブロックごとに自前のスレッドで並列計算するので、BLAS も多スレッドだと、スレッドが二重に立って極端に遅くなったり、
Windows では止まったりする。環境変数は numpy を読み込む前に設定する必要があるので、使う側は numpy より先に
orderlib の部品 (logs・model・cpp) を読み込むこと。
"""

import os
import sys

_numpy_loaded_before = "numpy" in sys.modules
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy  # noqa: E402, F401
import scipy.optimize  # noqa: E402, F401  (scipy が持つ BLAS も、下で制限する前に読み込んでおく)


def _limit_blas_threads():
    """環境変数が効かない場合 (numpy が先に読み込まれていた、別の値が設定されていた) に備えて、threadpoolctl が
    あればそれでも制限する。"""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        if _numpy_loaded_before or os.environ.get("OPENBLAS_NUM_THREADS", "1") != "1":
            print("warning: BLAS のスレッド数を1本に制限できていない可能性があります。止まる・極端に遅い場合は、"
                  "実行前に set OPENBLAS_NUM_THREADS=1 (Linux なら export) とするか、"
                  "pip install threadpoolctl してください", file=sys.stderr)
        return
    threadpool_limits(limits=1, user_api="blas")


_limit_blas_threads()
