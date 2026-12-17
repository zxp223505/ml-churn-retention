"""在导入 numpy / sklearn 之前限制底层线程数。

原因：本机沙箱禁止创建命名管道，而 joblib 的 ThreadPool 后端
（sklearn 的 HistGradientBoosting、随机森林在 n_jobs>1 时使用）会通过
multiprocessing.pool.ThreadPool 创建 Pipe，从而报 WinError 5。
把 OpenMP / BLAS 线程数固定为 1，可以让这些估计器走串行路径，保证结果可复现。
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")
