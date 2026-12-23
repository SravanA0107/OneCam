"""OneCam operator application: one camera, one Roboflow Workflow."""
import os

# numpy's OpenBLAS reserves about 480 MB for one thread per core, and this app does no linear algebra.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
