"""Start-up must not import heavy optional libraries (perf task 3.3).

They are imported inside the functions that need them; importing the main
window with them blocked must still work.
"""

from __future__ import annotations

import os
import subprocess
import sys

HEAVY = ("sklearn", "scipy", "pandas", "torch", "onnxruntime", "insightface", "tensorflow")


def test_main_window_imports_without_heavy_libraries():
    code = (
        "import sys\n"
        f"for name in {HEAVY!r}:\n"
        "    sys.modules[name] = None  # any import of it now raises ImportError\n"
        "import app.ui.main_window\n"
        "import app.tree_studio.window\n"
        "print('ok')\n"
    )
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONPATH=os.getcwd())
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env=env, timeout=180)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.strip().endswith("ok")
