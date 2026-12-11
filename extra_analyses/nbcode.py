"""Load the exact functions of finetune_yolo_uadetrac.ipynb by executing its own cells (no copied code).

Used by the other scripts in this folder; they must be run from the project folder, where the notebook is."""
import ast, json
from pathlib import Path

NB = "finetune_yolo_uadetrac.ipynb"


def cells():
    nb = json.loads(Path(NB).read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _only(src, keep):
    """Keep only top-level statements of the given AST types (e.g. function definitions)."""
    tree = ast.parse(src)
    tree.body = [n for n in tree.body if isinstance(n, keep)]
    return compile(tree, NB, "exec")


def _no_side_effects(src):
    """Drop top-level for-loops (mkdir) and bare print/display expressions."""
    tree = ast.parse(src)
    tree.body = [n for n in tree.body if not isinstance(n, (ast.For, ast.Expr))]
    return compile(tree, NB, "exec")


def load_boot():
    """Minimal namespace for the bootstrap: cell 22 (prep, _ap, ap_from, compare) with the constants it needs."""
    import numpy as np
    c = cells()
    assert "IOU_THRS = np.linspace(0.5, 0.95, 10)" in c[20] and "SEED = 0" in c[2]
    G = {"np": np, "SMOKE": False, "SEED": 0, "IOU_THRS": np.linspace(0.5, 0.95, 10)}
    exec(c[21], G)
    assert G["N_BOOT"] == 1000
    return G


def load_full():
    """Namespace with config, XML helpers, ignored-region helpers, test set, predictor, evaluator, bootstrap, label helpers."""
    c = cells()
    G = {"display": print}
    exec(c[1], G)                                              # cell 2: imports (+ env print, CUDA assert)
    exec(_no_side_effects(c[2]), G)                            # cell 3: settings, without mkdir and print
    exec(c[3], G)                                              # cell 4: read XMLs, IMG_ROOT, test_xmls (read-only)
    exec(_only(c[7], (ast.FunctionDef,)), G)                   # cell 8: ignored_mask, ioa_in_mask only
    for k in (19, 20, 21, 22):                                 # test set, predictor, evaluator, bootstrap
        exec(c[k - 1], G)
    exec(_only(c[24], (ast.FunctionDef,)), G)                  # cell 25: load_gt_cls, not_on_van, ... (functions only)
    G["VAN"] = G["CLASS_ID"]["van"]
    return G
