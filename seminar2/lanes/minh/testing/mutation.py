"""Mutation test: plant one small fault at a time in a module and see whether the tests notice.

Mutants come from cosmic-ray's operators; a fixed random sample is run in forked children, so heavy imports happen
once and no source file is touched.  Order: the suite that existed before, the new property and regression tests, the
Lean model; each one only sees what the earlier ones missed.

  python mutation.py {metrics|core|verify} N_MUTANTS OUT.json      (LEAN_CASES=150 BM_EXAMPLES=60 keep it short; needs pytest, hypothesis, cosmic-ray)
"""
from __future__ import annotations

import ast
import importlib
import json
import os
import random
import signal
import sys
import time
from pathlib import Path

import conftest  # noqa: F401  (sets sys.path)
from conftest import S2

HERE = Path(__file__).resolve().parent
TARGETS = {  # module file, import name, functions left out (cost timing, printing, CLI, model loading), old tests, new selection
    "metrics": ("eval/metrics.py", "seminar2.eval.metrics",
                {"measure_model_cost", "summarize_crossdata_json", "_print_crossdata_table", "main"},
                ["eval/test_metrics.py"], "test_M or sklearn or report or promise or curves or both_boot"),
    "core": ("posthoc/core.py", "core", set(), ["posthoc/test_posthoc.py"], "test_P or weighted or enroll or fusion or posthoc"),
    "verify": ("demo/verify.py", "verify", {"FacenetEmbedder", "try_load_embedder", "benchmark_1toN", "main"},
               ["demo/test_verify.py"], "test_S or identification or server or embedder or match_log"),
}


def skeleton(source):
    """The program without type annotations, which do nothing at run time."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        for field in ("annotation", "returns"):
            if getattr(node, field, None) is not None:
                setattr(node, field, None if field == "returns" or isinstance(node, ast.arg) else ast.Constant(0))
    return ast.dump(tree)


def child(source, name, args):
    """Exit code of pytest on the mutated module: 0 means the mutant survived."""
    pid = os.fork()
    if pid == 0:
        out = os.open(os.devnull, os.O_WRONLY)
        os.dup2(out, 1), os.dup2(out, 2)
        signal.alarm(60)  # an endless loop counts as detected
        code = 1
        try:
            mod = importlib.import_module(name)
            before = dict(vars(mod))
            exec(compile(source, mod.__file__, "exec"), mod.__dict__)
            for other in list(sys.modules.values()):  # modules that did `from ... import name` earlier hold the old object
                if str(S2) in str(getattr(other, "__file__", None)) and other is not mod:
                    for k, v in list(vars(other).items()):
                        if k in before and before[k] is v and not k.startswith("__"):
                            setattr(other, k, getattr(mod, k))
            import pytest
            code = int(pytest.main(["-q", "-x", "-p", "no:cacheprovider", "-W", "ignore", *args]))
        finally:
            os._exit(code)
    return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])


def main(target, n, out):
    from cosmic_ray.ast import get_ast, ast_nodes
    from cosmic_ray.mutating import mutate_code
    from cosmic_ray.plugins import get_operator, operator_names

    rel, name, skip, old, select = TARGETS[target]
    path = S2 / rel
    source = path.read_bytes()
    tree = ast.parse(source)
    spans = [(d.lineno, d.end_lineno) for d in tree.body if getattr(d, "name", None) in skip]
    owner = {ln: d.name for d in tree.body if hasattr(d, "name") for ln in range(d.lineno, d.end_lineno + 1)}
    specs, plain = [], skeleton(source)
    for op_name in operator_names():
        try:
            op, k = get_operator(op_name)(), 0
        except TypeError:  # two operators need the name of a variable
            continue
        for node in ast_nodes(get_ast(source.decode())):
            for start, _ in op.mutation_positions(node):
                line = start[0]
                if line in owner and not any(a <= line <= b for a, b in spans):
                    specs.append((op_name, k, line))
                k += 1
    random.Random(0).shuffle(specs)
    for heavy in ("torch", "sklearn.metrics", "scipy.stats", "hypothesis", "cv2", "fastapi.testclient", name):
        importlib.import_module(heavy)
    old_args = [str(S2 / t) for t in old]
    new_args = [str(HERE / "test_regressions.py"), str(HERE / "test_properties.py"), "-k", select]
    suites = [("old", old_args), ("new", new_args)]
    if target != "verify":
        suites.append(("lean", [str(HERE / "test_lean_oracle.py"), "-k", "report or thresholds or posthoc"]))
    for k, a in suites:
        assert child(source, name, a) == 0, f"the unmutated module must pass the {k} suite"
    rows, t0 = [], time.time()
    for op_name, k, line in specs[:n]:
        mutated = mutate_code(source.decode(), get_operator(op_name)(), k)
        try:
            same = mutated is None or skeleton(mutated) == plain
        except SyntaxError:
            same = True
        if same:
            continue
        verdict = next((k for k, a in suites if child(mutated, name, a)), "survived")
        rows.append({"op": op_name, "line": line, "in": owner[line], "caught_by": verdict,
                     "code": (mutated.decode() if isinstance(mutated, bytes) else mutated).splitlines()[line - 1].strip()[:150]})
    c = {v: sum(r["caught_by"] == v for r in rows) for v in ("old", "new", "lean", "survived")}
    Path(out).write_text(json.dumps({"module": rel, "possible": len(specs), "run": len(rows), "caught": c,
                                     "seconds": round(time.time() - t0), "mutants": rows}, indent=1))
    print(target, len(specs), "possible,", len(rows), "run,", c)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
