#!/bin/sh
# Every test of the repo in one go. Needs: seminar2/.venv plus pytest, hypothesis, albumentations==1.4.2, scikit-image;
# Lean 4 (elan) for the exact model, otherwise those tests are skipped. PY=... picks another interpreter.
cd "$(dirname "$0")/../../../.." || exit 1
PY=${PY:-seminar2/.venv/bin/python}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} PYTHONDONTWRITEBYTECODE=1
rc=0
git ls-files '*.py' | xargs "$PY" -c 'import ast,sys; [ast.parse(open(f, encoding="utf-8").read(), f) for f in sys.argv[1:]]' || rc=1
command -v node >/dev/null && { node --check seminar2/demo/web/static/app.js || rc=1; }
for f in $(git ls-files '*.sh'); do bash -n "$f" || rc=1; done
(cd seminar2/lanes/quy/capture && "../../../../$PY" test_bands.py) || rc=1  # a script, not a pytest module
"$PY" -m pytest -q -p no:cacheprovider --import-mode=importlib -W ignore \
  $(git ls-files 'seminar2/**/test_*.py' 'seminar2/test_*.py' | grep -vE 'quy/capture/test_bands|minh/testing/') || rc=1
"$PY" -m pytest -q -p no:cacheprovider -W ignore seminar2/lanes/minh/testing || rc=1
exit $rc
