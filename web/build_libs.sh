#!/bin/bash
# Compiles Parselmouth and PocketSphinx for the browser (Linux, about ten minutes on four cores).
# Needs Python 3.14, git and curl. The results go to web/lib/wheels/.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); work=${1:-$(mktemp -d)}; cd "$work"
python3.14 -m venv venv && . venv/bin/activate
pip install -q pyodide-build
pyodide xbuildenv install 314.0.8
git clone -q --depth 1 https://github.com/emscripten-core/emsdk && emsdk/emsdk install 5.0.3 && emsdk/emsdk activate 5.0.3
. emsdk/emsdk_env.sh
include=$(find -L "$(pyodide config get python_include_dir)" -maxdepth 0)
export CFLAGS="-O3 -msimd128" CXXFLAGS="-O3 -msimd128"
export PARSELMOUTH_EXTRA_CMAKE_ARGS="-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF -DBUILD_TESTING=OFF -DPYTHON_INCLUDE_DIR:PATH=$include"
for p in praat-parselmouth==0.4.7 pocketsphinx==5.1.1; do
  name=${p%%==*}
  url=$(curl -s "https://pypi.org/pypi/$name/${p##*==}/json" | python -c "import json,sys;print(next(u['url'] for u in json.load(sys.stdin)['urls'] if u['packagetype']=='sdist'))")
  mkdir -p "$name" && curl -s "$url" | tar -xz --strip-components=1 -C "$name"
  (cd "$name" && patch -p1 < "$here/patches/$name-${p##*==}.patch" && pyodide build -o "$work/wheels")
done
# The 27 MB language model is never used.
zip -qd wheels/pocketsphinx-*.whl 'pocketsphinx/model/en-us/en-us.lm.bin'
cp wheels/*.whl "$here/lib/wheels/"
