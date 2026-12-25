"""Puts the website together in one folder, ready for GitHub Pages.

    python web/build_site.py site

It copies the page, the same Python package the desktop app uses, and the libraries in web/lib/
(see web/README.md for where those come from). Needs only Python.
"""
import json
import shutil
import sys
import zipfile
from pathlib import Path

WEB = Path(__file__).parent
PACKAGE = WEB.parent / "bachimeter"
SITE = "/lib/python3.14/site-packages"


def main(out: Path):
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(WEB / "lib", out / "vendor")
    for f in ("app.js", "sw.js", "py-worker.js", "whisper-worker.js"):
        shutil.copy(WEB / f, out)
    with zipfile.ZipFile(out / "bachimeter.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(PACKAGE.iterdir()):
            if f.suffix in (".py", ".json", ".html"):
                z.write(f, f"bachimeter/{f.name}")
        z.write(WEB / "engine.py", "engine.py")
    page = (PACKAGE / "upload.html").read_text(encoding="utf-8")
    assert page.count("<script>") == 1
    (out / "index.html").write_text(page.replace("<script>", '<script src="app.js"></script>\n<script>'), encoding="utf-8")
    lock = json.loads((out / "vendor/pyodide/pyodide-lock.json").read_text())
    unpack = [["bachimeter.zip", SITE]] + [[f"vendor/wheels/{f.name}", SITE] for f in sorted((WEB / "lib/wheels").glob("*.whl"))]
    (out / "files.json").write_text(json.dumps({"packages": sorted(lock["packages"]), "unpack": unpack}))
    (out / ".nojekyll").touch()
    print(f"{out}: {sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 1e6:.0f} MB")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "site"))
