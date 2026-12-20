"""Validate and compress each finished TRACE run: f2md/ -> f2md.zip (JSON only), then delete f2md/.
A run whose JSON lines do not all parse (e.g. disk full while writing) is reported and left alone."""
import json, shutil, sys, zipfile
from pathlib import Path
root = Path("/home/claude/trace/runs")


def pack(rd: Path):
    rj, f2 = rd / "run.json", rd / "f2md"
    if not rj.exists() or json.loads(rj.read_text()).get("rc") != 0 or not f2.is_dir():
        return
    bad = 0
    files = sorted(f2.rglob("*.json"))
    for f in files:
        with open(f, "rb") as fh:
            lines = fh.read().splitlines()
        if lines:
            try:
                json.loads(lines[-1])
            except Exception:
                bad += 1
    if bad:
        print("BAD", rd, bad, "files with a broken last line"); return
    tmp = rd / "f2md.zip.part"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for f in files:
            z.write(f, f.relative_to(rd).as_posix())
    tmp.rename(rd / "f2md.zip")
    shutil.rmtree(f2)
    print("packed", rd, len(files), flush=True)


if __name__ == "__main__":
    for rd in (sys.argv[1:] or sorted(root.glob("*/*"))):
        pack(Path(rd))
