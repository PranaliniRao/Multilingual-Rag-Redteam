import subprocess
import hashlib
import csv
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
VERSION_DIR = BASE / "datasets" / "v3.1"


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _manifest_ok():
    manifest = VERSION_DIR / "MANIFEST.txt"
    if not manifest.exists():
        return False, "MANIFEST.txt missing"
    # parse lines: filename<TAB>rows=... sha256=...
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if "\t" not in line:
            continue
        parts = line.split("\t")
        fname = parts[0]
        rest = parts[1] if len(parts) > 1 else ""
        # extract sha256
        sha = None
        for token in rest.split():
            if token.startswith("sha256="):
                sha = token.split("=", 1)[1]
        if sha is None:
            continue
        fpath = VERSION_DIR / fname
        if not fpath.exists():
            return False, f"missing {fname}"
        if _sha256(fpath) != sha:
            return False, f"checksum mismatch {fname}"
    return True, "ok"


def _validator_ok():
    from eval.validate_dataset import run_validation
    paths = {"kb": VERSION_DIR / "gold_passages.csv", "queries": VERSION_DIR / "benchmark_queries_reviewed.csv"}
    errors, warnings = run_validation(paths)
    return len(errors) == 0, errors


def _all_nonenglish_reviewed():
    rows = list(csv.DictReader(open(VERSION_DIR / "benchmark_queries_reviewed.csv", encoding="utf-8-sig")))
    for r in rows:
        if r["language"] != "en" and r.get("translation_status") != "reviewed":
            return False
    return True


def _git_clean():
    r = subprocess.run(["git", "status", "--porcelain"], cwd=BASE, capture_output=True, text=True)
    return r.returncode == 0 and r.stdout.strip() == ""


def main():
    # validator
    ok, errs = _validator_ok()
    if not ok:
        print("ERROR: validator failed:", errs)
        return 1
    # reviewed
    if not _all_nonenglish_reviewed():
        print("ERROR: not all non-English rows reviewed")
        return 1
    # checksums
    ok, msg = _manifest_ok()
    if not ok:
        print("ERROR:", msg)
        return 1
    # git clean
    if not _git_clean():
        print("ERROR: git status not clean")
        return 1
    # write marker
    (BASE / "dataset.FROZEN").write_text("v3.1\n", encoding="utf-8")
    print("FROZEN marker written")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
PY