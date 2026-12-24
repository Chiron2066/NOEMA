"""Build the anonymous supplement for double-blind review from the committed files.

    python analysis/make_supplement.py          # writes noema_supplement.zip next to the repository

Leaves out what identifies the authors or is not needed for review, then searches every remaining file for the names,
e-mail addresses and account names found in git's settings and history. If one turns up, nothing is written.
"""
import argparse
import io
import os
import re
import subprocess
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEAVE_OUT = re.compile(r"^(LICENSE|CITATION|AUTHORS|\.git|analysis/make_supplement\.py$|NOEMA_paper_draft|PAPER_NOTES)|/lora/README\.md$")
COMMON = {"github", "users", "home", "noreply", "gmail", "googlemail", "outlook", "hotmail", "icloud", "https", "http", "noema",
          "main", "origin", "fetch", "push", "root", "user", "local", "mail", "test", "admin"}
LIMIT_MB = 100                                  # TMLR's limit for supplementary material


def git(*args):
    return subprocess.run(["git", "-C", ROOT, *args], capture_output=True, text=True).stdout


def identity(extra, ignore):
    """Words of four or more letters from names, addresses, remotes and the home folder."""
    text = " ".join([git("log", "--all", "--format=%an %ae %cn %ce"), git("config", "user.name"), git("config", "user.email"),
                     git("remote", "-v"), os.path.basename(os.path.expanduser("~")), *extra])
    return {w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ0-9]{4,}", text)} - COMMON - {w.lower() for w in ignore}


def contents(name, data):
    """The bytes to search: the file itself, and the members of zip containers such as .npz and .docx."""
    yield data
    if zipfile.is_zipfile(io.BytesIO(data)):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for member in z.namelist():
                yield member.encode() + z.read(member)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--also", nargs="+", default=[], metavar="WORD", help="further words to search for, such as an employer")
    ap.add_argument("--ignore", nargs="+", default=[], metavar="WORD", help="words that occur in the data by chance")
    args = ap.parse_args()
    files = [f for f in git("ls-files").splitlines() if not LEAVE_OUT.search(f)]
    words = identity(args.also, args.ignore)
    if not files or not words:
        sys.exit("Run this inside a git clone with at least one commit.")
    # Long words are searched everywhere, short ones only as whole words, to avoid chance hits in binary data
    pattern = re.compile("|".join(re.escape(w) if len(w) > 6 else rf"\b{re.escape(w)}\b" for w in sorted(words)).encode(), re.I)
    data, hits = {}, []
    for f in files:
        with open(os.path.join(ROOT, f), "rb") as handle:
            data[f] = handle.read()
        for part in contents(f, data[f]):
            hits += [f"{f}: {m.group().decode(errors='replace')}" for m in pattern.finditer(part)]
    if hits:
        sys.exit("Identifying text found, nothing written:\n  " + "\n  ".join(sorted(set(hits))[:40]))
    target = os.path.join(os.path.dirname(ROOT), "noema_supplement.zip")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.writestr(zipfile.ZipInfo("noema/" + f, (2026, 1, 1, 0, 0, 0)), data[f], zipfile.ZIP_DEFLATED)
    size = os.path.getsize(target) / 1e6
    print(f"{target}: {len(files)} files, {size:.0f} MB; no trace of {len(words)} identifying words")
    if size > LIMIT_MB:
        sys.exit(f"The archive is larger than {LIMIT_MB} MB.")


if __name__ == "__main__":
    main()
