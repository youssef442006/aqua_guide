#!/usr/bin/env python3
"""Extract a .rar into an (empty) directory using libarchive (pip install libarchive-c; needs libarchive with RAR support).
Usage: python scripts/00_extract_archive.py archive.rar target_dir      (alternative: `unrar x archive.rar target_dir/`)"""
import os, sys
import libarchive
src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
if os.listdir(dst): sys.exit(f"{dst} is not empty; refusing to extract into it")
os.chdir(dst)
with libarchive.file_reader(src) as a:
    for e in a:
        p = os.path.normpath(e.pathname)
        if p.startswith("..") or os.path.isabs(p): sys.exit(f"unsafe path in archive: {e.pathname}")
        if e.isdir: os.makedirs(p, exist_ok=True); continue
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        with open(p, "wb") as f:
            for b in e.get_blocks(): f.write(b)
        print("extracted", p)
