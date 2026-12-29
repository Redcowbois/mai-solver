from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_REPO = "chika3742/majdata-charts"
DEFAULT_OUT_DIR = Path("data/raw/corpus")
USER_AGENT = "mai-solver-extractor/0.1"


def _github_headers() -> dict[str, str]:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _fetch_json(url: str, timeout: float = 20.0) -> dict:
    req = urllib.request.Request(url, headers=_github_headers())
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_default_branch(repo: str) -> str:
    meta = _fetch_json(f"https://api.github.com/repos/{repo}")
    return str(meta.get("default_branch", "main"))


def list_simai_paths(repo: str, branch: str | None = None) -> tuple[str, list[str]]:
    """Use the GitHub Git Trees API (1 request) to find all maidata.txt / .simai paths in a repo."""
    resolved_branch = branch or _get_default_branch(repo)
    tree_url = f"https://api.github.com/repos/{repo}/git/trees/{resolved_branch}?recursive=1"
    tree_data = _fetch_json(tree_url)

    paths: list[str] = []
    for entry in tree_data.get("tree", []):
        if entry.get("type") != "blob":
            continue
        p = str(entry.get("path", ""))
        lower = p.lower()
        if lower.endswith("maidata.txt") or lower.endswith(".simai"):
            paths.append(p)

    paths.sort()
    return resolved_branch, paths


def _safe_filename(repo_path: str) -> str:
    """Turn a repo path like 'songs/freedom-dive/maidata.txt' into a unique safe filename."""
    parts = [p for p in Path(repo_path).parts if p.lower() != "maidata.txt"]
    stem = "_".join(parts) if parts else Path(repo_path).stem
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", stem).strip("._ ")
    if not stem:
        stem = "chart"
    return f"{stem}.txt"


def _download_one(repo: str, branch: str, repo_path: str, out_dir: Path, overwrite: bool = False) -> tuple[str, Path | None, str | None]:
    dest = out_dir / _safe_filename(repo_path)
    if dest.exists() and not overwrite:
        return repo_path, dest, "skipped (exists)"

    quoted_path = urllib.parse.quote(repo_path, safe="/")
    raw_url = f"https://raw.githubusercontent.com/{repo}/{branch}/{quoted_path}"
    req = urllib.request.Request(raw_url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=20.0) as resp:
            content = resp.read()
        dest.write_bytes(content)
        return repo_path, dest, None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return repo_path, None, str(exc)


def download_charts(
    repo: str = DEFAULT_REPO,
    out_dir: Path = DEFAULT_OUT_DIR,
    count: int = 75,
    branch: str | None = None,
    workers: int = 8,
    overwrite: bool = False,
) -> list[Path]:
    """Download up to `count` raw simai/maidata.txt files from a GitHub repo into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_branch, all_paths = list_simai_paths(repo, branch=branch)

    if not all_paths:
        raise RuntimeError(f"No maidata.txt or .simai files found in {repo}@{resolved_branch}")

    selected = all_paths[:count] if count > 0 else all_paths
    print(f"Found {len(all_paths)} simai files in {repo}@{resolved_branch}; downloading {len(selected)} into {out_dir}...")

    downloaded: list[Path] = []
    failed = 0
    skipped = 0

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [
            pool.submit(_download_one, repo, resolved_branch, rp, out_dir, overwrite)
            for rp in selected
        ]
        for fut in as_completed(futures):
            rp, dest, note = fut.result()
            if dest is not None:
                downloaded.append(dest)
                if note and note.startswith("skipped"):
                    skipped += 1
            else:
                failed += 1
                print(f"  [FAIL] {rp}: {note}")

    downloaded.sort()
    print(f"Done: {len(downloaded) - skipped} downloaded, {skipped} skipped, {failed} failed (total ready: {len(downloaded)}).")
    return downloaded


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download raw simai/maidata.txt files from a GitHub repository.")
    parser.add_argument("--repo", default=DEFAULT_REPO, help=f"GitHub repo 'owner/name' (default: {DEFAULT_REPO}).")
    parser.add_argument("--branch", default=None, help="Branch name (auto-detected if omitted).")
    parser.add_argument("-n", "--count", type=int, default=75, help="Number of simai files to download (default: 75; 0 = all).")
    parser.add_argument("-o", "--out-dir", type=Path, default=DEFAULT_OUT_DIR, help=f"Output directory (default: {DEFAULT_OUT_DIR}).")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent download threads (default: 8).")
    parser.add_argument("--overwrite", action="store_true", help="Re-download files even if they already exist.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    download_charts(
        repo=args.repo,
        out_dir=args.out_dir,
        count=args.count,
        branch=args.branch,
        workers=args.workers,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
