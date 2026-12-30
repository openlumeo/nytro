"""Incremental reverse blast-radius analyzer for `@verified` kernels (`nytro affected`).

Walks reverse typed dependency edges (`symbol <- defines <- file <- imports / calls`)
to determine the exact minimal set of downstream `@verified` kernels and callers
impacted by edited files or symbols.

Fail-closed path normalization: normalizes `./a/b.py` and `/abs/repo/a/b.py` to
repo-relative POSIX paths and exits non-zero on unresolved target queries rather
than silently printing "0 affected".
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from nytro.repo_graph import GraphEdge, RepoGraph, build_repo_graph


@dataclass(frozen=True)
class AffectedItem:
    node_id: str
    kind: str
    label: str
    file: str
    line: int
    depth: int
    is_verified: bool
    via_relation: str
    via_file: str
    via_lines: Tuple[int, ...] = ()


def _normalize_target_to_node_ids(query: str, graph: RepoGraph) -> List[str]:
    root = Path(graph.root).resolve()
    q = query.strip()
    if not q:
        return []

    # 1. Exact node_id match
    if q in graph.nodes:
        return [q]

    # 2. Repo-relative or absolute file path match
    p = Path(q)
    candidates: List[str] = []
    if p.is_absolute():
        try:
            candidates.append(p.resolve().relative_to(root).as_posix())
        except ValueError:
            pass
    else:
        norm = Path(q).as_posix()
        while norm.startswith("./"):
            norm = norm[2:]
        candidates.append(norm)
        try:
            candidates.append((Path.cwd() / q).resolve().relative_to(root).as_posix())
        except ValueError:
            pass

    for rel in candidates:
        fid = f"file:{rel}"
        if fid in graph.nodes:
            # Seed both the file node and all symbols defined in that file
            seeds = [fid]
            for e in graph.out_adj.get(fid, ()):
                if e.relation == "defines":
                    seeds.append(e.target)
                    for sub_e in graph.out_adj.get(e.target, ()):
                        if sub_e.relation == "defines":
                            seeds.append(sub_e.target)
            return seeds

    # 3. Bare symbol or `file::symbol` match
    if "::" in q:
        sym_id = q if q.startswith("sym:") else f"sym:{q}"
        if sym_id in graph.nodes:
            return [sym_id]

    matches = graph.symbol_by_bare_name.get(q, [])
    if matches:
        return list(matches)
    return []


def compute_affected(
    root_path: str | Path,
    targets: Sequence[str],
    *,
    max_depth: int = 8,
    allow_missing: bool = False,
) -> Dict[str, Any]:
    graph, _ = build_repo_graph(root_path)
    seed_ids: List[str] = []
    unresolved: List[str] = []
    for t in targets:
        matched = _normalize_target_to_node_ids(t, graph)
        if not matched:
            unresolved.append(t)
        else:
            seed_ids.extend(matched)

    if unresolved and not allow_missing:
        raise ValueError(
            "Unresolved target(s) not found in repository graph (fail-closed): "
            + ", ".join(unresolved)
        )

    visited: Dict[str, AffectedItem] = {}
    queue: deque[Tuple[str, int]] = deque()
    for sid in seed_ids:
        if sid not in visited and sid in graph.nodes:
            n = graph.nodes[sid]
            visited[sid] = AffectedItem(
                node_id=sid,
                kind=n.kind,
                label=n.label,
                file=n.source_file,
                line=n.lineno,
                depth=0,
                is_verified=n.is_verified,
                via_relation="seed",
                via_file=n.source_file,
                via_lines=(n.lineno,),
            )
            queue.append((sid, 0))

    while queue:
        cur, depth = queue.popleft()
        if depth >= max_depth:
            continue
        # Reverse walk: who depends on `cur`? (incoming imports / calls / defines)
        for edge in graph.in_adj.get(cur, ()):
            if edge.relation not in ("calls", "imports", "defines"):
                continue
            src = edge.source
            if src not in visited and src in graph.nodes:
                sn = graph.nodes[src]
                visited[src] = AffectedItem(
                    node_id=src,
                    kind=sn.kind,
                    label=sn.label,
                    file=sn.source_file,
                    line=sn.lineno,
                    depth=depth + 1,
                    is_verified=sn.is_verified,
                    via_relation=edge.relation,
                    via_file=edge.via_file,
                    via_lines=edge.via_lines,
                )
                queue.append((src, depth + 1))
        # When reaching a file node via `imports`, propagate into symbols defined by that file
        if cur.startswith("file:"):
            for edge in graph.out_adj.get(cur, ()):
                if edge.relation != "defines":
                    continue
                tgt = edge.target
                if tgt not in visited and tgt in graph.nodes:
                    tn = graph.nodes[tgt]
                    visited[tgt] = AffectedItem(
                        node_id=tgt,
                        kind=tn.kind,
                        label=tn.label,
                        file=tn.source_file,
                        line=tn.lineno,
                        depth=depth + 1,
                        is_verified=tn.is_verified,
                        via_relation="defined_in_affected_file",
                        via_file=edge.via_file,
                        via_lines=edge.via_lines,
                    )
                    queue.append((tgt, depth + 1))

    items = sorted(visited.values(), key=lambda it: (it.depth, not it.is_verified, it.file, it.line))
    verified_files = sorted({it.file for it in items if it.is_verified})
    verified_kernels = [asdict(it) for it in items if it.is_verified]
    return {
        "schema": "nytro.affected.v1",
        "root": graph.root,
        "targets": list(targets),
        "unresolved": unresolved,
        "affected_verified_files": verified_files,
        "affected_verified_kernels": verified_kernels,
        "affected_total": len(items),
        "items": [asdict(it) for it in items],
    }


def _git_diff_python_files(root: Path, git_ref: str) -> List[str]:
    proc = subprocess.run(
        ["git", "-C", str(root), "diff", "--name-only", git_ref, "--", "*.py"],
        text=True,
        capture_output=True,
        check=True,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip() and (root / line.strip()).is_file()]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="nytro affected",
        description="Compute reverse blast radius of edited files/symbols to incrementally re-verify @verified kernels.",
    )
    ap.add_argument("targets", nargs="*", help="Changed file paths or symbol names")
    ap.add_argument("--root", default=".", help="Repository root (default: .)")
    ap.add_argument("--git-diff", dest="git_diff", default="", help="Discover changed .py files via `git diff --name-only <ref>`")
    ap.add_argument("--max-depth", type=int, default=8, help="Max reverse traversal depth (default: 8)")
    ap.add_argument("--allow-missing", action="store_true", help="Do not fail closed on unresolved targets")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    ns = ap.parse_args(argv)

    root = Path(ns.root).resolve()
    targets = list(ns.targets)
    if ns.git_diff:
        try:
            targets.extend(_git_diff_python_files(root, ns.git_diff))
        except Exception as exc:
            print(f"nytro affected: git diff failed: {exc}", file=sys.stderr)
            return 2

    if not targets:
        print("nytro affected: provide at least one target path/symbol or --git-diff <ref>", file=sys.stderr)
        return 2

    try:
        res = compute_affected(root, targets, max_depth=ns.max_depth, allow_missing=ns.allow_missing)
    except ValueError as exc:
        print(f"nytro affected: {exc}", file=sys.stderr)
        return 2

    if ns.json:
        print(json.dumps(res, indent=2))
        return 0

    print(
        f"Nytro Affected Analysis ({res['root']}): {len(res['affected_verified_kernels'])} @verified kernel(s) "
        f"across {len(res['affected_verified_files'])} file(s) ({res['affected_total']} total nodes)"
    )
    for k in res["affected_verified_kernels"]:
        print(f"  - [depth={k['depth']}] {k['file']}:{k['line']}  {k['label']} (via {k['via_relation']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
