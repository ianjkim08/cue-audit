"""Scan packaged executable sources for duplicate bodies and study documents for broken local links."""

import ast
import collections
import re
import sys
from pathlib import Path
from urllib.parse import unquote


def inventory():
    bodies = collections.defaultdict(list)
    issues = []
    files = sorted(
        p
        for p in Path(".").rglob("*.py")
        if not any(
            part.startswith(".") or part in ("build", "ci-runs") for part in p.parts
        )
    )
    for p in files:
        tree = ast.parse(p.read_bytes(), filename=str(p))
        for f in ast.walk(tree):
            if (
                isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
                and f.end_lineno - f.lineno >= 10
            ):
                key = ast.dump(ast.Module(body=f.body, type_ignores=[]))
                bodies[key].append(p.as_posix() + ":" + f.name)
    for p in Path(".").glob("*.md"):
        for target in re.findall(r"\]\(([^ )]+)\)", p.read_text(encoding="utf8")):
            local = unquote(target.split("#")[0])
            if local and ":" not in local and not Path(local).exists():
                issues.append((str(p), local))
    print(len(files), "source modules")
    for v in bodies.values():
        if len(v) > 1:
            print(", ".join(v))
    for p, link in issues:
        print(p, link)
    if "--check" in sys.argv and issues:
        raise ValueError("Unresolved document links")


if __name__ == "__main__":
    inventory()
