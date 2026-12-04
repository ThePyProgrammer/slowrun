"""Check/format maintained code, preserving ASTs and immutable source mirrors."""

import argparse
import ast
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tomllib

ROOT = Path(__file__).resolve().parents[1]
PYTHON_ROOTS = ("src/slowrun", "examples", "tests", "tools")
EXEMPT_PYTHON = {
    "src/slowrun/backends/_tiny_fp8_kernels.py": (
        "Unmodified upstream CUDA/Triton source mirror; preserve its licensed bytes/hash. "
        "Review shape contracts in the maintained backends/fp8.py adapter."
    ),
}
SELECT = ("E225", "E226", "E227", "E228", "E231", "E241", "E242", "E251", "E701", "E702", "E703")
FENCE = re.compile(
    r"^```(?:python|py|python3|pycon)\s*\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL
)


def sha(value):
    return hashlib.sha256(value).hexdigest()


def ast_identity(source):
    return sha(ast.dump(ast.parse(source), include_attributes=False).encode("utf-8"))


def python_files():
    return sorted(path for root in PYTHON_ROOTS for path in (ROOT / root).rglob("*.py"))


def snippets():
    for path in sorted([ROOT / "README.md", *(ROOT / "docs").rglob("*.md")]):
        text = path.read_text(encoding="utf-8")
        for index, match in enumerate(FENCE.finditer(text), 1):
            yield {
                "path": path,
                "index": index,
                "line": text.count("\n", 0, match.start()) + 1,
                "start": match.start(1),
                "end": match.end(1),
                "source": match.group(1),
                "exempt": "docs/validation/" in path.relative_to(ROOT).as_posix(),
            }


def requirements():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return [
        entry for entry in project["dependency-groups"]["dev"]
        if entry.split("==")[0] in ("yapf", "pycodestyle")
    ]


def formatted(source):
    from yapf.yapflib.yapf_api import FormatCode

    original_ast = ast_identity(source)
    result = source
    # Some long expressions settle on a second pass. Require stable output before writing.
    for _ in range(5):
        candidate, _ = FormatCode(result, style_config=str(ROOT / "pyproject.toml"))
        if original_ast != ast_identity(candidate):
            raise ValueError("Formatter changed the Python AST; review separately before writing")
        if candidate == result:
            return candidate
        result = candidate
    raise ValueError("Formatter did not stabilize in five passes; review before writing")


def selected_paths(arguments):
    if not arguments:
        return None
    available = {path.resolve() for path in python_files()}
    available |= {item["path"].resolve() for item in snippets() if not item["exempt"]}
    result = set()
    for value in arguments:
        path = (ROOT / value).resolve()
        children = set(path.rglob("*.py")) if path.is_dir() else {path}
        if not children <= available:
            raise ValueError(f"Path is outside maintained formatting scope: {value}")
        result.update(children)
    return result


def process(*, write=False, paths=None):
    import pycodestyle

    audit_path = ROOT / "docs/validation/foundation/code_readability/audit.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        for entry in audit["python"]:
            if entry["path"] in EXEMPT_PYTHON:
                if sha((ROOT / entry["path"]).read_bytes()) != entry["baseline_sha256"]:
                    raise ValueError(f"Immutable source mirror changed: {entry['path']}")

    failures = []
    checked = changed = 0
    guide = pycodestyle.StyleGuide(quiet=True, select=SELECT)
    guide.init_report()
    for path in python_files():
        name = path.relative_to(ROOT).as_posix()
        if name in EXEMPT_PYTHON or paths is not None and path not in paths:
            continue
        source = path.read_text(encoding="utf-8")
        result = formatted(source)
        checked += 1
        if source != result:
            changed += 1
            if write:
                path.write_text(result, encoding="utf-8", newline="\n")
            else:
                failures.append(name)
        guide.input_file(str(path), lines=(result if write else source).splitlines(keepends=True))

    grouped = {}
    for item in snippets():
        if not item["exempt"] and (paths is None or item["path"] in paths):
            grouped.setdefault(item["path"], []).append(item)
    for path, items in grouped.items():
        text = path.read_text(encoding="utf-8")
        for item in reversed(items):
            result = formatted(item["source"])
            checked += 1
            if result != item["source"]:
                changed += 1
                if not write:
                    failures.append(f"{path.relative_to(ROOT).as_posix()}#python-{item['index']}")
            guide.input_file(
                str(path) + f"#python-{item['index']}",
                lines=(result if write else item["source"]).splitlines(keepends=True)
            )
            text = text[:item["start"]] + result + text[item["end"]:]
        if write:
            path.write_text(text, encoding="utf-8", newline="\n")

    print(
        json.dumps(
            dict(
                checked=checked,
                changed=changed,
                format_failures=failures,
                targeted_lint_errors=guide.options.report.total_errors
            )
        )
    )
    return bool(failures or guide.options.report.total_errors)


def compare_asts(base):
    root_names = subprocess.check_output(
        ["git", "ls-tree", "--name-only", base], cwd=ROOT, text=True
    ).splitlines()
    roots = [name for name in PYTHON_ROOTS if name.split("/")[0] in root_names]
    archive = subprocess.check_output(["git", "archive", base, "--", *roots], cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(archive)) as saved:
        originals = {
            member.name: saved.extractfile(member).read().decode("utf-8")
            for member in saved.getmembers() if member.isfile() and member.name.endswith(".py")
        }

    compared = []
    for path in python_files():
        name = path.relative_to(ROOT).as_posix()
        if name not in originals:
            continue  # New tooling has no pre-cleanup implementation to compare.
        original = originals[name]
        if ast_identity(original) != ast_identity(path.read_text(encoding="utf-8")):
            raise ValueError(f"AST changed relative to {base}: {name}")
        compared.append(name)
    print(json.dumps(dict(ast_equal=True, base=base, files=len(compared))))


def inventory(base, output):
    files = []
    for path in python_files():
        name = path.relative_to(ROOT).as_posix()
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        functions = [
            node for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        tensor_functions = []
        for function in functions:
            owners = sorted(
                (
                    node for node in ast.walk(tree)
                    if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                    and node.lineno < function.lineno and node.end_lineno >= function.end_lineno
                ),
                key=lambda node: node.lineno,
            )
            qualified_name = ".".join([node.name for node in owners] + [function.name])
            operations = sorted(
                {
                    node.attr
                    for node in ast.walk(function)
                    if isinstance(node, ast.Attribute) and node.attr in {
                        "reshape", "view", "view_as", "flatten", "transpose", "permute", "einsum",
                        "sum", "mean", "unsqueeze", "squeeze", "expand", "gather", "scatter",
                        "reduce_scatter_tensor", "all_gather_into_tensor", "masked_fill",
                        "masked_fill_", "repeat_interleave", "mT", "T"
                    }
                }
            )
            if operations:
                tensor_functions.append(
                    dict(
                        name=qualified_name,
                        line=function.lineno,
                        operations=operations,
                        reviewed=False
                    )
                )
        files.append(
            dict(
                path=name,
                baseline_revision=base,
                baseline_sha256=sha(path.read_bytes()),
                baseline_ast_sha256=ast_identity(source),
                lines=len(source.splitlines()),
                status="exempt" if name in EXEMPT_PYTHON else "pending",
                exemption=EXEMPT_PYTHON.get(name),
                function_count=len(functions),
                tensor_functions=tensor_functions
            )
        )
    blocks = [
        dict(
            path=item["path"].relative_to(ROOT).as_posix(),
            block=item["index"],
            baseline_line=item["line"],
            baseline_ast_sha256=ast_identity(item["source"]),
            status="exempt" if item["exempt"] else "pending",
            exemption="Historical measured/source excerpt: preserve the frozen evidence and pinned literal code."
            if item["exempt"] else None
        ) for item in snippets()
    ]
    result = dict(
        schema_version=1,
        baseline_revision=base,
        python=files,
        documentation_snippets=blocks,
        excluded_roots={
            "scripts/":
            "Immutable upstream snapshots, licenses and provenance; not maintained formatter targets.",
            "notebooks/": "Notebook JSON/output not audited in this Python/Markdown cleanup.",
            "docs/validation/":
            "Historical evidence; existing frozen records and literal excerpts stay unchanged.",
            "runs/": "Ignored generated/local artifacts, not maintained code."
        }
    )
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(dict(python_files=len(files), snippets=len(blocks), output=output)))


def demonstrate():
    import pycodestyle

    source = "def update(x,y):\n    value=x**2+y@y; x=x+1\n    if x>0: return value\n    return -1\n"
    result = formatted(source)
    before = pycodestyle.StyleGuide(quiet=True, select=SELECT)
    before.init_report()
    before.input_file("deliberately_compact.py", lines=source.splitlines(keepends=True))
    after = pycodestyle.StyleGuide(quiet=True, select=SELECT)
    after.init_report()
    after.input_file("formatted.py", lines=result.splitlines(keepends=True))
    print(
        json.dumps(
            dict(
                malformed_lint_errors=before.options.report.total_errors,
                formatted_lint_errors=after.options.report.total_errors,
                power_spaces="x ** 2" in result,
                ast_equal=ast_identity(source) == ast_identity(result),
                formatted=result
            )
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("check", "format", "ast", "inventory", "demonstrate", "requirements")
    )
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--base", default="HEAD")
    parser.add_argument(
        "--output", default="docs/validation/foundation/code_readability/audit.json"
    )
    args = parser.parse_args()
    if args.action == "requirements":
        print("\n".join(requirements()))
        return
    for pin in requirements():
        name, version = pin.split("==")
        if importlib.metadata.version(name) != version:
            raise SystemExit(f"Install the pinned development requirement {pin}")
    if args.action in ("check", "format"):
        raise SystemExit(process(write=args.action == "format", paths=selected_paths(args.paths)))
    if args.action == "ast":
        compare_asts(args.base)
    if args.action == "inventory":
        inventory(args.base, args.output)
    if args.action == "demonstrate":
        demonstrate()


if __name__ == "__main__":
    main()
