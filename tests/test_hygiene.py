import ast
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_single_markdown_file():
    mds = []
    for root, dirs, files in os.walk(REPO_ROOT):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for fn in files:
            if fn.endswith(".md"):
                mds.append(os.path.relpath(os.path.join(root, fn), REPO_ROOT))
    assert mds == ["README.md"], f"Expected only root README.md, found: {mds}"


def test_no_python_docstrings_or_personal_paths():
    bad_prefixes = ("/" + "Users/", "/" + "home/")
    for folder in ("sippi", "scripts", "tests"):
        base = os.path.join(REPO_ROOT, folder)
        for root, _, files in os.walk(base):
            for fn in files:
                if not fn.endswith(".py"):
                    continue
                path = os.path.join(root, fn)
                src = open(path, "r", encoding="utf-8").read()
                for pref in bad_prefixes:
                    assert pref not in src, f"Hardcoded path in {path}"
                tree = ast.parse(src, filename=path)
                for node in ast.walk(tree):
                    if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                        assert ast.get_docstring(node) is None, f"Docstring found in {path}"
