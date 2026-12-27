"""AST-based static vulnerability scanner (stdlib only).

Detects in Python source:
  - SQL injection        (string formatting/concatenation inside execute())
  - OS command injection (shell=True subprocess calls, os.system)
  - eval/exec usage
  - Hardcoded secrets    (password/api_key/token/secret literals)
  - Weak hashes          (hashlib.md5 / hashlib.sha1)
  - Path traversal       (dynamic paths built from request-like data)

Usage:
    python3 scanner.py <file-or-dir> [<file-or-dir> ...] [--pretty]

Outputs structured JSON findings with line numbers and severity.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}

SQL_METHODS = {"execute", "executemany", "executescript"}
SUBPROCESS_FUNCS = {
    "run", "call", "check_call", "check_output", "Popen",
    "run_shell_command", "getoutput", "getstatusoutput",
}
HASH_ALIASES = {"md5": "md5", "sha1": "sha1"}
SECRET_NAME_RE = re.compile(
    r"(password|passwd|pwd|secret|api[_-]?key|apikey|token|credential|"
    r"private[_-]?key|access[_-]?key)",
    re.IGNORECASE,
)
PLACEHOLDER_RE = re.compile(r"^(x+|changeme|dummy|example|placeholder|redacted|\*+)$", re.IGNORECASE)
USER_INPUT_NAME_RE = re.compile(
    r"(request|params?|args|argv|input|user|form|query|payload|body|cookie|path|filename)",
    re.IGNORECASE,
)


class Finding:
    __slots__ = ("rule", "severity", "line", "col", "message")

    def __init__(self, rule, severity, line, col, message):
        self.rule = rule
        self.severity = severity
        self.line = line
        self.col = col
        self.message = message

    def to_dict(self):
        return {
            "rule": self.rule,
            "severity": self.severity,
            "line": self.line,
            "column": self.col,
            "message": self.message,
        }


def _is_constant_string(node):
    """True for plain string literals (no interpolation)."""
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _dotted_name(node):
    """Resolve an ast node to a dotted name like 'hashlib.md5' if possible."""
    parts = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


def _has_dynamic_part(node):
    """True if the expression interpolates a non-constant value into a string."""
    if isinstance(node, ast.JoinedStr):
        return any(isinstance(v, ast.FormattedValue) for v in node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)):
        left_const = _is_constant_string(node.left) or isinstance(node.left, ast.JoinedStr)
        right_const = _is_constant_string(node.right) or isinstance(node.right, ast.JoinedStr)
        # dynamic only when at least one side is NOT constant
        return not (left_const and right_const)
    if isinstance(node, ast.Call):
        # e.g. "SELECT ...".format(x), template % x via call-style helpers
        fname = _dotted_name(node.func) or ""
        if fname.endswith(".format") or fname == "format":
            return True
    return False


class Scanner(ast.NodeVisitor):
    def __init__(self, filename="<source>"):
        self.filename = filename
        self.findings: list[Finding] = []
        self.hash_aliases: dict[str, str] = {}      # local name -> md5/sha1
        self.subprocess_aliases: set[str] = set()   # names imported from subprocess

    # -- helpers ---------------------------------------------------------
    def add(self, rule, severity, node, message):
        self.findings.append(Finding(rule, severity, node.lineno, getattr(node, "col_offset", 0), message))

    # -- imports ---------------------------------------------------------
    def visit_ImportFrom(self, node):
        if node.module == "hashlib":
            for alias in node.names:
                if alias.name in HASH_ALIASES:
                    local = alias.asname or alias.name
                    self.hash_aliases[local] = HASH_ALIASES[alias.name]
        elif node.module == "subprocess":
            for alias in node.names:
                if alias.name in SUBPROCESS_FUNCS:
                    self.subprocess_aliases.add(alias.asname or alias.name)
        self.generic_visit(node)

    # -- calls -----------------------------------------------------------
    def visit_Call(self, node):
        dotted = _dotted_name(node.func)

        # eval / exec
        if dotted in ("eval", "exec"):
            self.add("eval_exec", "high", node, f"use of {dotted}() allows arbitrary code execution")

        # os.system
        if dotted == "os.system":
            self.add("command_injection", "critical", node, "os.system() invokes a shell; untrusted input enables command injection")

        # subprocess with shell=True (subprocess.run(...) or imported aliases)
        fname = node.func.attr if isinstance(node.func, ast.Attribute) else None
        base = _dotted_name(node.func.value) if isinstance(node.func, ast.Attribute) else ""
        is_subprocess = (fname in SUBPROCESS_FUNCS and (base == "subprocess" or base.endswith(".subprocess")))
        if not is_subprocess and isinstance(node.func, ast.Name):
            is_subprocess = node.id in self.subprocess_aliases
        if is_subprocess:
            for kw in node.keywords:
                if kw.arg == "shell" and _is_constant_string(kw.value) and kw.value.value is True:
                    self.add("command_injection", "critical", node,
                             f"shell-enabled subprocess call ({node.func.attr if fname else node.id}) runs commands through a shell; untrusted input enables command injection")

        # weak hashes: hashlib.md5 / hashlib.sha1, or names imported from hashlib
        if dotted:
            last = dotted.rsplit(".", 1)[-1]
            root = dotted.split(".", 1)[0]
            if last in HASH_ALIASES and (root == "hashlib" or last in self.hash_aliases):
                self.add("weak_hash", "medium", node,
                         f"{last}() is cryptographically broken; use hashlib.sha256/sha3 or hmac instead")

        # SQL injection via execute()
        if isinstance(node.func, ast.Attribute) and node.func.attr in SQL_METHODS:
            for arg in node.args:
                if _has_dynamic_part(arg):
                    self.add("sql_injection", "critical", node,
                             f"cursor.{node.func.attr}() builds SQL with string formatting/concatenation; use parameterized queries (? placeholders)")
                    break

        # path traversal via open()/send_file-like APIs
        if fname in ("open", "send_file", "send_from_directory") and node.args:
            first = node.args[0]
            if _has_dynamic_part(first) and _mentions_user_input(first):
                self.add("path_traversal", "high", node,
                         f"{fname}() opens a dynamically built path containing request-derived data; validate against an allowlist / use secure_filename")

        self.generic_visit(node)

    # -- assignments ------------------------------------------------------
    def visit_Assign(self, node):
        value = node.value
        if _is_constant_string(value) and value.value and not PLACEHOLDER_RE.match(value.value.strip()):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(SECRET_NAME_RE.search(n) for n in names):
                self.add("hardcoded_secret", "high", node,
                         f"hardcoded secret assigned to {', '.join(names)}; load from environment or a secrets manager")
        self.generic_visit(node)

    def visit_Dict(self, node):
        for key, val in zip(node.keys, node.values):
            if (_is_constant_string(key) and SECRET_NAME_RE.search(key.value)
                    and _is_constant_string(val) and val.value
                    and not PLACEHOLDER_RE.match(val.value.strip())):
                self.add("hardcoded_secret", "high", node,
                         f"hardcoded secret under key '{key.value}'; load from environment or a secrets manager")
        self.generic_visit(node)


def _mentions_user_input(node):
    """Does the expression reference request-like identifiers?"""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and USER_INPUT_NAME_RE.search(sub.id):
            return True
    return False


def scan_source(source: str, filename: str = "<source>") -> dict:
    tree = ast.parse(source)
    scanner = Scanner(filename)
    scanner.visit(tree)
    findings = sorted((f.to_dict() for f in scanner.findings),
                      key=lambda d: (SEVERITY_ORDER.get(d["severity"], 9), d["line"]))
    by_severity = {}
    for f in findings:
        by_severity[f["severity"]] = by_severity.get(f["severity"], 0) + 1
    return {
        "file": filename,
        "findings": findings,
        "summary": {"total": len(findings), "by_severity": by_severity},
    }


def scan_file(path: Path) -> dict:
    source = path.read_text(encoding="utf-8", errors="replace")
    try:
        return scan_source(source, str(path))
    except SyntaxError as exc:
        return {"file": str(path), "error": f"syntax error: {exc}", "findings": [],
                "summary": {"total": 0, "by_severity": {}}}


def iter_python_files(paths):
    for p in paths:
        path = Path(p)
        if path.is_dir():
            yield from sorted(path.rglob("*.py"))
        elif path.exists():
            yield path


def main(argv=None):
    parser = argparse.ArgumentParser(description="AST-based static vulnerability scanner")
    parser.add_argument("paths", nargs="+", help="files or directories to scan")
    parser.add_argument("--pretty", action="store_true", help="indent JSON output")
    args = parser.parse_args(argv)

    results = [scan_file(p) for p in iter_python_files(args.paths)]
    payload = {"results": results}
    print(json.dumps(payload, indent=2 if args.pretty else None))
    return 1 if any(r["findings"] for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
