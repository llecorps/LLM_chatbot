"""Exécution sécurisée du code pandas généré par le LLM.

Défense en profondeur, trois couches :
1. Validation AST statique (ici) : imports interdits, dunders interdits,
   builtins dangereux interdits, méthodes d'I/O pandas interdites.
2. Exécution dans un subprocess jetable (`sandbox_runner.py`) lancé avec
   `python -I` (isolé), environnement vidé, builtins restreints à une
   whitelist — puis re-validation AST côté runner.
3. Timeout dur : le subprocess est tué au-delà de `sandbox_timeout`.

Le code généré ne voit que `df` (copie rechargée depuis le cache feather),
`pd`, `np` et `px`. Il doit produire une variable `result` et,
optionnellement, une figure plotly `fig`.
"""

import ast
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

RUNNER_PATH = Path(__file__).resolve().parent / "sandbox_runner.py"

FORBIDDEN_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.While,  # le timeout couvre le reste, mais autant couper court
    ast.Global,
    ast.Nonlocal,
    ast.ClassDef,
    ast.AsyncFunctionDef,
    ast.Await,
)

FORBIDDEN_NAMES = {
    "open", "eval", "exec", "compile", "input", "breakpoint", "exit", "quit",
    "globals", "locals", "vars", "dir", "getattr", "setattr", "delattr",
    "type", "super", "object", "memoryview", "bytearray", "help", "id",
    "__import__", "__builtins__",
}

# Méthodes pandas/objet qui touchent au système de fichiers, au réseau ou
# permettent une évasion via du code arbitraire.
FORBIDDEN_ATTRIBUTES = {
    "to_csv", "to_excel", "to_parquet", "to_pickle", "to_sql", "to_hdf",
    "to_feather", "to_stata", "to_clipboard", "to_json", "to_html", "to_latex",
    "read_csv", "read_excel", "read_parquet", "read_pickle", "read_sql",
    "read_json", "read_html", "read_table", "read_clipboard", "read_feather",
    "eval", "query",  # pd.eval / df.query acceptent des expressions arbitraires
    "pipe", "attrs",
    "write_image", "write_html", "write_json",  # plotly I/O
}


class SandboxValidationError(Exception):
    """Le code généré viole une règle de sécurité — rejeté avant exécution."""


def validate(code: str) -> None:
    """Lève SandboxValidationError si le code enfreint la politique."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise SandboxValidationError(f"Syntaxe Python invalide : {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, FORBIDDEN_NODES):
            raise SandboxValidationError(
                f"Construction interdite : {type(node).__name__} (ligne {node.lineno})"
            )
        if isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES:
                raise SandboxValidationError(f"Nom interdit : {node.id}")
            if node.id.startswith("_"):
                raise SandboxValidationError(f"Identifiant préfixé '_' interdit : {node.id}")
        if isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRIBUTES:
                raise SandboxValidationError(f"Attribut interdit : .{node.attr}")
            if node.attr.startswith("_"):
                raise SandboxValidationError(f"Attribut préfixé '_' interdit : .{node.attr}")
        if isinstance(node, (ast.FunctionDef, ast.Lambda)):
            args = node.args
            for arg in args.args + args.kwonlyargs + args.posonlyargs:
                if arg.arg.startswith("_"):
                    raise SandboxValidationError(f"Argument préfixé '_' interdit : {arg.arg}")


@dataclass
class SandboxResult:
    ok: bool
    result_repr: str = ""
    result_table: list[dict] | None = None  # head(100) si result est un DataFrame
    fig_json: str | None = None
    error: str = ""
    stdout: str = ""
    duration_s: float = 0.0
    extra: dict = field(default_factory=dict)


def run(code: str, feather_path: Path, timeout: float = 30.0) -> SandboxResult:
    """Valide puis exécute `code` dans un subprocess isolé."""
    try:
        validate(code)
    except SandboxValidationError as exc:
        return SandboxResult(ok=False, error=f"Validation refusée : {exc}")

    payload = json.dumps({"code": code, "feather_path": str(feather_path)})
    try:
        proc = subprocess.run(
            [sys.executable, "-I", str(RUNNER_PATH)],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout,
            env={},  # aucun secret, aucun PATH hérité
        )
    except subprocess.TimeoutExpired:
        return SandboxResult(ok=False, error=f"Exécution interrompue après {timeout:.0f}s (timeout)")

    if proc.returncode != 0:
        return SandboxResult(ok=False, error=proc.stderr.strip()[-2000:] or "Échec du subprocess")

    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return SandboxResult(ok=False, error=f"Sortie runner illisible : {proc.stdout[:500]}")

    return SandboxResult(**out)
