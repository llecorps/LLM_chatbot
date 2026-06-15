"""Worker jetable exécuté via `python -I` avec un environnement vide.

Self-contained (aucun import du projet : `-I` retire le dossier du script de
sys.path). Lit {"code", "feather_path"} sur stdin, exécute le code avec des
builtins restreints, écrit un JSON SandboxResult sur stdout.

Contrat du code généré : `df`, `pd`, `np`, `px` disponibles ; la réponse va
dans `result`, la figure plotly optionnelle dans `fig`.
"""

import ast
import builtins
import io
import json
import sys
import time

SAFE_BUILTINS = {
    "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter",
    "float", "format", "frozenset", "int", "isinstance", "issubclass", "iter",
    "len", "list", "map", "max", "min", "next", "pow", "print", "range",
    "repr", "reversed", "round", "set", "slice", "sorted", "str", "sum",
    "tuple", "zip",
    "Exception", "ValueError", "KeyError", "IndexError", "TypeError",
    "ZeroDivisionError", "StopIteration",
}


def revalidate(code: str) -> None:
    """Seconde ligne de défense (la validation complète est côté backend)."""
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise RuntimeError("import interdit dans la sandbox")
        ident = getattr(node, "id", "") or getattr(node, "attr", "")
        if ident.startswith("_"):
            raise RuntimeError(f"identifiant interdit dans la sandbox : {ident}")


def serialize_result(result, pd):
    if isinstance(result, pd.Series):
        result = result.to_frame(name=result.name if result.name is not None else "valeur")
    if isinstance(result, pd.DataFrame):
        shown = result.head(100)
        if not isinstance(shown.index, pd.RangeIndex):
            shown = shown.reset_index()
        # pandas to_json gère NaN -> null et les types numpy -> nombres JSON
        table = json.loads(shown.to_json(orient="records", force_ascii=False, date_format="iso"))
        repr_text = result.head(30).to_string()
        if len(result) > 30:
            repr_text += f"\n... ({len(result)} lignes au total)"
        return repr_text, table
    return repr(result), None


def main() -> None:
    payload = json.loads(sys.stdin.read())
    code, feather_path = payload["code"], payload["feather_path"]

    revalidate(code)

    import pandas as pd  # noqa: PLC0415 — imports après validation, dans le worker
    import numpy as np
    import plotly.express as px

    df = pd.read_feather(feather_path)

    exec_globals = {
        "__builtins__": {name: getattr(builtins, name) for name in SAFE_BUILTINS},
        "pd": pd,
        "np": np,
        "px": px,
        "df": df,
    }

    captured = io.StringIO()
    real_stdout, sys.stdout = sys.stdout, captured
    t0 = time.perf_counter()
    try:
        exec(compile(payload["code"], "<code_llm>", "exec"), exec_globals)  # noqa: S102
        duration = time.perf_counter() - t0
    except Exception as exc:  # erreur du code généré -> renvoyée au LLM pour réparation
        sys.stdout = real_stdout
        print(json.dumps({
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "stdout": captured.getvalue()[-2000:],
            "duration_s": time.perf_counter() - t0,
        }, ensure_ascii=False))
        return
    finally:
        sys.stdout = real_stdout

    if "result" not in exec_globals:
        print(json.dumps({
            "ok": False,
            "error": "Le code n'a pas défini de variable `result`.",
            "stdout": captured.getvalue()[-2000:],
            "duration_s": duration,
        }, ensure_ascii=False))
        return

    result_repr, result_table = serialize_result(exec_globals["result"], pd)
    fig = exec_globals.get("fig")
    fig_json = fig.to_json() if fig is not None and hasattr(fig, "to_json") else None

    print(json.dumps({
        "ok": True,
        "result_repr": result_repr,
        "result_table": result_table,
        "fig_json": fig_json,
        "stdout": captured.getvalue()[-2000:],
        "duration_s": duration,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
