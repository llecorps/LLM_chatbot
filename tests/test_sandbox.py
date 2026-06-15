"""Tests de la sandbox : la politique de sécurité ET l'exécution réelle."""

import pandas as pd
import pytest

from backend.sandbox import SandboxValidationError, run, validate


# ---------- Validation statique (AST) ----------

LEGITIMATE = """\
verse = df[df["Annee de declaration"] == 2023]
par_pays = verse.groupby("Pays beneficiaire")["Montant versé (M EUR)"].sum()
result = par_pays.sort_values(ascending=False).head(10)
fig = px.bar(result.reset_index(), x="Pays beneficiaire", y="Montant versé (M EUR)", title="Top 10")
"""


def test_accepts_legitimate_analytics_code():
    validate(LEGITIMATE)  # ne lève pas


@pytest.mark.parametrize("code", [
    "import os\nresult = os.listdir('/')",
    "from subprocess import run\nresult = 1",
    "result = open('/etc/passwd').read()",
    "result = eval('1+1')",
    "result = exec('x=1')",
    "result = __import__('os')",
    "result = df.__class__",
    "result = (1).__class__.__mro__",
    "result = getattr(df, 'to_csv')",
    "df.to_csv('/tmp/exfil.csv')\nresult = 1",
    "result = pd.read_csv('/etc/passwd')",
    "result = df.to_pickle('/tmp/x.pkl')",
    "while True:\n    pass\nresult = 1",
    "result = globals()",
    "result = df.eval('1+1')",
    "fig = px.bar(df, x='Secteur')\nfig.write_html('/tmp/x.html')\nresult = 1",
    "f = lambda _x: _x\nresult = f(1)",
])
def test_rejects_dangerous_code(code):
    with pytest.raises(SandboxValidationError):
        validate(code)


def test_rejects_syntax_error():
    with pytest.raises(SandboxValidationError):
        validate("result = ((")


# ---------- Exécution dans le subprocess ----------

@pytest.fixture(scope="module")
def feather_path(tmp_path_factory):
    df = pd.DataFrame({
        "Annee de declaration": [2022, 2023, 2023],
        "Pays beneficiaire": ["Maroc", "Maroc", "Sénégal"],
        "Montant versé (M EUR)": [10.0, 20.0, 5.0],
    })
    path = tmp_path_factory.mktemp("data") / "mini.feather"
    df.to_feather(path)
    return path


def test_runs_groupby_and_returns_table(feather_path):
    code = (
        'result = df[df["Annee de declaration"] == 2023]'
        '.groupby("Pays beneficiaire")["Montant versé (M EUR)"].sum()'
    )
    out = run(code, feather_path, timeout=60)
    assert out.ok, out.error
    assert "Maroc" in out.result_repr
    assert {row["Montant versé (M EUR)"] for row in out.result_table} == {20.0, 5.0}


def test_returns_scalar_and_fig(feather_path):
    code = (
        'result = df["Montant versé (M EUR)"].sum()\n'
        'fig = px.bar(df, x="Pays beneficiaire", y="Montant versé (M EUR)", title="Test")'
    )
    out = run(code, feather_path, timeout=60)
    assert out.ok, out.error
    assert "35" in out.result_repr
    assert out.fig_json and '"bar"' in out.fig_json


def test_runtime_error_is_reported_not_raised(feather_path):
    out = run('result = df["Colonne inexistante"].sum()', feather_path, timeout=60)
    assert not out.ok
    assert "KeyError" in out.error


def test_missing_result_variable(feather_path):
    out = run("x = 1", feather_path, timeout=60)
    assert not out.ok
    assert "result" in out.error


def test_timeout_kills_subprocess(feather_path):
    out = run("result = sum(range(10**12))", feather_path, timeout=3)
    assert not out.ok
    assert "timeout" in out.error.lower()


def test_open_is_unreachable_even_if_validation_bypassed(feather_path):
    # Appel direct du runner sans la couche validate() : les builtins
    # restreints doivent bloquer quand même (défense en profondeur).
    import json
    import subprocess
    import sys

    from backend.sandbox import RUNNER_PATH

    payload = json.dumps({
        "code": "result = open('/etc/passwd').read()",
        "feather_path": str(feather_path),
    })
    proc = subprocess.run(
        [sys.executable, "-I", str(RUNNER_PATH)],
        input=payload, capture_output=True, text=True, timeout=60, env={},
    )
    out = json.loads(proc.stdout)
    assert not out["ok"]
    assert "open" in out["error"]
