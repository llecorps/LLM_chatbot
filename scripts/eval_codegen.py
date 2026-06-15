"""Évaluation du pipeline sur un golden set : compare des modèles entre eux.

Les vérités terrain sont calculées en pandas directement (pas par LLM), puis
on vérifie que le résultat produit par le pipeline les contient.

Usage :
    .venv/bin/python scripts/eval_codegen.py mistral:7b qwen2.5-coder:7b
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from backend import pipeline  # noqa: E402
from backend.config import settings  # noqa: E402
from backend.data import load_dataset  # noqa: E402


def build_golden_set(df: pd.DataFrame) -> list[dict]:
    par_pays_2023 = (
        df[df["Annee de declaration"] == 2023]
        .groupby("Pays beneficiaire")["Montant versé (M EUR)"].sum()
    )
    # 'Pays beneficiaire' contient des agrégats : on accepte le top brut
    # ('Multilatéral') comme le top des vrais pays.
    tops_pays_2023 = {
        par_pays_2023.idxmax(),
        par_pays_2023[~par_pays_2023.index.str.contains(
            "Multilatéral|régional|non spécifié")].idxmax(),
    }
    top_secteur_2021 = (
        df[df["Annee de declaration"] == 2021]
        .groupby("Secteur")["Engagements (K EUR)"].sum().idxmax()
    )
    nb_senegal_2024 = int(
        ((df["Pays beneficiaire"] == "Sénégal") & (df["Annee de declaration"] == 2024)).sum()
    )

    return [
        {
            "question": "Quel pays a reçu le plus d'aide en 2023 ?",
            "check": lambda r: any(p in r.result_repr for p in tops_pays_2023),
            "expect": f"contient un de {sorted(tops_pays_2023)!r}",
        },
        {
            "question": "Compare les engagements de l'AFD et du Ministère des "
                        "affaires étrangères sur le secteur éducation",
            "check": lambda r: "Agence française de développement" in r.result_repr
                               and "Ministère des affaires étrangères" in r.result_repr,
            "expect": "contient les deux agences",
        },
        {
            "question": "Quelle est la tendance des prêts en Afrique sub-saharienne depuis 2018 ?",
            "check": lambda r: sum(str(a) in r.result_repr for a in range(2018, 2025)) >= 4,
            "expect": "série temporelle avec au moins 4 années",
        },
        {
            "question": "Combien de déclarations concernent le Sénégal en 2024 ?",
            "check": lambda r: str(nb_senegal_2024) in r.result_repr,
            "expect": f"contient {nb_senegal_2024}",
        },
        {
            "question": "Quel secteur a reçu le plus d'engagements en 2021 ?",
            "check": lambda r: top_secteur_2021 in r.result_repr,
            "expect": f"contient {top_secteur_2021!r}",
        },
        {
            "question": "Répartition des montants versés par type de financement en 2023",
            "check": lambda r: "Don" in r.result_repr and "Prêt" in r.result_repr,
            "expect": "contient 'Don' et 'Prêt'",
        },
    ]


def evaluate(model: str, dataset, golden_set: list[dict]) -> dict:
    settings.llm_model = model
    passed = 0
    rows = []
    for case in golden_set:
        t0 = time.perf_counter()
        response = pipeline.ask(case["question"], dataset)
        elapsed = time.perf_counter() - t0
        ok = response.ok and case["check"](response)
        passed += ok
        rows.append((ok, elapsed, response.attempts, case))
        status = "✅" if ok else "❌"
        detail = "" if ok else f" (attendu : {case['expect']}; erreur : {response.error or 'mauvais résultat'})"
        print(f"  {status} [{elapsed:5.1f}s, {response.attempts} tent.] {case['question'][:70]}{detail}")
        if not ok and response.code:
            print(f"      code: {response.code.splitlines()[0][:100]}...")
    return {"model": model, "passed": passed, "total": len(golden_set)}


def main():
    models = sys.argv[1:] or [settings.llm_model]
    dataset = load_dataset()
    golden_set = build_golden_set(dataset.df)

    summaries = []
    for model in models:
        print(f"\n=== {model} ===")
        summaries.append(evaluate(model, dataset, golden_set))

    print("\n=== Récapitulatif ===")
    for s in summaries:
        print(f"  {s['model']:<25} {s['passed']}/{s['total']}")


if __name__ == "__main__":
    main()
