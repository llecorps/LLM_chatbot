"""Chargement du CSV APD et construction du schéma injecté dans le prompt.

Le DataFrame est aussi mis en cache au format feather : le subprocess sandbox
le recharge en ~100 ms au lieu de re-parser 34 Mo de CSV à chaque question.
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from backend.config import settings

# Colonnes catégorielles dont on liste les valeurs exactes dans le prompt :
# un modèle 7B ne devine pas "Agence française de développement" tout seul.
ENUM_MAX_VALUES = 30


@dataclass
class Dataset:
    df: pd.DataFrame
    schema_text: str
    feather_path: Path


def _schema_text(df: pd.DataFrame) -> str:
    lines = [
        "Le DataFrame `df` contient les déclarations d'Aide Publique au Développement "
        f"de la France ({df['Annee de declaration'].min()}-{df['Annee de declaration'].max()}), "
        f"{len(df)} lignes (1 ligne = 1 déclaration de projet/versement).",
        "",
        "Colonnes :",
    ]
    for col in df.columns:
        s = df[col]
        if s.dtype == object or str(s.dtype) == "str":
            nunique = s.nunique()
            if nunique <= ENUM_MAX_VALUES:
                values = ", ".join(repr(v) for v in sorted(s.dropna().unique()))
                lines.append(f"- {col!r} (str, {nunique} valeurs) : {values}")
            else:
                sample = ", ".join(repr(v) for v in s.dropna().unique()[:5])
                lines.append(f"- {col!r} (str, {nunique} valeurs, ex. {sample}, ...)")
        else:
            lines.append(f"- {col!r} ({s.dtype}, min={s.min():g}, max={s.max():g})")

    pays = ", ".join(repr(v) for v in sorted(df["Pays beneficiaire"].dropna().unique()))
    lines += [
        "",
        f"Valeurs exactes de 'Pays beneficiaire' : {pays}",
        "",
        "Notes importantes :",
        "- Le montant principal est 'Montant versé (M EUR)' en MILLIONS d'euros.",
        "- 'Engagements (K EUR)' est en MILLIERS d'euros.",
        "- L'AFD = 'Agence française de développement' ; le MEAE = 'Ministère des affaires étrangères' (colonne 'Agence').",
        "- L'année est 'Annee de declaration' (int).",
        "- Pour les prêts/dons, utiliser 'type_fin_agrege' ('Don', 'Prêt', 'Autre') ou 'Type de financement'.",
        "- Pour une carte choroplèthe : px.choropleth(..., locations='Codes ISO', locationmode='ISO-3').",
        "- 'Pays beneficiaire' contient aussi des agrégats ('Multilatéral', valeurs en ', régional', "
        "'Pays en développement, non spécifié') : les exclure quand la question porte sur de vrais pays.",
    ]
    return "\n".join(lines)


def load_dataset(csv_path: Path | None = None) -> Dataset:
    csv_path = csv_path or settings.data_path
    df = pd.read_csv(csv_path)

    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    feather_path = settings.cache_dir / "apd.feather"
    if not feather_path.exists() or feather_path.stat().st_mtime < csv_path.stat().st_mtime:
        df.to_feather(feather_path)

    return Dataset(df=df, schema_text=_schema_text(df), feather_path=feather_path)
