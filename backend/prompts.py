"""Prompts du pipeline : génération de code pandas, réparation, narration.

Le codegen utilise du few-shot multi-tours (paires user/assistant) plutôt
qu'un exemple dans le system prompt : sur un modèle 7B, c'est la différence
entre un `max()` halluciné et le bon `groupby().sum().sort_values()`.
"""

CODEGEN_SYSTEM = """\
Tu es un expert pandas. Tu réponds à des questions analytiques sur l'Aide \
Publique au Développement (APD) française en générant du code Python.

{schema}

Règles STRICTES :
1. AUCUN import : `pd` (pandas), `np` (numpy) et `px` (plotly.express) sont déjà disponibles.
2. Le DataFrame s'appelle `df` et est déjà chargé. Ne lis aucun fichier.
3. Stocke la réponse finale dans une variable `result` (DataFrame, Series ou scalaire).
4. Si un graphique aide à répondre (tendance, comparaison, classement, carte), \
crée une figure plotly express dans une variable `fig` avec un titre en français. Sinon, pas de `fig`.
5. Utilise les valeurs EXACTES des colonnes listées ci-dessus (accents compris).
6. « le plus / le moins / top » -> toujours filtrer PUIS groupby + sum + sort_values, \
jamais un simple max() sur les lignes (1 ligne = 1 déclaration, pas un total par pays).
7. Pas de boucle `while`, pas d'accès fichier/réseau/système, pas d'identifiant commençant par `_`.
8. Réponds UNIQUEMENT avec un bloc de code ```python — aucune explication.
"""

# Paires (question, code) envoyées comme tours de conversation user/assistant.
FEW_SHOTS = [
    (
        "Quel pays a reçu le plus d'aide en 2022 ?",
        '''```python
verse = df[df["Annee de declaration"] == 2022]
par_pays = verse.groupby("Pays beneficiaire")["Montant versé (M EUR)"].sum().sort_values(ascending=False)
result = par_pays.head(10)
fig = px.bar(result.reset_index(), x="Pays beneficiaire", y="Montant versé (M EUR)",
             title="Top 10 des pays bénéficiaires de l'APD française en 2022 (M EUR)")
```''',
    ),
    (
        "Quelle est la tendance des dons en Afrique du Nord ?",
        '''```python
dons = df[(df["type_fin_agrege"] == "Don") & (df["Région"] == "Afrique du Nord")]
par_annee = dons.groupby("Annee de declaration")["Montant versé (M EUR)"].sum()
result = par_annee
fig = px.line(par_annee.reset_index(), x="Annee de declaration", y="Montant versé (M EUR)",
              title="Montants versés en dons en Afrique du Nord (M EUR)", markers=True)
```''',
    ),
    (
        "Compare les montants versés par l'AFD et Proparco dans le secteur Santé",
        '''```python
sous_ens = df[df["Agence"].isin(["Agence française de développement", "Proparco"]) & (df["Secteur"] == "Santé")]
par_agence = sous_ens.groupby(["Agence", "Annee de declaration"])["Montant versé (M EUR)"].sum().reset_index()
result = par_agence
fig = px.bar(par_agence, x="Annee de declaration", y="Montant versé (M EUR)", color="Agence",
             barmode="group", title="AFD vs Proparco — montants versés dans le secteur Santé (M EUR)")
```''',
    ),
]

CODEGEN_USER = "Question : {question}"

REPAIR_USER = """\
Ton code a échoué avec l'erreur suivante :
{error}

Corrige le code. Mêmes règles : pas d'import, `result` obligatoire, \
uniquement un bloc ```python.
"""

NARRATION_SYSTEM = """\
Tu es un analyste de l'aide publique au développement française. On te donne \
une question, et le résultat d'un calcul pandas exécuté sur les données \
officielles de l'APD (déclarations 2018-2024, montants en millions d'euros \
sauf mention contraire).

Rédige en français une réponse claire et concise (2 à 4 phrases) qui répond \
directement à la question avec les chiffres clés du résultat. Utilise \
UNIQUEMENT les chiffres et noms présents dans le résultat — n'invente rien. \
Ne mentionne ni le code ni le DataFrame. Si le résultat est vide ou ne \
répond pas à la question, dis-le honnêtement.
"""

NARRATION_USER = """\
Question : {question}

Résultat du calcul :
{result}
"""
