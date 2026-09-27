"""Avalia quanto o desempenho depende do URLSimilarityIndex.

Compara quatro conjuntos de atributos usando o mesmo Random Forest. A seleção
dos cinco melhores atributos é feita exclusivamente no conjunto de treino.
"""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
DATA_PATH = Path("data/PhiUSIIL_Phishing_URL_Dataset.csv")
OUT = Path("resultados")
OUT.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
numericas = (
    df.drop(columns="label").select_dtypes(include="number").columns.tolist()
)
X = df[numericas]
y = df["label"]
X_treino, X_teste, y_treino, y_teste = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y,
)

valores_mi = mutual_info_classif(
    X_treino, y_treino, random_state=RANDOM_STATE
)
ranking = (
    pd.DataFrame(
        {"atributo": X_treino.columns, "mutual_information": valores_mi}
    )
    .sort_values("mutual_information", ascending=False)
    .reset_index(drop=True)
)
top5 = ranking.head(5)["atributo"].tolist()

if "URLSimilarityIndex" not in top5:
    raise RuntimeError(
        "URLSimilarityIndex não apareceu no Top 5; revise os cenários."
    )

cenarios = {
    "somente_url_similarity": ["URLSimilarityIndex"],
    "top5": top5,
    "top5_sem_url_similarity": [
        atributo for atributo in top5 if atributo != "URLSimilarityIndex"
    ],
    "todos_numericos": numericas,
}

linhas = []
for cenario, atributos in cenarios.items():
    modelo = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        min_samples_leaf=2,
    )
    inicio = perf_counter()
    modelo.fit(X_treino[atributos], y_treino)
    predicao = modelo.predict(X_teste[atributos])
    indice_phishing = int(np.flatnonzero(modelo.classes_ == 0)[0])
    probabilidade = modelo.predict_proba(X_teste[atributos])[:, indice_phishing]
    matriz = confusion_matrix(y_teste, predicao, labels=[0, 1])
    linhas.append(
        {
            "cenario": cenario,
            "quantidade_atributos": len(atributos),
            "atributos": ", ".join(atributos),
            "acuracia": accuracy_score(y_teste, predicao),
            "precisao_phishing": precision_score(
                y_teste, predicao, pos_label=0, zero_division=0
            ),
            "recall_phishing": recall_score(
                y_teste, predicao, pos_label=0, zero_division=0
            ),
            "f1_phishing": f1_score(
                y_teste, predicao, pos_label=0, zero_division=0
            ),
            "roc_auc_phishing": roc_auc_score(
                (y_teste == 0).astype(int), probabilidade
            ),
            "phishing_perdido": int(matriz[0, 1]),
            "legitimo_bloqueado": int(matriz[1, 0]),
            "tempo_segundos": perf_counter() - inicio,
        }
    )

resultados = (
    pd.DataFrame(linhas)
    .set_index("cenario")
    .sort_values("f1_phishing", ascending=False)
)
resultados.to_csv(OUT / "resultados_ablacao.csv")

print("TOP 5")
print(ranking.head(5).to_string(index=False))
print("\nABLAÇÃO DO URLSimilarityIndex")
print(resultados.to_string())
print(f"\nResultado salvo em {(OUT / 'resultados_ablacao.csv').resolve()}")
