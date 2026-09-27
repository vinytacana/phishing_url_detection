"""Teste de robustez: treino e teste sem domínios compartilhados."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

OUT = Path("resultados")
df = pd.read_csv(
    "data/PhiUSIIL_Phishing_URL_Dataset.csv", encoding="utf-8-sig"
)
numericas = (
    df.drop(columns="label").select_dtypes(include="number").columns.tolist()
)
X = df[numericas]
y = df["label"]

separador = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
idx_treino, idx_teste = next(separador.split(X, y, groups=df["Domain"]))
X_treino, X_teste = X.iloc[idx_treino], X.iloc[idx_teste]
y_treino, y_teste = y.iloc[idx_treino], y.iloc[idx_teste]

mi = mutual_info_classif(X_treino, y_treino, random_state=42)
ranking = (
    pd.DataFrame({"atributo": X.columns, "mutual_information": mi})
    .sort_values("mutual_information", ascending=False)
    .reset_index(drop=True)
)
top5 = ranking.head(5)["atributo"].tolist()
ranking.to_csv(OUT / "ranking_mi_separacao_dominio.csv", index=False)

modelos = {
    "Regressão Logística": Pipeline(
        [
            ("escala", StandardScaler()),
            ("modelo", LogisticRegression(max_iter=2000, random_state=42)),
        ]
    ),
    "Árvore de Decisão": DecisionTreeClassifier(
        random_state=42, min_samples_leaf=2
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, random_state=42, n_jobs=-1, min_samples_leaf=2
    ),
}

linhas = []
for nome, modelo in modelos.items():
    modelo.fit(X_treino[top5], y_treino)
    pred = modelo.predict(X_teste[top5])
    indice_zero = int(np.flatnonzero(modelo.classes_ == 0)[0])
    prob = modelo.predict_proba(X_teste[top5])[:, indice_zero]
    matriz = confusion_matrix(y_teste, pred, labels=[0, 1])
    linhas.append(
        {
            "modelo": nome,
            "acuracia": accuracy_score(y_teste, pred),
            "precisao_phishing": precision_score(
                y_teste, pred, pos_label=0
            ),
            "recall_phishing": recall_score(y_teste, pred, pos_label=0),
            "f1_phishing": f1_score(y_teste, pred, pos_label=0),
            "roc_auc_phishing": roc_auc_score(
                (y_teste == 0).astype(int), prob
            ),
            "phishing_correto": int(matriz[0, 0]),
            "phishing_perdido": int(matriz[0, 1]),
            "legitimo_bloqueado": int(matriz[1, 0]),
            "legitimo_correto": int(matriz[1, 1]),
        }
    )

resultados = (
    pd.DataFrame(linhas).set_index("modelo")
    .sort_values("f1_phishing", ascending=False)
)
resultados.to_csv(OUT / "resultados_teste_por_dominio.csv")

auditoria = pd.DataFrame(
    {
        "indicador": [
            "registros_treino",
            "registros_teste",
            "phishing_treino",
            "phishing_teste",
            "legitimo_treino",
            "legitimo_teste",
            "dominios_compartilhados",
            "urls_compartilhadas",
        ],
        "valor": [
            len(idx_treino),
            len(idx_teste),
            int((y_treino == 0).sum()),
            int((y_teste == 0).sum()),
            int((y_treino == 1).sum()),
            int((y_teste == 1).sum()),
            len(
                set(df.iloc[idx_treino]["Domain"])
                & set(df.iloc[idx_teste]["Domain"])
            ),
            len(
                set(df.iloc[idx_treino]["URL"])
                & set(df.iloc[idx_teste]["URL"])
            ),
        ],
    }
)
auditoria.to_csv(OUT / "auditoria_separacao_dominio.csv", index=False)

print("TOP 5 NA SEPARAÇÃO POR DOMÍNIO")
print(ranking.head(5).to_string(index=False))
print("\nAUDITORIA")
print(auditoria.to_string(index=False))
print("\nRESULTADOS")
print(resultados.to_string())
