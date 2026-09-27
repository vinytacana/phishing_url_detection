"""Experimento reproduzível de detecção de phishing com o PhiUSIIL.

A seleção dos atributos usa somente o treino. Nas métricas, phishing
(label 0) é a classe positiva. Os artefatos são gravados em resultados/.
"""

# %% Importações e configuração
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
)
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
DATA_PATH = Path("data/PhiUSIIL_Phishing_URL_Dataset.csv")
OUT = Path("resultados")
OUT.mkdir(exist_ok=True)


def metricas(y_real, y_predito, prob_phishing):
    """Métricas cuja classe positiva é phishing (label 0)."""
    return {
        "acuracia": accuracy_score(y_real, y_predito),
        "precisao_phishing": precision_score(
            y_real, y_predito, pos_label=0, zero_division=0
        ),
        "recall_phishing": recall_score(
            y_real, y_predito, pos_label=0, zero_division=0
        ),
        "f1_phishing": f1_score(
            y_real, y_predito, pos_label=0, zero_division=0
        ),
        "roc_auc_phishing": roc_auc_score(
            (y_real == 0).astype(int), prob_phishing
        ),
    }


def prob_phishing(modelo, X):
    indice = int(np.flatnonzero(modelo.classes_ == 0)[0])
    return modelo.predict_proba(X)[:, indice]


def nome_arquivo(nome):
    return (
        nome.lower()
        .replace(" ", "_")
        .replace("ã", "a")
        .replace("á", "a")
        .replace("ó", "o")
    )


# %% 1. Diagnóstico
df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
if "label" not in df.columns:
    raise KeyError("A coluna alvo 'label' não foi encontrada.")
if not set(df["label"].unique()).issubset({0, 1}):
    raise ValueError("label deve conter apenas 0 (phishing) e 1 (legítimo).")

textuais = df.drop(columns="label").select_dtypes(exclude="number").columns.tolist()
numericas = df.drop(columns="label").select_dtypes(include="number").columns.tolist()
diagnostico = pd.DataFrame(
    {
        "indicador": [
            "registros", "colunas_totais", "preditores_numericos",
            "preditores_textuais", "valores_ausentes", "duplicados"
        ],
        "valor": [
            len(df), df.shape[1], len(numericas), len(textuais),
            int(df.isna().sum().sum()), int(df.duplicated().sum())
        ],
    }
)
diagnostico.to_csv(OUT / "diagnostico_dataset.csv", index=False)

distribuicao = (
    df["label"].value_counts().sort_index().rename_axis("label")
    .reset_index(name="quantidade")
)
distribuicao["classe"] = distribuicao["label"].map(
    {0: "Phishing", 1: "Legítimo"}
)
distribuicao["percentual"] = distribuicao["quantidade"] / len(df) * 100
distribuicao.to_csv(OUT / "distribuicao_classes.csv", index=False)

fig, ax = plt.subplots(figsize=(7, 4.5))
barras = ax.bar(
    distribuicao["classe"], distribuicao["quantidade"],
    color=["#c44e52", "#55a868"]
)
ax.bar_label(barras, labels=[f"{v:,}" for v in distribuicao["quantidade"]])
ax.set(title="Distribuição das classes", xlabel="Classe", ylabel="Quantidade")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "distribuicao_classes.png", dpi=180)
plt.close(fig)

# %% 2. Separação antes da seleção
X = df[numericas]
y = df["label"]
X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)
particoes = pd.DataFrame(
    {
        "particao": ["treino", "teste"],
        "registros": [len(y_treino), len(y_teste)],
        "phishing": [(y_treino == 0).sum(), (y_teste == 0).sum()],
        "legitimo": [(y_treino == 1).sum(), (y_teste == 1).sum()],
    }
)
particoes.to_csv(OUT / "particoes.csv", index=False)

# %% 3. Mutual Information somente no treino
valores_mi = mutual_info_classif(
    X_treino, y_treino, random_state=RANDOM_STATE
)
ranking = (
    pd.DataFrame({"atributo": X_treino.columns, "mutual_information": valores_mi})
    .sort_values("mutual_information", ascending=False)
    .reset_index(drop=True)
)
ranking.index += 1
ranking.index.name = "posicao"
ranking.to_csv(OUT / "ranking_mutual_information.csv")
top5 = ranking.head(5)["atributo"].tolist()
Xtr = X_treino[top5]
Xte = X_teste[top5]

fig, ax = plt.subplots(figsize=(8, 4.8))
grafico_mi = ranking.head(10).sort_values("mutual_information")
ax.barh(grafico_mi["atributo"], grafico_mi["mutual_information"])
ax.set(
    title="Dez atributos mais relevantes no treino",
    xlabel="Mutual Information"
)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "ranking_mutual_information.png", dpi=180)
plt.close(fig)

# %% 4. Comparação estrutural das classes
linhas = []
for atributo in top5:
    p = df.loc[df["label"] == 0, atributo]
    l = df.loc[df["label"] == 1, atributo]
    linhas.append(
        {
            "atributo": atributo,
            "media_phishing": p.mean(),
            "mediana_phishing": p.median(),
            "desvio_phishing": p.std(),
            "media_legitimo": l.mean(),
            "mediana_legitimo": l.median(),
            "desvio_legitimo": l.std(),
            "diferenca_medias": l.mean() - p.mean(),
        }
    )
comparacao = pd.DataFrame(linhas)
comparacao.to_csv(OUT / "comparacao_top5_por_classe.csv", index=False)

fig, eixos = plt.subplots(5, 1, figsize=(9, 15.5))
for eixo, atributo in zip(eixos, top5):
    dados = [
        np.log1p(df.loc[df["label"] == 0, atributo].clip(lower=0)),
        np.log1p(df.loc[df["label"] == 1, atributo].clip(lower=0)),
    ]
    eixo.boxplot(
        dados, tick_labels=["Phishing", "Legítimo"], showfliers=False
    )
    eixo.set(title=atributo, ylabel="log(1 + valor)")
fig.suptitle("Distribuição dos cinco atributos por classe", y=1.002)
fig.tight_layout()
fig.savefig(OUT / "comparacao_top5_boxplots.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# %% 5. Modelos e validação cruzada no treino
modelos = {
    "Baseline ingênua": DummyClassifier(strategy="prior"),
    "Gaussian Naive Bayes": GaussianNB(),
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
    "Extra Trees": ExtraTreesClassifier(
        n_estimators=300, random_state=42, n_jobs=-1, min_samples_leaf=2
    ),
    "HistGradientBoosting": HistGradientBoostingClassifier(
        learning_rate=0.08,
        max_iter=200,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        random_state=42,
    ),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
linhas_cv = []
for nome, base in modelos.items():
    for dobra, (i_treino, i_validacao) in enumerate(cv.split(Xtr, y_treino), 1):
        modelo = clone(base)
        inicio = perf_counter()
        modelo.fit(Xtr.iloc[i_treino], y_treino.iloc[i_treino])
        pred = modelo.predict(Xtr.iloc[i_validacao])
        prob = prob_phishing(modelo, Xtr.iloc[i_validacao])
        linha = metricas(y_treino.iloc[i_validacao], pred, prob)
        linha.update(
            {"modelo": nome, "dobra": dobra,
             "tempo_segundos": perf_counter() - inicio}
        )
        linhas_cv.append(linha)

resultados_cv = pd.DataFrame(linhas_cv)
resultados_cv.to_csv(OUT / "validacao_cruzada_dobras.csv", index=False)
cols_metricas = [
    "acuracia", "precisao_phishing", "recall_phishing",
    "f1_phishing", "roc_auc_phishing"
]
resumo_cv = resultados_cv.groupby("modelo")[cols_metricas].agg(["mean", "std"])
resumo_cv.columns = [f"{a}_{b}" for a, b in resumo_cv.columns]
resumo_cv = resumo_cv.sort_values("f1_phishing_mean", ascending=False)
resumo_cv.to_csv(OUT / "validacao_cruzada_resumo.csv")

# %% 6. Avaliação final no teste intocado
linhas_teste = []
ajustados = {}
for nome, modelo in modelos.items():
    inicio = perf_counter()
    modelo.fit(Xtr, y_treino)
    pred = modelo.predict(Xte)
    prob = prob_phishing(modelo, Xte)
    linha = metricas(y_teste, pred, prob)
    linha.update({"modelo": nome, "tempo_segundos": perf_counter() - inicio})
    linhas_teste.append(linha)
    ajustados[nome] = modelo

    matriz = confusion_matrix(y_teste, pred, labels=[0, 1])
    pd.DataFrame(
        matriz,
        index=["real_phishing", "real_legitimo"],
        columns=["pred_phishing", "pred_legitimo"],
    ).to_csv(OUT / f"matriz_confusao_{nome_arquivo(nome)}.csv")
    fig, ax = plt.subplots(figsize=(5.2, 4.5))
    ConfusionMatrixDisplay(
        matriz, display_labels=["Phishing", "Legítimo"]
    ).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(nome)
    fig.tight_layout()
    fig.savefig(OUT / f"matriz_confusao_{nome_arquivo(nome)}.png", dpi=180)
    plt.close(fig)
    relatorio = classification_report(
        y_teste,
        pred,
        labels=[0, 1],
        target_names=["phishing", "legitimo"],
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(relatorio).transpose().to_csv(
        OUT / f"relatorio_{nome_arquivo(nome)}.csv"
    )

resultados_teste = (
    pd.DataFrame(linhas_teste)
    .set_index("modelo")
    .sort_values("f1_phishing", ascending=False)
)
resultados_teste.to_csv(OUT / "resultados_teste.csv")

# %% 7. Importância complementar do Random Forest
rf = ajustados["Random Forest"]
importancia_rf = (
    pd.DataFrame(
        {"atributo": top5, "importancia_random_forest": rf.feature_importances_}
    )
    .sort_values("importancia_random_forest", ascending=False)
    .reset_index(drop=True)
)
importancia_rf.to_csv(OUT / "importancia_random_forest_top5.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 4.5))
grafico_rf = importancia_rf.sort_values("importancia_random_forest")
ax.barh(grafico_rf["atributo"], grafico_rf["importancia_random_forest"])
ax.set(
    title="Importância dos cinco atributos no Random Forest",
    xlabel="Importância",
)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "importancia_random_forest_top5.png", dpi=180)
plt.close(fig)

print("\nDIAGNÓSTICO\n", diagnostico.to_string(index=False))
print("\nDISTRIBUIÇÃO\n", distribuicao.to_string(index=False))
print("\nTEXTUAIS EXCLUÍDAS\n", ", ".join(textuais))
print("\nPARTIÇÕES\n", particoes.to_string(index=False))
print("\nTOP 5\n", ranking.head(5).to_string())
print("\nCOMPARAÇÃO\n", comparacao.to_string(index=False))
print("\nVALIDAÇÃO CRUZADA\n", resumo_cv.to_string())
print("\nTESTE FINAL\n", resultados_teste.to_string())
print("\nIMPORTÂNCIA RF\n", importancia_rf.to_string(index=False))
print(f"\nArtefatos salvos em {OUT.resolve()}")
