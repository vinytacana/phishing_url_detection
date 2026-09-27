"""Orquestra os experimentos reproduzíveis do projeto.

O rótulo 0 é sempre a classe positiva (phishing). A seleção por Mutual
Information acontece somente nos dados disponíveis para treinamento.
"""

from __future__ import annotations

from math import comb, erfc, sqrt
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    f1_score,
    make_scorer,
    precision_recall_curve,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold

from .artifacts import ensure_results_path, write_manifest
from .config import CV_SPLITS, RANDOM_STATE, RESULTS_PATH, TOP_K
from .data import (
    DataSplit,
    dataset_summary,
    load_dataset,
    numeric_feature_names,
    split_by_domain,
    split_development_test,
)
from .features import rank_mutual_information, select_top_features
from .metrics import (
    artifact_slug,
    classification_metrics,
    confusion_counts,
    phishing_probability,
)
from .models import build_models, build_random_forest

TABLES = RESULTS_PATH / "tabelas"
PLOTS = RESULTS_PATH / "graficos"
CONFUSION_PLOTS = PLOTS / "matrizes_confusao"
CURVE_MODELS = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "Extra Trees",
    "HistGradientBoosting",
]
CV_METRICS = [
    "accuracy",
    "precision_phishing",
    "recall_phishing",
    "f1_phishing",
    "roc_auc_phishing",
]


def _prepare_directories() -> None:
    ensure_results_path(TABLES)
    ensure_results_path(PLOTS)
    ensure_results_path(CONFUSION_PLOTS)


def _save_csv(frame: pd.DataFrame, name: str, *, index: bool = False) -> None:
    frame.to_csv(TABLES / name, index=index, float_format="%.10f")


def _evaluate_model(model, X_train, y_train, X_test, y_test):
    start = perf_counter()
    model.fit(X_train, y_train)
    train_seconds = perf_counter() - start

    start = perf_counter()
    prediction = model.predict(X_test)
    probability = phishing_probability(model, X_test)
    inference_seconds = perf_counter() - start

    result = classification_metrics(y_test, prediction, probability)
    result.update(confusion_counts(y_test, prediction))
    result.update(
        {
            "train_seconds": train_seconds,
            "inference_seconds": inference_seconds,
        }
    )
    return result, prediction, probability


def _dataset_outputs(df: pd.DataFrame, split: DataSplit) -> None:
    _save_csv(dataset_summary(df), "diagnostico_dataset.csv")
    distribution = (
        df["label"].value_counts().sort_index().rename_axis("label")
        .reset_index(name="records")
    )
    distribution["class"] = distribution["label"].map(
        {0: "phishing", 1: "legitimate"}
    )
    distribution["percentage"] = distribution["records"] / len(df) * 100
    _save_csv(distribution, "distribuicao_classes.csv")

    partitions = pd.DataFrame(
        {
            "partition": ["development", "test"],
            "records": [len(split.y_development), len(split.y_test)],
            "phishing": [
                int((split.y_development == 0).sum()),
                int((split.y_test == 0).sum()),
            ],
            "legitimate": [
                int((split.y_development == 1).sum()),
                int((split.y_test == 1).sum()),
            ],
        }
    )
    _save_csv(partitions, "particoes.csv")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(
        ["Phishing (0)", "Legitimate (1)"],
        distribution["records"],
        color=["#c44e52", "#55a868"],
    )
    ax.bar_label(bars, labels=[f"{value:,}" for value in distribution["records"]])
    ax.set(title="Class distribution", ylabel="Records")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(PLOTS / "distribuicao_classes.png", dpi=220)
    plt.close(fig)


def _cross_validate_with_fold_selection(split: DataSplit):
    """Executa CV no desenvolvimento e recalcula o Top K em cada dobra."""
    cv = StratifiedKFold(
        n_splits=CV_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    rows = []
    selected_rows = []
    for fold, (train_idx, valid_idx) in enumerate(
        cv.split(split.X_development, split.y_development), start=1
    ):
        X_train = split.X_development.iloc[train_idx]
        y_train = split.y_development.iloc[train_idx]
        X_valid = split.X_development.iloc[valid_idx]
        y_valid = split.y_development.iloc[valid_idx]
        ranking = rank_mutual_information(X_train, y_train)
        selected = select_top_features(ranking)
        for position, feature in enumerate(selected, start=1):
            selected_rows.append(
                {"fold": fold, "position": position, "feature": feature}
            )

        for model_name, model in build_models().items():
            result, _, _ = _evaluate_model(
                model,
                X_train[selected],
                y_train,
                X_valid[selected],
                y_valid,
            )
            rows.append(
                {
                    "model": model_name,
                    "fold": fold,
                    **{metric: result[metric] for metric in CV_METRICS},
                    "train_seconds": result["train_seconds"],
                    "inference_seconds": result["inference_seconds"],
                }
            )

    folds = pd.DataFrame(rows)
    selected_frame = pd.DataFrame(selected_rows)
    aggregates = folds.groupby("model", sort=False)[CV_METRICS].agg(["mean", "std"])
    aggregates.columns = [f"{metric}_{stat}" for metric, stat in aggregates.columns]
    summary = (
        aggregates.reset_index()
        .sort_values("f1_phishing_mean", ascending=False)
        .reset_index(drop=True)
    )
    return folds, summary, selected_frame


def _plot_model_comparison(results: pd.DataFrame) -> None:
    ordered = results.sort_values("f1_phishing")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(ordered["model"], ordered["f1_phishing"], color="#4c78a8")
    ax.set(
        title="Final holdout comparison",
        xlabel="F1 for phishing (label 0)",
        xlim=(max(0.0, ordered["f1_phishing"].min() - 0.03), 1.0005),
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(PLOTS / "comparacao_modelos.png", dpi=220)
    plt.close(fig)


def _plot_curves(y_test, predictions: dict[str, dict]) -> None:
    binary_true = (np.asarray(y_test) == 0).astype(int)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    for model_name in CURVE_MODELS:
        probability = predictions[model_name]["probability"]
        false_positive_rate, true_positive_rate, _ = roc_curve(
            binary_true, probability
        )
        auc = predictions[model_name]["metrics"]["roc_auc_phishing"]
        ax.plot(false_positive_rate, true_positive_rate, label=f"{model_name} ({auc:.6f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Random (0.500000)")
    ax.set(
        title="ROC curves — phishing is the positive class",
        xlabel="False positive rate",
        ylabel="True positive rate",
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(PLOTS / "roc_curves.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    for model_name in CURVE_MODELS:
        probability = predictions[model_name]["probability"]
        precision, recall, _ = precision_recall_curve(binary_true, probability)
        ap = predictions[model_name]["metrics"]["average_precision_phishing"]
        ax.plot(recall, precision, label=f"{model_name} ({ap:.6f})")
    ax.set(
        title="Precision–Recall curves — phishing is the positive class",
        xlabel="Recall",
        ylabel="Precision",
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(PLOTS / "precision_recall_curves.png", dpi=220)
    plt.close(fig)


def _save_confusion_matrices(y_test, predictions: dict[str, dict]) -> None:
    for model_name in CURVE_MODELS:
        prediction = predictions[model_name]["prediction"]
        counts = confusion_counts(y_test, prediction)
        matrix = np.array(
            [
                [counts["phishing_detected"], counts["phishing_missed"]],
                [counts["legitimate_blocked"], counts["legitimate_accepted"]],
            ]
        )
        slug = artifact_slug(model_name)
        matrix_frame = pd.DataFrame(
            matrix,
            index=["actual_phishing", "actual_legitimate"],
            columns=["predicted_phishing", "predicted_legitimate"],
        )
        matrix_frame.to_csv(TABLES / f"matriz_confusao_{slug}.csv")
        fig, ax = plt.subplots(figsize=(5.8, 4.8))
        ConfusionMatrixDisplay(
            matrix,
            display_labels=["Phishing (0)", "Legitimate (1)"],
        ).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set(
            title=model_name,
            xlabel="Predicted class",
            ylabel="Actual class (phishing=0)",
        )
        fig.tight_layout()
        fig.savefig(CONFUSION_PLOTS / f"{slug}.png", dpi=220)
        plt.close(fig)


def _feature_importance(split: DataSplit) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calcula importâncias em RF separado, treinado com todos os atributos."""
    model = build_random_forest()
    model.fit(split.X_development, split.y_development)
    impurity = (
        pd.DataFrame(
            {
                "feature": split.X_development.columns,
                "importance": model.feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    scorer = make_scorer(f1_score, pos_label=0, zero_division=0)
    permutation = permutation_importance(
        model,
        split.X_test,
        split.y_test,
        scoring=scorer,
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=1,
        max_samples=0.25,
    )
    perm_frame = (
        pd.DataFrame(
            {
                "feature": split.X_development.columns,
                "importance_mean": permutation.importances_mean,
                "importance_std": permutation.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    _save_csv(impurity, "feature_importance.csv")
    _save_csv(perm_frame, "permutation_importance.csv")

    top = impurity.head(15).sort_values("importance")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top["feature"], top["importance"], color="#4c78a8")
    ax.set(title="Random Forest impurity importance — Top 15", xlabel="Importance")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(PLOTS / "feature_importance.png", dpi=220)
    plt.close(fig)

    top = perm_frame.head(15).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(
        top["feature"],
        top["importance_mean"],
        xerr=top["importance_std"],
        color="#f58518",
    )
    ax.set(
        title="Random Forest permutation importance — Top 15",
        xlabel="Mean F1 decrease",
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(PLOTS / "permutation_importance.png", dpi=220)
    plt.close(fig)
    return impurity, perm_frame


def _without_url_similarity(split: DataSplit) -> pd.DataFrame:
    """Isola o efeito de URLSimilarityIndex em todos os demais atributos."""
    all_features = split.X_development.columns.tolist()
    without = [f for f in all_features if f != "URLSimilarityIndex"]
    if len(without) == len(all_features):
        raise KeyError("URLSimilarityIndex não foi encontrado no dataset.")

    rows = []
    for model_name in build_models(include_baseline=False):
        values = {}
        for scenario, features in {
            "with_url_similarity": all_features,
            "without_url_similarity": without,
        }.items():
            model = build_models(include_baseline=False)[model_name]
            metrics, _, _ = _evaluate_model(
                model,
                split.X_development[features],
                split.y_development,
                split.X_test[features],
                split.y_test,
            )
            values[scenario] = metrics
        rows.append(
            {
                "model": model_name,
                "f1_with_url_similarity": values["with_url_similarity"]["f1_phishing"],
                "f1_without_url_similarity": values["without_url_similarity"]["f1_phishing"],
                "f1_difference_without_minus_with": (
                    values["without_url_similarity"]["f1_phishing"]
                    - values["with_url_similarity"]["f1_phishing"]
                ),
                "roc_auc_with_url_similarity": values["with_url_similarity"]["roc_auc_phishing"],
                "roc_auc_without_url_similarity": values["without_url_similarity"]["roc_auc_phishing"],
                "roc_auc_difference_without_minus_with": (
                    values["without_url_similarity"]["roc_auc_phishing"]
                    - values["with_url_similarity"]["roc_auc_phishing"]
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("f1_with_url_similarity", ascending=False)


def _mcnemar_exact_p_value(b: int, c: int) -> float:
    discordant = b + c
    if discordant == 0:
        return 1.0
    tail = sum(comb(discordant, i) for i in range(min(b, c) + 1))
    return min(1.0, 2.0 * tail / (2**discordant))


def _mcnemar(predictions: dict[str, dict], y_test) -> pd.DataFrame:
    pairs = [
        ("Random Forest", "HistGradientBoosting"),
        ("Random Forest", "Extra Trees"),
        ("Random Forest", "Decision Tree"),
    ]
    true = np.asarray(y_test)
    rows = []
    for model_a, model_b in pairs:
        correct_a = predictions[model_a]["prediction"] == true
        correct_b = predictions[model_b]["prediction"] == true
        both_correct = int(np.sum(correct_a & correct_b))
        b = int(np.sum(correct_a & ~correct_b))
        c = int(np.sum(~correct_a & correct_b))
        both_wrong = int(np.sum(~correct_a & ~correct_b))
        discordant = b + c
        if discordant < 25:
            method = "exact_binomial_two_sided"
            statistic = "not_applicable"
            p_value = _mcnemar_exact_p_value(b, c)
        else:
            method = "chi_square_continuity_corrected"
            value = (abs(b - c) - 1) ** 2 / discordant
            statistic = f"{value:.10f}"
            p_value = erfc(sqrt(value / 2.0))
        rows.append(
            {
                "model_a": model_a,
                "model_b": model_b,
                "both_correct": both_correct,
                "b_a_correct_b_wrong": b,
                "c_a_wrong_b_correct": c,
                "both_wrong": both_wrong,
                "statistic": statistic,
                "p_value": p_value,
                "method": method,
            }
        )
    return pd.DataFrame(rows)


def run_main_analysis() -> dict[str, pd.DataFrame]:
    """Executa diagnóstico, CV, teste final e análises complementares."""
    _prepare_directories()
    df = load_dataset()
    split = split_development_test(df)
    _dataset_outputs(df, split)

    ranking = rank_mutual_information(split.X_development, split.y_development)
    selected = select_top_features(ranking)
    _save_csv(ranking.reset_index(), "ranking_mutual_information.csv")

    cv_folds, cv_summary, cv_selected = _cross_validate_with_fold_selection(split)
    _save_csv(cv_folds, "validacao_cruzada_dobras.csv")
    _save_csv(cv_summary, "validacao_cruzada.csv")
    _save_csv(cv_selected, "atributos_selecionados_por_dobra.csv")

    rows = []
    predictions = {}
    for model_name, model in build_models().items():
        metrics, prediction, probability = _evaluate_model(
            model,
            split.X_development[selected],
            split.y_development,
            split.X_test[selected],
            split.y_test,
        )
        rows.append({"model": model_name, "number_of_features": len(selected), **metrics})
        predictions[model_name] = {
            "prediction": prediction,
            "probability": probability,
            "metrics": metrics,
        }
    test_results = (
        pd.DataFrame(rows)
        .sort_values("f1_phishing", ascending=False)
        .reset_index(drop=True)
    )
    _save_csv(test_results, "resultados_teste.csv")
    _plot_model_comparison(test_results)
    _plot_curves(split.y_test, predictions)
    _save_confusion_matrices(split.y_test, predictions)

    _feature_importance(split)
    without_similarity = _without_url_similarity(split)
    _save_csv(without_similarity, "comparacao_sem_url_similarity.csv")
    mcnemar = _mcnemar(predictions, split.y_test)
    _save_csv(mcnemar, "mcnemar.csv")

    write_manifest(
        "manifesto_principal.json",
        experiment="main_analysis",
        extra={
            "cv_splits": CV_SPLITS,
            "test_fraction": 0.20,
            "positive_class": {"label": 0, "name": "phishing"},
            "selected_features": selected,
            "permutation_importance": {
                "repeats": 5,
                "max_samples_fraction": 0.25,
                "scoring": "f1_phishing",
            },
        },
    )
    return {
        "test": test_results,
        "cv": cv_summary,
        "without_similarity": without_similarity,
        "mcnemar": mcnemar,
    }


def run_ablation() -> pd.DataFrame:
    """Compara seis conjuntos de atributos com o mesmo Random Forest."""
    _prepare_directories()
    df = load_dataset()
    split = split_development_test(df)
    ranking = rank_mutual_information(split.X_development, split.y_development)
    top5 = select_top_features(ranking, k=5)
    top10 = select_top_features(ranking, k=10)
    all_features = numeric_feature_names(df)
    without_similarity = [f for f in all_features if f != "URLSimilarityIndex"]
    scenarios = {
        "only_url_similarity": ["URLSimilarityIndex"],
        "top_5": top5,
        "top_5_without_url_similarity": [f for f in top5 if f != "URLSimilarityIndex"],
        "top_10": top10,
        "all_numeric": all_features,
        "all_numeric_without_url_similarity": without_similarity,
    }

    rows = []
    for scenario, features in scenarios.items():
        metrics, _, _ = _evaluate_model(
            build_random_forest(),
            split.X_development[features],
            split.y_development,
            split.X_test[features],
            split.y_test,
        )
        rows.append(
            {
                "scenario": scenario,
                "number_of_features": len(features),
                "features": ", ".join(features),
                **metrics,
            }
        )
    results = pd.DataFrame(rows).sort_values("f1_phishing", ascending=False)
    _save_csv(results, "resultados_ablacao.csv")
    write_manifest(
        "manifesto_ablacao.json",
        experiment="random_forest_ablation",
        extra={
            "positive_class": {"label": 0, "name": "phishing"},
            "feature_selection_partition": "development_only",
        },
    )
    return results


def run_domain_validation() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Avalia sete modelos em holdout sem domínios compartilhados."""
    _prepare_directories()
    df = load_dataset()
    split, audit = split_by_domain(df)
    ranking = rank_mutual_information(split.X_development, split.y_development)
    selected = select_top_features(ranking)
    _save_csv(ranking.reset_index(), "ranking_mutual_information_dominio.csv")

    rows = []
    for model_name, model in build_models().items():
        metrics, _, _ = _evaluate_model(
            model,
            split.X_development[selected],
            split.y_development,
            split.X_test[selected],
            split.y_test,
        )
        rows.append({"model": model_name, "number_of_features": len(selected), **metrics})
    results = pd.DataFrame(rows).sort_values("f1_phishing", ascending=False)
    _save_csv(results, "validacao_dominio.csv")

    train_domains = df.loc[split.X_development.index, "Domain"].nunique()
    test_domains = df.loc[split.X_test.index, "Domain"].nunique()
    audit.update(
        {
            "development_domains": int(train_domains),
            "test_domains": int(test_domains),
            "development_phishing": int((split.y_development == 0).sum()),
            "development_legitimate": int((split.y_development == 1).sum()),
            "test_phishing": int((split.y_test == 0).sum()),
            "test_legitimate": int((split.y_test == 1).sum()),
        }
    )
    audit_frame = pd.DataFrame(
        {"indicator": list(audit.keys()), "value": list(audit.values())}
    )
    _save_csv(audit_frame, "auditoria_separacao_dominio.csv")
    write_manifest(
        "manifesto_dominio.json",
        experiment="domain_holdout",
        extra={
            "positive_class": {"label": 0, "name": "phishing"},
            "selected_features": selected,
            "shared_domains": audit["shared_domains"],
        },
    )
    return results, audit_frame
