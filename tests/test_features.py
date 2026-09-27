from phishing_analysis.data import numeric_feature_names
from phishing_analysis.features import rank_mutual_information, select_top_features


def test_mutual_information_finds_discriminative_features(synthetic_dataset):
    features = numeric_feature_names(synthetic_dataset)
    ranking = rank_mutual_information(
        synthetic_dataset[features], synthetic_dataset["label"]
    )
    selected = select_top_features(ranking, k=2)
    assert "URLSimilarityIndex" in selected
    assert "LineOfCode" in selected


def test_target_is_not_a_numeric_feature(synthetic_dataset):
    assert "label" not in numeric_feature_names(synthetic_dataset)
