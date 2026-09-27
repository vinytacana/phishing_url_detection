from phishing_analysis.data import numeric_feature_names
from phishing_analysis.metrics import phishing_probability
from phishing_analysis.models import build_models


def test_all_models_expose_phishing_probabilities(synthetic_dataset):
    features = numeric_feature_names(synthetic_dataset)
    X = synthetic_dataset[features]
    y = synthetic_dataset["label"]
    models = build_models()
    assert len(models) == 7
    for model in models.values():
        model.fit(X, y)
        probabilities = phishing_probability(model, X)
        assert len(probabilities) == len(y)
        assert ((probabilities >= 0) & (probabilities <= 1)).all()
