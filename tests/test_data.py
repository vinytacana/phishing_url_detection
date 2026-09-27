from phishing_analysis.data import (
    load_dataset,
    split_by_domain,
    split_development_test,
)


def test_stratified_split_preserves_both_classes(synthetic_dataset):
    split = split_development_test(synthetic_dataset)
    assert set(split.y_development.unique()) == {0, 1}
    assert set(split.y_test.unique()) == {0, 1}
    full_rate = (synthetic_dataset["label"] == 0).mean()
    assert abs((split.y_test == 0).mean() - full_rate) < 0.02


def test_domain_split_has_no_shared_domains_or_urls(synthetic_dataset):
    split, audit = split_by_domain(synthetic_dataset)
    train_domains = set(synthetic_dataset.loc[split.X_development.index, "Domain"])
    test_domains = set(synthetic_dataset.loc[split.X_test.index, "Domain"])
    train_urls = set(synthetic_dataset.loc[split.X_development.index, "URL"])
    test_urls = set(synthetic_dataset.loc[split.X_test.index, "URL"])
    assert train_domains.isdisjoint(test_domains)
    assert train_urls.isdisjoint(test_urls)
    assert audit["shared_domains"] == 0
    assert audit["shared_urls"] == 0


def test_load_dataset_validates_contract(tmp_path, synthetic_dataset):
    path = tmp_path / "dataset.csv"
    synthetic_dataset.to_csv(path, index=False)
    loaded = load_dataset(path)
    assert loaded.shape == synthetic_dataset.shape
    assert set(loaded["label"]) == {0, 1}
