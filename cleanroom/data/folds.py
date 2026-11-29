"""EP2 folds (spec §1): with numerically ordered patient IDs, fold f takes the five positions starting at
4f (wrapping at the cohort size); the numerically last of those is the support patient, the other four
are queries, and the remaining patients train that fold's lineage."""


def ep2_fold(patient_ids, fold):
    ids = sorted(int(p) for p in patient_ids)
    n = len(ids)
    held = [ids[(4 * fold + i) % n] for i in range(5)]
    support = max(held)
    queries = sorted(p for p in held if p != support)
    train = [p for p in ids if p not in held]
    assert len(set(held)) == 5 and not set(train) & set(held)
    return {"fold": fold, "support": support, "queries": queries, "train": train}


def all_folds(patient_ids, n_folds=5):
    return [ep2_fold(patient_ids, f) for f in range(n_folds)]
