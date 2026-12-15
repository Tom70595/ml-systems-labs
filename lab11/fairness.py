import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country",
    "income"
]

def load_data():
    df = pd.read_csv(URL, header=None, names=COLUMNS, skipinitialspace=True, na_values="?")
    df = df.dropna()
    # binary target: >50K = 1 else 0
    df["income"] = (df["income"].str.strip() == ">50K").astype(int)

    # simple numeric/categorical features
    cat_cols = ["workclass", "education", "marital_status", "occupation",
                "relationship", "race", "sex", "native_country"]
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    features = [c for c in df.columns if c not in ["income"]]
    X = df[features].select_dtypes(include=[np.number])
    y = df["income"]
    sensitive = {
        "sex": df["sex_Male"].astype(int),  # 1 = Male, 0 = Female
        "race": (df["race_White"] if "race_White" in df.columns else pd.Series(0, index=df.index)).astype(int)
    }
    return X, y, sensitive

def group_metrics(y_true, y_pred, group):
    out = {}
    for g in sorted(group.unique()):
        mask = (group == g)
        yt = y_true[mask]
        yp = y_pred[mask]
        acc = accuracy_score(yt, yp)
        pos_rate = yp.mean()
        if len(np.unique(yt)) == 2:
            tn, fp, fn, tp = confusion_matrix(yt, yp).ravel()
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        else:
            tpr = fpr = 0
        out[g] = {"acc": acc, "positive_rate": pos_rate, "tpr": tpr, "fpr": fpr}
    return out

def main():
    X, y, sensitive = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train_s, y_train)
    y_pred = clf.predict(X_test_s)

    print("=== Baseline model fairness ===")
    for attr, group in sensitive.items():
        g_test = group.loc[X_test.index]
        stats = group_metrics(y_test.values, y_pred, g_test)
        print(f"\nSensitive attribute: {attr}")
        for g, m in stats.items():
            print(f"  group {g}: acc={m['acc']:.4f} | pos_rate={m['positive_rate']:.4f} | TPR={m['tpr']:.4f} | FPR={m['fpr']:.4f}")
        pos_rates = [m["positive_rate"] for m in stats.values()]
        dp_diff = max(pos_rates) - min(pos_rates)
        tpr_diff = max(m["tpr"] for m in stats.values()) - min(m["tpr"] for m in stats.values())
        fpr_diff = max(m["fpr"] for m in stats.values()) - min(m["fpr"] for m in stats.values())
        eo_diff = max(tpr_diff, fpr_diff)
        print(f"  Demographic Parity Difference: {dp_diff:.4f}")
        print(f"  Equalized Odds Difference: {eo_diff:.4f}")

    # Mitigation: reweighting by sensitive attribute (sex)
    print("\n=== Mitigation: sample reweighting (sex) ===")
    sex_test = sensitive["sex"].loc[X_test.index]
    # Compute inverse frequency weights on training set
    sex_train = sensitive["sex"].loc[X_train.index]
    w0 = len(sex_train) / (2 * (sex_train == 0).sum())
    w1 = len(sex_train) / (2 * (sex_train == 1).sum())
    sample_weight = np.where(sex_train == 0, w0, w1)

    clf2 = LogisticRegression(max_iter=1000)
    clf2.fit(X_train_s, y_train, sample_weight=sample_weight)
    y_pred2 = clf2.predict(X_test_s)

    stats2 = group_metrics(y_test.values, y_pred2, sex_test)
    for g, m in stats2.items():
        print(f"  group {g}: acc={m['acc']:.4f} | pos_rate={m['positive_rate']:.4f} | TPR={m['tpr']:.4f} | FPR={m['fpr']:.4f}")
    pos_rates2 = [m["positive_rate"] for m in stats2.values()]
    dp_diff2 = max(pos_rates2) - min(pos_rates2)
    tpr_diff2 = max(m["tpr"] for m in stats2.values()) - min(m["tpr"] for m in stats2.values())
    fpr_diff2 = max(m["fpr"] for m in stats2.values()) - min(m["fpr"] for m in stats2.values())
    eo_diff2 = max(tpr_diff2, fpr_diff2)
    print(f"  Demographic Parity Difference: {dp_diff2:.4f}")
    print(f"  Equalized Odds Difference: {eo_diff2:.4f}")
    print(f"  Overall accuracy: baseline={accuracy_score(y_test, y_pred):.4f} vs reweighted={accuracy_score(y_test, y_pred2):.4f}")

if __name__ == "__main__":
    main()
