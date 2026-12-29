from src.ml_experiment_runner import run_ml_experiments

experiment_code = """
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

def run_experiment(seed):

    data = load_iris()
    X = data.data
    y = data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=seed,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=50,
        random_state=seed
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    return {
        "metrics": {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(
                y_test, predictions, average="macro"
            ),
            "recall": recall_score(
                y_test, predictions, average="macro"
            ),
            "f1_score": f1_score(
                y_test, predictions, average="macro"
            )
        },
        "sample_size": len(y_test)
    }
"""

result = run_ml_experiments(
    experiment_code,
    seeds=[42, 43, 44],
    timeout=120
)

print("\nEXPERIMENT RESULT:")
print(result)