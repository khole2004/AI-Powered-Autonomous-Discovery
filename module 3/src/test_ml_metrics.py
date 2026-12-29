from src.ml_experiment_runner import run_ml_experiments
from src.ml_metrics import save_ml_metrics

experiment_code = """
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def run_experiment(seed):
    data = load_iris()

    X_train, X_test, y_train, y_test = train_test_split(
        data.data,
        data.target,
        test_size=0.2,
        random_state=seed,
        stratify=data.target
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
            "precision": precision_score(y_test, predictions, average="macro"),
            "recall": recall_score(y_test, predictions, average="macro"),
            "f1_score": f1_score(y_test, predictions, average="macro")
        },
        "sample_size": len(y_test)
    }
"""

result = run_ml_experiments(
    experiment_code,
    seeds=[42, 43, 44],
    timeout=120
)

if not result["success"]:
    raise RuntimeError(result["error"])

report, artifacts = save_ml_metrics(
    job_id="ml-test-001",
    runs=result["runs"]
)

print("METRICS REPORT:")
print(report)

print("\nGENERATED ARTIFACTS:")
for artifact in artifacts:
    print(artifact)