
import pandas as pd
from lazypredict.Supervised import LazyRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.ensemble import RandomForestRegressor
import optuna
import joblib
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

def optimize_rf(trial, X_train, X_test, y_train, y_test):
    n_estimators = trial.suggest_int("n_estimators", 50, 300)
    max_depth = trial.suggest_int("max_depth", 3, 25)
    min_samples_split = trial.suggest_int("min_samples_split", 2, 10)
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        random_state=42
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    return -r2_score(y_test, preds)

def main():
    data = pd.read_csv("data/student-marks.csv")
    X = data.drop("Final_Score", axis=1)
    y = data["Final_Score"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("🚀 Running LazyPredict baseline...")
    reg = LazyRegressor(verbose=0, ignore_warnings=True, custom_metric=None)
    results = reg.fit(X_train, X_test, y_train, y_test)
    print(results.head(10))

    print("\n🏗️ Running Optuna hyperparameter tuning for RandomForest...")
    study = optuna.create_study(direction="minimize")
    study.optimize(lambda trial: optimize_rf(trial, X_train, X_test, y_train, y_test), n_trials=30)

    best_params = study.best_params
    print("\n🎯 Best Hyperparameters:", best_params)

    best_model = RandomForestRegressor(**best_params, random_state=42)
    best_model.fit(X_train, y_train)
    preds = best_model.predict(X_test)

    r2 = r2_score(y_test, preds)
    mse = mean_squared_error(y_test, preds)
    print(f"\n✅ Final Model Performance:\nR² = {r2:.3f}\nMSE = {mse:.3f}")

    joblib.dump(best_model, "best_model.pkl")
    print("\n💾 Model saved as best_model.pkl")

    plt.scatter(y_test, preds)
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title("Actual vs Predicted Final Scores")
    plt.savefig("results_plot.png")
    print("📊 Saved results_plot.png")

if __name__ == "__main__":
    main()
