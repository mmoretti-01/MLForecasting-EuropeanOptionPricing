"""Shared model fitting for the ML tasks."""

from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def make_model(model_name, task, tree_max_depth):
    if model_name == "linear_regression" and task != "direction":
        return make_pipeline(StandardScaler(), LinearRegression())
    if model_name == "logistic_regression" and task == "direction":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    if model_name == "random_forest":
        model = RandomForestClassifier if task == "direction" else RandomForestRegressor
        return model(max_depth=tree_max_depth, n_estimators=100, random_state=0)
    if model_name == "gradient_boosting":
        model = GradientBoostingClassifier if task == "direction" else GradientBoostingRegressor
        return model(n_estimators=100, max_depth=tree_max_depth, random_state=0)
    if model_name == "decision_tree":
        model = DecisionTreeClassifier if task == "direction" else DecisionTreeRegressor
        return model(max_depth=tree_max_depth, random_state=0)
    raise ValueError(f"Unsupported model {model_name!r} for {task}.")


def fit_models(train, test, features, targets, model_names, task, tree_max_depth):
    target_values = train[targets].astype(int) if task == "direction" else train[targets]
    if not model_names:
        return {}
    train_inputs, test_inputs = train[features], test[features]
    predictions = {}
    for model_name in model_names:
        model = make_model(model_name, task, tree_max_depth)
        model.fit(train_inputs, target_values)
        predictions[model_name] = model.predict(test_inputs)
    return predictions
