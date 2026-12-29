"""Predict from survey answers whether a person has sought mental health treatment.

Run `python treatment.py`. This is a learning project, not a diagnosis.
"""

from pathlib import Path

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

SURVEY = Path(__file__).with_name("survey.csv")
MEN = {"m", "male", "man", "make", "mal", "maile", "mail", "malr", "msle", "cis male", "cis man", "male (cis)"}
WOMEN = {"f", "female", "woman", "femake", "femail", "cis female", "female (cis)", "cis-female/femme",
         "trans woman", "trans-female", "female (trans)"}


def group_gender(text):
    """People typed their gender freely, in 49 spellings. Group them."""
    text = str(text).strip().lower()
    return "man" if text in MEN else "woman" if text in WOMEN else "other or unclear"


def load(path=SURVEY):
    """Return the cleaned answers and the target (1 = has sought treatment). No row is dropped."""
    data = pd.read_csv(path)
    target = (data.pop("treatment") == "Yes").astype(int)
    data["Gender"] = data["Gender"].map(group_gender)
    data["Age"] = data["Age"].where(data["Age"].between(15, 100))  # some typed ages like -1726
    data = data.drop(columns=["state"])  # only asked in the United States
    text = data.columns.drop("Age")
    data[text] = data[text].fillna("Not answered")
    return data, target


def build(model, data):
    """Prepare the answers for a model. Everything is learned from the training part only."""
    text = list(data.columns.drop("Age"))
    prepare = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore", min_frequency=10), text),
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), ["Age"]),
    )
    return make_pipeline(prepare, model)


MODELS = {
    "Always the same answer": DummyClassifier(strategy="most_frequent"),
    "Logistic regression": LogisticRegression(max_iter=2000, C=0.1),
    "Random forest": RandomForestClassifier(300, min_samples_leaf=3, random_state=0, n_jobs=-1),
    "SVM": SVC(),
}


def evaluate(data, target):
    """Return {model: (average accuracy, spread)} over 5 rounds of 5-fold testing."""
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
    scores = {name: cross_val_score(build(model, data), data, target, cv=folds) for name, model in MODELS.items()}
    return {name: (values.mean(), values.std()) for name, values in scores.items()}


if __name__ == "__main__":
    answers, sought = load()
    print(f"{len(answers)} people, {sought.mean():.1%} have sought treatment\n")
    for title, columns in {
        "Without the question that gives it away": answers.drop(columns=["work_interfere"]),
        "With it": answers,
    }.items():
        print(title)
        for name, (mean, spread) in evaluate(columns, sought).items():
            print(f"  {name:24}{mean:6.1%}  +/- {spread:.1%}")
        print()
