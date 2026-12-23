"""Recette de préprocesseur scikit-learn (NON ajusté) pour les modèles de DefectPredict.

Pourquoi ici et pas dans prepare.py ?
  L'imputation (médiane) et la standardisation (moyenne, écart-type) APPRENNENT des
  statistiques. Si on les calculait sur tout le dataset avant le split, le test
  "fuirait" dans le train (data leakage). On fournit donc la recette, et elle doit
  être ajustée avec .fit(X_train) uniquement, idéalement dans un Pipeline avec le modèle :

      from sklearn.pipeline import Pipeline
      pipe = Pipeline([("prep", build_preprocessor_from_params()), ("model", ...)])
      pipe.fit(X_train, y_train)   # la médiane/moyenne/écart-type viennent du train seul
      pipe.predict(X_test)

  Le choix du modèle, et de l'utilisation ou non de ce préprocesseur, appartient à
  l'équipe ML (Hadil). Les modèles à arbres n'ont pas besoin de standardisation.
"""
from pathlib import Path

import numpy as np
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.data.schema import BINARY_FEATURES, CONTINUOUS_FEATURES

ROOT = Path(__file__).resolve().parents[2]


def build_preprocessor(features: list[str], log_features: list[str] | None = None,
                       impute_strategy: str = "median", scale: bool = True) -> ColumnTransformer:
    log_features = [f for f in (log_features or []) if f in features]
    other_cont = [f for f in CONTINUOUS_FEATURES if f in features and f not in log_features]
    binary = [f for f in BINARY_FEATURES if f in features]

    def numeric(log: bool) -> Pipeline:
        steps = [("impute", SimpleImputer(strategy=impute_strategy))]
        if log:
            steps.append(("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
        if scale:
            steps.append(("scale", StandardScaler()))
        return Pipeline(steps)

    transformers = []
    if log_features:
        transformers.append(("log_num", numeric(True), log_features))
    if other_cont:
        transformers.append(("num", numeric(False), other_cont))
    if binary:
        transformers.append(("bin", SimpleImputer(strategy="most_frequent"), binary))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def build_preprocessor_from_params(features: list[str] | None = None,
                                   params_file: Path = ROOT / "params.yaml") -> ColumnTransformer:
    params = yaml.safe_load(params_file.read_text(encoding="utf-8"))
    pp, dropped = params["preprocessing"], params["cleaning"]["drop_features"]
    feats = features or [f for f in CONTINUOUS_FEATURES + BINARY_FEATURES if f not in dropped]
    return build_preprocessor(feats, pp["log_features"], pp["impute_strategy"], pp["scale"])
