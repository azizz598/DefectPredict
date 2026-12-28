"""
Creation optionnelle de variables metier geometriques et de luminosite.
Projet : DefectPredict
Responsable : Hadil Mansour
"""

import numpy as np
import pandas as pd

DOMAIN_FEATURE_NAMES = [
    "Defect_Width",
    "Defect_Height",
    "BBox_Area",
    "Fill_Ratio",
    "Aspect_Ratio",
    "Mean_Luminosity",
    "Lum_Range",
    "Perimeter_Total",
]


def add_domain_features(X: pd.DataFrame) -> pd.DataFrame:
    """
    Ajoute 8 variables geometriques/luminosite a partir des 27 variables brutes.
    Compatible avec FunctionTransformer et 100 % deterministe (aucun apprentissage).
    """
    df = X.copy()
    width = np.maximum(df["X_Maximum"] - df["X_Minimum"], 0.0)
    height = np.maximum(df["Y_Maximum"] - df["Y_Minimum"], 0.0)
    bbox_area = width * height

    df["Defect_Width"] = width
    df["Defect_Height"] = height
    df["BBox_Area"] = bbox_area
    df["Fill_Ratio"] = df["Pixels_Areas"] / (bbox_area + 1.0)
    df["Aspect_Ratio"] = width / (height + 1.0)
    df["Mean_Luminosity"] = df["Sum_of_Luminosity"] / (df["Pixels_Areas"] + 1.0)
    df["Lum_Range"] = df["Maximum_of_Luminosity"] - df["Minimum_of_Luminosity"]
    df["Perimeter_Total"] = df["X_Perimeter"] + df["Y_Perimeter"]
    return df