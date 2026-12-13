# classify.py
# -*- coding: utf-8 -*-
"""
classify.py
------------------------------------------------------------------
用途：
1. 讀取 features.py 的特徵表與任務二版本 A／B 特徵清單。
2. 建立等級分類模型：A/B/C/D。
3. 支援直接分類、迴歸再分級、上月等級基準。
4. 輸出分類指標、混淆矩陣、115/11 等級預測。

任務二切分：
- 和任務一一致：訓練 ≤2017/12、測試 2018/01–2020/01、驗證 2023/03–2026/10。
- 疫情期不當訓練樣本，也不評估。
- 另保留原本 P 版 Excel 的切分作為對照。

版本 B：
- 加入同月其他機場資訊，屬於即時估計。
- 115/11 預測時這兩欄為空值，版本 B 不做 115/11 預測。
"""

import os
import warnings
import time
import pickle
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix

from common import (
    OUT_DIR,
    CITIES,
    RANDOM_STATE,
    P,
    TRAIN_END,
    TEST_START,
    TEST_END,
    COVID_START,
    COVID_END,
    VALID_START,
    LAST_OBS,
    FORECAST_MONTH,
    is_covid,
    label_class,
    classification_metrics,
    CLASS_ORDER,
)

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------
# 1. 讀取資料
# ------------------------------------------------------------------

def load_features():
    """
    讀取 features.py 的特徵表與任務二版本 A／B 特徵清單。
    """
    from features import build_features

    (
        long,
        wide_full,
        model_features,
        model_features_原始,
        task2_version_a_features,
        task2_version_a_features_原始,
        task2_version_b_features,
        task2_version_b_features_原始,
    ) = build_features()

    return (
        long,
        wide_full,
        task2_version_a_features,
        task2_version_a_features_原始,
        task2_version_b_features,
        task2_version_b_features_原始,
    )


# ------------------------------------------------------------------
# 2. 切分
# ------------------------------------------------------------------

def add_task2_split(long):
    """
    任務二切分：
    - 和任務一一致：train/test/valid
    - 原本 P 版 Excel 切分：train_P/valid_P/test_P
    """
    long = long.copy()

    def task1_split(month):
        if month <= TRAIN_END:
            return "train"
        if month <= TEST_END:
            return "test"
        if is_covid(month):
            return "skip"
        return "valid"

    def task2_p_split(month):
        if month <= P("2022-12"):
            return "train_P"
        if month <= P("2024-12"):
            return "valid_P"
        return "test_P"

    long["s2"] = long["date"].map(task1_split)
    long["s2_P"] = long["date"].map(task2_p_split)

    return long


# ------------------------------------------------------------------
# 3. 直接分類
# ------------------------------------------------------------------

def fit_logistic_regression(X_train, y_train):
    """
    多元邏輯斯迴歸。
    """
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    )
    model.fit(X_train, y_train)
    return model


def fit_random_forest_classifier(X_train, y_train):
    """
    隨機森林分類。
    """
    model = RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_classification(y_true, y_pred, previous_class):
    """
    計算分類指標與混淆矩陣。
    """
    metrics = classification_metrics(y_true, y_pred)

    changed_mask = y_true != previous_class
    changed_accuracy = np.mean(
        y_pred[changed_mask] == y_true[changed_mask]
    )

    confusion = pd.DataFrame(
        confusion_matrix(
            y_true,
            y_pred,
            labels=CLASS_ORDER,
        ),
        index=[f"實際{label}" for label in CLASS_ORDER],
        columns=[f"預測{label}" for label in CLASS_ORDER],
    )

    metrics["等級和上月不同的月份準確率"] = changed_accuracy

    return metrics, confusion


# ------------------------------------------------------------------
# 4. 迴歸再分級
# ------------------------------------------------------------------

def regression_to_class(four_model_average, long):
    """
    用 models.py 的四模型平均預測值，依門檻分級。
    """
    df = four_model_average[
        (four_model_average["模型"] == "四模型平均")
        & (four_model_average["驗證方式"] == "固定模型")
        & (four_model_average["h"] == 1)
    ]

    merged = long.merge(
        df[
            [
                "城市",
                "月份",
                "預測",
            ]
        ],
        left_on=["城市", "date"],
        right_on=["城市", "月份"],
        how="left",
    )

    merged["預測等級"] = merged["預測"].map(label_class)

    valid_count = merged[
        (merged["s2"] == "valid")
        & (~merged["date"].map(is_covid))
        & merged["預測等級"].notna()
    ].shape[0]

    test_count = merged[
        (merged["s2"] == "test")
        & (~merged["date"].map(is_covid))
        & merged["預測等級"].notna()
    ].shape[0]

    assert valid_count == 440, "驗證期不是 440 列"
    assert test_count == 250, "測試期不是 250 列"

    return merged


# ------------------------------------------------------------------
# 5. 建模主流程
# ------------------------------------------------------------------

def build_classification_models(
    long,
    task2_version_a_features,
    task2_version_a_features_原始,
    task2_version_b_features,
    task2_version_b_features_原始,
    four_model_average,
):
    """
    建立任務二分類模型。
    """
    results = []
    confusion_matrices = {}

    feature_sets = [
        ("版本A 替代版", task2_version_a_features),
        ("版本A 原始版", task2_version_a_features_原始),
        ("版本B 替代版", task2_version_b_features),
        ("版本B 原始版", task2_version_b_features_原始),
    ]

    for feature_version, features in feature_sets:
        # ----------------------------------------------------------
        # 評估測試期：用 s2 == "train" 訓練
        # ----------------------------------------------------------

        train = long[
            (long["s2"] == "train")
            & (~long["date"].map(is_covid))
            & long[features].notna().all(axis=1)
            & long["等級"].notna()
        ]

        X_train = train[features]
        y_train = train["等級"]

        logistic_model = fit_logistic_regression(X_train, y_train)
        rf_model = fit_random_forest_classifier(X_train, y_train)

        evaluation = long[
            (long["s2"] == "test")
            & (~long["date"].map(is_covid))
            & long[features].notna().all(axis=1)
            & long["等級"].notna()
        ]

        X_evaluation = evaluation[features]
        y_true = evaluation["等級"].values
        previous_class = evaluation["lag1等級"].values

        logistic_pred = logistic_model.predict(X_evaluation)
        rf_pred = rf_model.predict(X_evaluation)

        for model_name, prediction in [
            ("LogisticRegression", logistic_pred),
            ("RandomForest", rf_pred),
        ]:
            metrics, confusion = evaluate_classification(
                y_true,
                prediction,
                previous_class,
            )

            results.append(
                {
                    "切分": "任務一一致",
                    "特徵版本": feature_version,
                    "模型": model_name,
                    "集合": "測試期",
                    **metrics,
                }
            )

            confusion_matrices[
                ("任務一一致", feature_version, model_name, "測試期")
            ] = confusion

        # ----------------------------------------------------------
        # 評估驗證期：用 s2 in ["train", "test"] 訓練
        # ----------------------------------------------------------

        train = long[
            (
                long["s2"].isin(["train", "test"])
            )
            & (~long["date"].map(is_covid))
            & long[features].notna().all(axis=1)
            & long["等級"].notna()
        ]

        X_train = train[features]
        y_train = train["等級"]

        logistic_model = fit_logistic_regression(X_train, y_train)
        rf_model = fit_random_forest_classifier(X_train, y_train)

        evaluation = long[
            (long["s2"] == "valid")
            & (~long["date"].map(is_covid))
            & long[features].notna().all(axis=1)
            & long["等級"].notna()
        ]

        X_evaluation = evaluation[features]
        y_true = evaluation["等級"].values
        previous_class = evaluation["lag1等級"].values

        logistic_pred = logistic_model.predict(X_evaluation)
        rf_pred = rf_model.predict(X_evaluation)

        for model_name, prediction in [
            ("LogisticRegression", logistic_pred),
            ("RandomForest", rf_pred),
        ]:
            metrics, confusion = evaluate_classification(
                y_true,
                prediction,
                previous_class,
            )

            results.append(
                {
                    "切分": "任務一一致",
                    "特徵版本": feature_version,
                    "模型": model_name,
                    "集合": "驗證期",
                    **metrics,
                }
            )

            confusion_matrices[
                ("任務一一致", feature_version, model_name, "驗證期")
            ] = confusion

    # --------------------------------------------------------------
    # 迴歸再分級
    # --------------------------------------------------------------

    merged = regression_to_class(four_model_average, long)

    for split_name, split_value in [
        ("測試期", "test"),
        ("驗證期", "valid"),
    ]:
        evaluation = merged[
            (merged["s2"] == split_value)
            & (~merged["date"].map(is_covid))
            & merged["預測等級"].notna()
            & merged["等級"].notna()
        ]

        y_true = evaluation["等級"].values
        y_pred = evaluation["預測等級"].values
        previous_class = evaluation["lag1等級"].values

        metrics, confusion = evaluate_classification(
            y_true,
            y_pred,
            previous_class,
        )

        results.append(
            {
                "切分": "任務一一致",
                "特徵版本": "無",
                "模型": "迴歸再分級",
                "集合": split_name,
                **metrics,
            }
        )

        confusion_matrices[
            ("任務一一致", "無", "迴歸再分級", split_name)
        ] = confusion

    # --------------------------------------------------------------
    # 基準：上月等級
    # --------------------------------------------------------------

    for split_name, split_value in [
        ("測試期", "test"),
        ("驗證期", "valid"),
    ]:
        evaluation = long[
            (long["s2"] == split_value)
            & (~long["date"].map(is_covid))
            & long["等級"].notna()
            & long["lag1等級"].notna()
        ]

        y_true = evaluation["等級"].values
        y_pred = evaluation["lag1等級"].values
        previous_class = evaluation["lag1等級"].values

        metrics, confusion = evaluate_classification(
            y_true,
            y_pred,
            previous_class,
        )

        results.append(
            {
                "切分": "任務一一致",
                "特徵版本": "無",
                "模型": "上月等級",
                "集合": split_name,
                **metrics,
            }
        )

        confusion_matrices[
            ("任務一一致", "無", "上月等級", split_name)
        ] = confusion

    # --------------------------------------------------------------
    # 原本 P 版切分對照
    # --------------------------------------------------------------

    for feature_version, features in feature_sets:
        train = long[
            (long["s2_P"] == "train_P")
            & (~long["date"].map(is_covid))
            & long[features].notna().all(axis=1)
            & long["等級"].notna()
        ]

        X_train = train[features]
        y_train = train["等級"]

        logistic_model = fit_logistic_regression(X_train, y_train)
        rf_model = fit_random_forest_classifier(X_train, y_train)

        for split_name, split_value in [
            ("驗證期", "valid_P"),
            ("測試期", "test_P"),
        ]:
            evaluation = long[
                (long["s2_P"] == split_value)
                & (~long["date"].map(is_covid))
                & long[features].notna().all(axis=1)
                & long["等級"].notna()
            ]

            X_evaluation = evaluation[features]
            y_true = evaluation["等級"].values
            previous_class = evaluation["lag1等級"].values

            logistic_pred = logistic_model.predict(X_evaluation)
            rf_pred = rf_model.predict(X_evaluation)

            for model_name, prediction in [
                ("LogisticRegression", logistic_pred),
                ("RandomForest", rf_pred),
            ]:
                metrics, confusion = evaluate_classification(
                    y_true,
                    prediction,
                    previous_class,
                )

                results.append(
                    {
                        "切分": "原本P版切分",
                        "特徵版本": feature_version,
                        "模型": model_name,
                        "集合": split_name,
                        **metrics,
                    }
                )

                confusion_matrices[
                    ("原本P版切分", feature_version, model_name, split_name)
                ] = confusion

    return pd.DataFrame(results), confusion_matrices


# ------------------------------------------------------------------
# 6. 115/11 等級預測
# ------------------------------------------------------------------

def forecast_next_month_class(
    long,
    task2_version_a_features,
    task2_version_a_features_原始,
    models_output,
):
    """
    115/11 等級預測：
    版本 A 直接分類＋迴歸再分級。
    """
    results = []

    forecast = models_output["forecast"]

    for feature_version, features in [
        ("版本A 替代版", task2_version_a_features),
        ("版本A 原始版", task2_version_a_features_原始),
    ]:
        train = long[
            (
                (long["date"] <= LAST_OBS)
                & (~long["date"].map(is_covid))
                & long[features].notna().all(axis=1)
                & long["等級"].notna()
            )
        ]

        X_train = train[features]
        y_train = train["等級"]

        rf_model = fit_random_forest_classifier(X_train, y_train)

        current = long[
            (long["date"] == FORECAST_MONTH)
            & long[features].notna().all(axis=1)
        ]

        X_current = current[features]

        prediction = rf_model.predict(X_current)
        probability = rf_model.predict_proba(X_current)

        probability_df = pd.DataFrame(
            probability,
            columns=rf_model.classes_,
        )

        for i, (_, row) in enumerate(current.iterrows()):
            city = row["城市"]

            four_model = forecast[
                forecast["城市"] == city
            ]

            regression_class = four_model["等級"].iloc[0]

            results.append(
                {
                    "城市": city,
                    "特徵版本": feature_version,
                    "RF預測等級": prediction[i],
                    "機率A": probability_df.iloc[i]["A"],
                    "機率B": probability_df.iloc[i]["B"],
                    "機率C": probability_df.iloc[i]["C"],
                    "機率D": probability_df.iloc[i]["D"],
                    "迴歸再分級等級": regression_class,
                }
            )

    return pd.DataFrame(results)


# ------------------------------------------------------------------
# 7. 主程式
# ------------------------------------------------------------------

if __name__ == "__main__":
    start_time = time.time()

    (
        long,
        wide_full,
        task2_version_a_features,
        task2_version_a_features_原始,
        task2_version_b_features,
        task2_version_b_features_原始,
    ) = load_features()

    long = add_task2_split(long)

    with open(
        os.path.join(OUT_DIR, "models_output.pkl"),
        "rb",
    ) as file:
        models_output = pickle.load(file)

    four_model_average = models_output["all_results"]

    results, confusion_matrices = build_classification_models(
        long,
        task2_version_a_features,
        task2_version_a_features_原始,
        task2_version_b_features,
        task2_version_b_features_原始,
        four_model_average,
    )

    forecast = forecast_next_month_class(
        long,
        task2_version_a_features,
        task2_version_a_features_原始,
        models_output,
    )

    output = {
        "results": results,
        "confusion_matrices": confusion_matrices,
        "forecast": forecast,
    }

    with open(
        os.path.join(OUT_DIR, "classify_output.pkl"),
        "wb",
    ) as file:
        pickle.dump(output, file)

    validation = results[
        (results["切分"] == "任務一一致")
        & (results["集合"] == "驗證期")
    ]

    print(validation[
        [
            "特徵版本",
            "模型",
            "準確率",
            "Macro F1",
        ]
    ])

    print("混淆矩陣數量：", len(confusion_matrices))
    print("總執行時間：", time.time() - start_time, "秒")