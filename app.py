import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

TRAIN_URL = (
    "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"
)
PICKLE_PATH = Path(__file__).with_name("models.pickle")

@st.cache_resource
def load_bundle(stamp):
    del stamp
    with PICKLE_PATH.open("rb") as file:
        return pickle.load(file)


@st.cache_data
def load_train():
    train = pd.read_csv(TRAIN_URL)
    features = train.columns.drop("selling_price")
    train = train.drop_duplicates(subset=features, keep="first").reset_index(drop=True)
    train["max_power"] = train["max_power"].map(strip_end_ws)
    return train

MODELS = [
    ("ridge_log", "Гребневая, логарифм цены"),
    ("linreg", "Линейная"),
    ("scaled", "Линейная, масштаб"),
    ("lasso", "Lasso"),
    ("elastic", "Elastic Net"),
]

SHORT = {
    "year": "год",
    "km_driven": "пробег",
    "mileage": "расход",
    "engine": "объём",
    "max_power": "мощность",
    "torque": "момент",
    "seats": "места",
    "max_torque_rpm": "обороты",
    "year_sq": "год²",
}


def strip_end_ws(value):
    if pd.isna(value):
        return np.nan
    number = str(value).partition(" ")[0]
    
    return float(number) if number else np.nan


def short_name(name):
    if name in SHORT:
        return SHORT[name]

    prefix, _, rest = name.partition("_")
    if prefix == "seats" and rest:
        return f"{rest} мест"

    return rest or name


def ridge_matrix(bundle, data, columns):
    categories = data[list(bundle["cat_columns"])].copy()
    categories["seats"] = categories["seats"].astype(int)

    encoded = pd.DataFrame(
        bundle["encoder"].transform(categories),
        columns=bundle["encoder"].get_feature_names_out(bundle["cat_columns"]),
        index=data.index,
    )

    numeric = [name for name in bundle["ridge_columns"] if name in data.columns and name != "year_sq"]
    matrix = pd.concat([data[numeric], encoded], axis=1)
    matrix["year_sq"] = (matrix["year"] - bundle["year_mean"]) ** 2

    return matrix[list(columns)]


def scaled_matrix(bundle, data):
    columns = list(bundle["scaler"].feature_names_in_)
    scaled = bundle["scaler"].transform(data[columns])

    return pd.DataFrame(scaled, columns=columns, index=data.index)


def predict(bundle, key, data):
    model = bundle[key]
    if key == "ridge_log":
        return np.exp(model.predict(ridge_matrix(bundle, data, model.feature_names_in_)))
    if key in {"scaled", "lasso", "elastic"}:
        return model.predict(scaled_matrix(bundle, data))

    return model.predict(data[list(model.feature_names_in_)])


def coefficients(bundle, key):
    model = bundle[key]
    weights = pd.Series(np.asarray(model.coef_).ravel(), index=list(model.feature_names_in_))
    weights.index = weights.index.map(short_name)

    return weights

def categories(bundle):
    encoder = bundle["encoder"]
    return {name: list(values) for name, values in zip(encoder.feature_names_in_, encoder.categories_)}


def pick(options, preferred):
    values = list(options)
    return values.index(preferred) if preferred in values else 0


def draw(label, key, source, default):
    if isinstance(source, tuple):
        low, high, step = source
        limits = {"min_value": low, "value": default, "step": step, "key": key}
        if high is not None:
            limits["max_value"] = high
        return st.number_input(label, **limits)
    return st.selectbox(label, source, index=pick(source, default), key=key)


def one_car_frame(bundle):
    cats = categories(bundle)
    fields = [
        ("Марка", "name", cats["name"], "Hyundai"),
        ("Топливо", "fuel", cats["fuel"], "Diesel"),
        ("Коробка", "transmission", cats["transmission"], "Automatic"),
        ("Объём", "engine", (0.0, None, 50.0), 1582.0),
        ("Мощность", "max_power", (0.0, None, 1.0), 126.0),
        ("Места", "seats", cats["seats"], 5),
        ("Год", "year", (1983, 2020, 1), 2018),
        ("Пробег", "km_driven", (0, None, 1000), 45000),
        ("Продавец", "seller_type", cats["seller_type"], "Dealer"),
        ("Владелец", "owner", cats["owner"], "Second Owner"),
        ("Расход", "mileage", (0.0, None, 0.1), 21.4),
        ("Момент", "torque", (0.0, None, 1.0), 265.0),
        ("Обороты", "rpm", (0.0, None, 100.0), 2500.0),
    ]
    values = {}
    for start in range(0, len(fields), 6):
        row = fields[start:start + 6]
        for column, (label, key, source, default) in zip(st.columns(6), row):
            with column:
                values[key] = draw(label, key, source, default)
    values["max_torque_rpm"] = values.pop("rpm")
    values["seats"] = int(values["seats"])
    return pd.DataFrame([values])


def show_eda(train):
    price = train["selling_price"] / 1000
    figure, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes[0, 0].hist(price, bins=40, color="#4C78A8")
    axes[0, 0].set_title("Цена")
    axes[0, 1].hist(np.log(train["selling_price"]), bins=40, color="#F58518")
    axes[0, 1].set_title("log цены")
    axes[1, 0].scatter(train["max_power"], price, s=8, alpha=0.25, color="#4C78A8")
    axes[1, 0].set_title("Мощность")
    axes[1, 0].set_xlabel("л.с.")
    axes[1, 1].scatter(train["year"], price, s=8, alpha=0.25, color="#54A24B")
    axes[1, 1].set_title("Год")

    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)

    left, right = st.columns(2)
    
    for column, title, place in (("transmission", "Коробка", left), ("fuel", "Топливо", right)):
        summary = train.groupby(column)["selling_price"].median().sort_values() / 1000
        figure, axis = plt.subplots(figsize=(6, 3))
        axis.barh(summary.index.astype(str), summary.to_numpy(), color="#4C78A8")
        axis.set_title(title)
        figure.tight_layout()
        with place:
            st.pyplot(figure)
        plt.close(figure)


def show_weights(bundle, key, label):
    weights = coefficients(bundle, key)
    ordered = weights.reindex(weights.abs().sort_values(ascending=False).index)
    top = ordered.head(20).iloc[::-1]

    figure, axis = plt.subplots(figsize=(8, 6))
    colors = ["#E45756" if value < 0 else "#4C78A8" for value in top.to_numpy()]
    axis.barh(top.index.astype(str), top.to_numpy(), color=colors)
    axis.axvline(0, color="black", linewidth=0.6)
    axis.set_title(label)
    figure.tight_layout()

    st.pyplot(figure)
    plt.close(figure)
    st.dataframe(ordered.rename("вес").to_frame().round(4), width="stretch")


def show_prediction(bundle, key, raw):
    price = float(predict(bundle, key, raw)[0])
    st.metric("Стоимость", f"{price:,.0f}")


def main():
    st.set_page_config(page_title="Цена автомобиля", layout="wide")
    st.title("Цена автомобиля")

    if not PICKLE_PATH.exists():
        st.error("Рядом с app.py нет models.pickle.")
        st.stop()

    bundle = load_bundle(PICKLE_PATH.stat().st_mtime)
    labels = dict(MODELS)
    selected = st.sidebar.selectbox("Модель", list(labels), format_func=labels.get)
    charts, single, weights = st.tabs(["Графики", "Предсказание стоимости", "Веса"])

    with charts:
        show_eda(load_train())
    with single:
        show_prediction(bundle, selected, one_car_frame(bundle))
    with weights:
        show_weights(bundle, selected, labels[selected])


if __name__ == "__main__":
    main()
