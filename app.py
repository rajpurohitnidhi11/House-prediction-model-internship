"""
SmartEstate AI – Intelligent House Price Prediction & Real Estate Analytics System
----------------------------------------------------------------------------------
A production-structured Streamlit web application that trains and evaluates multiple
Scikit-learn regression pipelines on Housing.csv (or any user-uploaded CSV dataset),
saves the best model with Joblib, and provides interactive house price predictions,
data analytics, model diagnostics, and dataset exploration.
"""

from pathlib import Path
import hashlib
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


# ---------------------------------------------------------------------------
# Configuration & Theme Palette (Matched to .streamlit/config.toml)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Housing.csv"
MODEL_PATH = BASE_DIR / "smartestate_model.joblib"

CHART_BG = "#151F32"
CHART_TEXT = "#E2E8F0"
CHART_GRID = "#24324A"
PRIMARY_COLOR = "#00C49A"    # Emerald Teal
ACCENT_COLOR = "#38BDF8"     # Sky Cyan
SECONDARY_COLOR = "#F59E0B"  # Warm Amber
PURPLE_COLOR = "#A78BFA"     # Soft Violet

plt.rcParams.update(
    {
        "figure.facecolor": CHART_BG,
        "axes.facecolor": CHART_BG,
        "axes.edgecolor": CHART_GRID,
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": CHART_GRID,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "text.color": CHART_TEXT,
        "axes.labelcolor": CHART_TEXT,
        "xtick.color": CHART_TEXT,
        "ytick.color": CHART_TEXT,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.facecolor": "#0B1120",
        "legend.edgecolor": CHART_GRID,
        "legend.labelcolor": CHART_TEXT,
    }
)


# ---------------------------------------------------------------------------
# Data Loading, Validation & Schema Inference
# ---------------------------------------------------------------------------
@st.cache_data
def load_default_dataset(csv_path: Path) -> pd.DataFrame:
    """Load the default Housing.csv dataset."""
    return pd.read_csv(csv_path)


def compute_df_signature(df: pd.DataFrame, target_col: str) -> str:
    """Compute a deterministic hash for caching trained models per dataset & target."""
    sample_bytes = pd.util.hash_pandas_object(df, index=True).values.tobytes()
    return hashlib.md5(sample_bytes + target_col.encode("utf-8")).hexdigest()


def infer_feature_types(df: pd.DataFrame, target_col: str) -> tuple[list[str], list[str]]:
    """Infer numeric and categorical feature columns excluding the target column."""
    feature_cols = [c for c in df.columns if c != target_col]
    numeric_features = [
        c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])
    ]
    categorical_features = [
        c for c in feature_cols if c not in numeric_features
    ]
    return numeric_features, categorical_features


def build_preprocessor(
    numeric_features: list[str], categorical_features: list[str]
) -> ColumnTransformer:
    """Create a leak-free ColumnTransformer with imputation, scaling, and one-hot encoding."""
    transformers = []
    if numeric_features:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, numeric_features))

    if categorical_features:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore")),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_features))

    return ColumnTransformer(transformers=transformers)


# ---------------------------------------------------------------------------
# Model Training, Evaluation & Persistence
# ---------------------------------------------------------------------------
@st.cache_resource
def train_and_evaluate_models(
    df: pd.DataFrame, target_col: str, _dataset_sig: str
) -> dict:
    """
    Split the dataset, train four regression pipelines without data leakage,
    evaluate on the held-out test set, and persist the best model using Joblib.
    """
    clean_df = df.dropna(subset=[target_col]).copy()
    numeric_features, categorical_features = infer_feature_types(clean_df, target_col)
    all_features = numeric_features + categorical_features

    X = clean_df[all_features].copy()
    y = clean_df[target_col].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    candidate_models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(
            max_depth=6, min_samples_leaf=5, random_state=42
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200, max_depth=12, random_state=42
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42
        ),
    }

    results = []
    trained_pipelines = {}
    predictions_by_model = {}

    for model_name, estimator in candidate_models.items():
        pipeline = Pipeline(
            steps=[
                (
                    "preprocessor",
                    build_preprocessor(numeric_features, categorical_features),
                ),
                ("regressor", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        r2 = float(r2_score(y_test, y_pred))
        mae = float(mean_absolute_error(y_test, y_pred))
        rmse = float(root_mean_squared_error(y_test, y_pred))

        results.append(
            {
                "Model": model_name,
                "R² Score": r2,
                "MAE": mae,
                "RMSE": rmse,
            }
        )
        trained_pipelines[model_name] = pipeline
        predictions_by_model[model_name] = y_pred

    results_df = (
        pd.DataFrame(results)
        .sort_values(by="R² Score", ascending=False)
        .reset_index(drop=True)
    )

    best_model_name = str(results_df.loc[0, "Model"])
    best_pipeline = trained_pipelines[best_model_name]

    # Save the best trained pipeline to disk with Joblib
    joblib.dump(best_pipeline, MODEL_PATH)

    return {
        "results_df": results_df,
        "best_model_name": best_model_name,
        "best_r2": float(results_df.loc[0, "R² Score"]),
        "best_mae": float(results_df.loc[0, "MAE"]),
        "best_rmse": float(results_df.loc[0, "RMSE"]),
        "y_test": y_test.to_numpy(),
        "y_pred_best": predictions_by_model[best_model_name],
        "predictions_by_model": predictions_by_model,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "all_features": all_features,
    }


def load_saved_model() -> Pipeline:
    """Load the persisted Joblib ML pipeline from disk."""
    return joblib.load(MODEL_PATH)


def format_currency(amount: float) -> str:
    """Format numeric price values cleanly with comma separators."""
    return f"₹ {amount:,.0f}"


def shorten_model_name(name: str) -> str:
    """Shorten long regressor names for compact KPI cards."""
    return (
        name.replace(" Regressor", "")
        .replace("Gradient Boosting", "Grad. Boosting")
    )


# ---------------------------------------------------------------------------
# Page Renderers
# ---------------------------------------------------------------------------
def render_home_dashboard(
    df: pd.DataFrame, target_col: str, dataset_name: str, model_info: dict
) -> None:
    """Render the Home Dashboard page."""
    st.title("SmartEstate AI")
    st.subheader("Intelligent House Price Prediction & Real Estate Analytics System")
    st.write(
        f"Active dataset: **`{dataset_name}`** — End-to-end Machine Learning valuation "
        "powered by Scikit-learn pipelines and Joblib model persistence."
    )

    st.divider()

    # Row 1: Primary Price KPIs
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Properties", f"{len(df):,}", border=True)
    col2.metric(f"Average {target_col.title()}", format_currency(df[target_col].mean()), border=True)
    col3.metric(f"Minimum {target_col.title()}", format_currency(df[target_col].min()), border=True)
    col4.metric(f"Maximum {target_col.title()}", format_currency(df[target_col].max()), border=True)

    # Row 2: Secondary Market & Model KPIs
    col5, col6, col7, col8 = st.columns(4)
    col5.metric(f"Median {target_col.title()}", format_currency(df[target_col].median()), border=True)
    if "area" in df.columns and pd.api.types.is_numeric_dtype(df["area"]):
        col6.metric("Average Area (sq. ft.)", f"{df['area'].mean():,.0f}", border=True)
    else:
        col6.metric("Input Features", f"{len(model_info['all_features'])}", border=True)
    col7.metric("Best ML Model", shorten_model_name(model_info["best_model_name"]), border=True)
    col8.metric("Test R² Score", f"{model_info['best_r2']:.4f}", border=True)

    st.divider()

    left_col, right_col = st.columns([1.2, 1])

    with left_col:
        with st.container(border=True):
            st.subheader("Dataset & Pipeline Overview")
            st.write(
                f"- **Active Dataset:** `{dataset_name}` ({df.shape[0]:,} rows × {df.shape[1]} columns)\n"
                f"- **Target Column:** `{target_col}`\n"
                f"- **Feature Breakdown:** {len(model_info['numeric_features'])} numeric, "
                f"{len(model_info['categorical_features'])} categorical\n"
                f"- **Data Quality:** {int(df.isnull().sum().sum())} missing values, "
                f"{int(df.duplicated().sum())} duplicate rows\n"
                f"- **Train / Test Split:** {model_info['train_size']:,} train (80%) / "
                f"{model_info['test_size']:,} test (20%) with zero data leakage"
            )

    with right_col:
        with st.container(border=True):
            if "furnishingstatus" in df.columns:
                st.subheader("Top Market Snapshot (Furnishing)")
                summary = (
                    df.groupby("furnishingstatus")[target_col]
                    .agg(["count", "mean"])
                    .rename(columns={"count": "Properties", "mean": "Avg Price"})
                )
                summary["Avg Price"] = summary["Avg Price"].map(format_currency)
                st.dataframe(summary, width="stretch")
            elif model_info["categorical_features"]:
                first_cat = model_info["categorical_features"][0]
                st.subheader(f"Market Snapshot ({first_cat})")
                summary = (
                    df.groupby(first_cat)[target_col]
                    .agg(["count", "mean"])
                    .rename(columns={"count": "Properties", "mean": "Avg Price"})
                )
                summary["Avg Price"] = summary["Avg Price"].map(format_currency)
                st.dataframe(summary, width="stretch")
            else:
                st.subheader("Top Numeric Correlations")
                corrs = df[model_info["numeric_features"]].corrwith(df[target_col]).sort_values(ascending=False)
                st.dataframe(corrs.to_frame("Correlation").round(3), width="stretch")

    st.info(
        "Tip: Use **Upload New Dataset (CSV)** in the sidebar anytime to train and evaluate "
        "SmartEstate AI on your own real estate CSV file."
    )


def render_prediction_page(
    df: pd.DataFrame, target_col: str, model_info: dict
) -> None:
    """Render the interactive House Price Prediction page dynamically for any dataset."""
    st.title("House Price Prediction")
    st.write(
        f"Enter property specifications below to generate a real-time valuation using the "
        f"trained **{model_info['best_model_name']}** pipeline saved via Joblib."
    )
    st.divider()

    all_features = model_info["all_features"]
    numeric_features = set(model_info["numeric_features"])

    user_inputs = {}

    with st.form("prediction_form"):
        st.subheader("Property Specifications")
        cols = st.columns(3)

        for idx, feat in enumerate(all_features):
            col = cols[idx % 3]
            label = feat.replace("_", " ").title()

            with col:
                if feat in numeric_features:
                    series = df[feat].dropna()
                    unique_vals = sorted(series.unique().tolist())
                    is_discrete = pd.api.types.is_integer_dtype(series) and len(unique_vals) <= 12

                    if is_discrete:
                        default_idx = len(unique_vals) // 2
                        user_inputs[feat] = st.selectbox(
                            label,
                            options=unique_vals,
                            index=default_idx,
                        )
                    else:
                        min_v = float(series.min())
                        max_v = float(series.max() * 1.5) if series.max() > 0 else float(series.max() + 100)
                        med_v = float(series.median())
                        if pd.api.types.is_integer_dtype(series):
                            user_inputs[feat] = st.number_input(
                                label,
                                min_value=int(min_v),
                                max_value=int(max(max_v, min_v + 1)),
                                value=int(med_v),
                                step=100 if max_v > 500 else 1,
                            )
                        else:
                            user_inputs[feat] = st.number_input(
                                label,
                                min_value=min_v,
                                max_value=max(max_v, min_v + 1.0),
                                value=med_v,
                            )
                else:
                    options = df[feat].dropna().astype(str).unique().tolist()
                    user_inputs[feat] = st.selectbox(label, options=options)

        submitted = st.form_submit_button("Predict Price", type="primary", width="stretch")

    if submitted:
        input_record = pd.DataFrame([user_inputs])
        saved_pipeline = load_saved_model()
        predicted_price = float(saved_pipeline.predict(input_record)[0])

        avg_price = float(df[target_col].mean())
        diff_pct = ((predicted_price - avg_price) / avg_price) * 100.0 if avg_price else 0.0

        st.divider()
        st.subheader("Valuation Result")

        with st.container(border=True):
            res_c1, res_c2, res_c3 = st.columns(3)
            res_c1.metric(
                f"Estimated {target_col.title()}",
                format_currency(predicted_price),
                delta=f"{diff_pct:+.1f}% vs market avg",
            )
            if "area" in user_inputs and float(user_inputs["area"]) > 0:
                price_per_sqft = predicted_price / float(user_inputs["area"])
                res_c2.metric("Estimated Price / sq. ft.", format_currency(price_per_sqft))
            else:
                res_c2.metric("Dataset Avg Price", format_currency(avg_price))
            res_c3.metric("Model Used", shorten_model_name(model_info["best_model_name"]))

        st.success(
            f"Prediction complete: The estimated value is **{format_currency(predicted_price)}**."
        )

        with st.container(border=True):
            st.subheader("Selected Property Details")
            display_df = input_record.T.rename(columns={0: "Selected Value"}).astype(str)
            display_df.index.name = "Feature"
            st.dataframe(display_df, width="stretch")


def render_analytics_page(
    df: pd.DataFrame, target_col: str, model_info: dict
) -> None:
    """Render the Data Analytics page with theme-matched Matplotlib visualizations."""
    st.title("Data Analytics")
    st.write("Explore pricing distributions, feature relationships, and correlation patterns.")
    st.divider()

    num_features = model_info["numeric_features"]
    cat_features = model_info["categorical_features"]

    # Row 1: Target Distribution & Area (or top numeric feature) vs Target
    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.subheader(f"{target_col.title()} Distribution")
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            prices_m = df[target_col] / 1e6
            ax.hist(prices_m, bins=25, color=ACCENT_COLOR, edgecolor=CHART_BG, alpha=0.9)
            ax.axvline(prices_m.mean(), color=SECONDARY_COLOR, linestyle="--", linewidth=1.8, label=f"Mean: ₹{prices_m.mean():.2f}M")
            ax.axvline(prices_m.median(), color=PRIMARY_COLOR, linestyle=":", linewidth=2.0, label=f"Median: ₹{prices_m.median():.2f}M")
            ax.set_xlabel(f"{target_col.title()} (Millions ₹)")
            ax.set_ylabel("Number of Properties")
            ax.set_title(f"Distribution of {target_col.title()}")
            ax.legend()
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with col2:
        with st.container(border=True):
            x_feat = "area" if "area" in num_features else (num_features[0] if num_features else None)
            if x_feat:
                st.subheader(f"{x_feat.title()} vs. {target_col.title()}")
                fig, ax = plt.subplots(figsize=(6.5, 4.2))
                if "furnishingstatus" in cat_features:
                    for status, color in zip(
                        ["furnished", "semi-furnished", "unfurnished"],
                        [PRIMARY_COLOR, ACCENT_COLOR, SECONDARY_COLOR],
                    ):
                        subset = df[df["furnishingstatus"] == status]
                        ax.scatter(
                            subset[x_feat],
                            subset[target_col] / 1e6,
                            alpha=0.72,
                            s=34,
                            color=color,
                            label=status.title(),
                        )
                else:
                    ax.scatter(df[x_feat], df[target_col] / 1e6, alpha=0.72, s=34, color=PRIMARY_COLOR, label="Properties")

                valid = df[[x_feat, target_col]].dropna()
                if len(valid) > 2:
                    z = np.polyfit(valid[x_feat], valid[target_col] / 1e6, 1)
                    p = np.poly1d(z)
                    x_line = np.linspace(valid[x_feat].min(), valid[x_feat].max(), 100)
                    ax.plot(x_line, p(x_line), color="#F8FAFC", linestyle="--", linewidth=1.5, label="Trend")

                ax.set_xlabel(f"{x_feat.title()}")
                ax.set_ylabel(f"{target_col.title()} (Millions ₹)")
                ax.set_title(f"{x_feat.title()} vs. {target_col.title()}")
                ax.legend()
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

    # Row 2: Bedrooms & Bathrooms (or discrete features)
    col3, col4 = st.columns(2)

    with col3:
        with st.container(border=True):
            feat_a = "bedrooms" if "bedrooms" in df.columns else (num_features[1] if len(num_features) > 1 else None)
            if feat_a:
                st.subheader(f"{feat_a.title()} Distribution & Avg Price")
                stats = df.groupby(feat_a)[target_col].agg(["count", "mean"])
                fig, ax1 = plt.subplots(figsize=(6.5, 4.2))
                bars = ax1.bar(stats.index.astype(str), stats["count"], color=PRIMARY_COLOR, alpha=0.88)
                ax1.set_xlabel(feat_a.title())
                ax1.set_ylabel("Property Count", color=PRIMARY_COLOR)
                ax2 = ax1.twinx()
                ax2.plot(stats.index.astype(str), stats["mean"] / 1e6, color=SECONDARY_COLOR, marker="o", linewidth=2)
                ax2.set_ylabel("Avg Price (Millions ₹)", color=SECONDARY_COLOR)
                ax2.grid(False)
                ax1.set_title(f"{feat_a.title()}: Volume vs. Average Price")
                for bar in bars:
                    h = bar.get_height()
                    ax1.annotate(f"{int(h)}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=8)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

    with col4:
        with st.container(border=True):
            feat_b = "bathrooms" if "bathrooms" in df.columns else (num_features[2] if len(num_features) > 2 else None)
            if feat_b:
                st.subheader(f"{feat_b.title()} Distribution & Avg Price")
                stats = df.groupby(feat_b)[target_col].agg(["count", "mean"])
                fig, ax1 = plt.subplots(figsize=(6.5, 4.2))
                bars = ax1.bar(stats.index.astype(str), stats["count"], color=ACCENT_COLOR, alpha=0.88)
                ax1.set_xlabel(feat_b.title())
                ax1.set_ylabel("Property Count", color=ACCENT_COLOR)
                ax2 = ax1.twinx()
                ax2.plot(stats.index.astype(str), stats["mean"] / 1e6, color=SECONDARY_COLOR, marker="s", linewidth=2)
                ax2.set_ylabel("Avg Price (Millions ₹)", color=SECONDARY_COLOR)
                ax2.grid(False)
                ax1.set_title(f"{feat_b.title()}: Volume vs. Average Price")
                for bar in bars:
                    h = bar.get_height()
                    ax1.annotate(f"{int(h)}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=8)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

    # Row 3: Furnishing / Categorical Analysis & Correlation Heatmap
    col5, col6 = st.columns(2)

    with col5:
        with st.container(border=True):
            cat_feat = "furnishingstatus" if "furnishingstatus" in cat_features else (cat_features[0] if cat_features else None)
            if cat_feat:
                st.subheader(f"{cat_feat.title()} Analysis")
                cat_stats = df.groupby(cat_feat)[target_col].mean().sort_values(ascending=False) / 1e6
                bar_colors = [PRIMARY_COLOR, ACCENT_COLOR, SECONDARY_COLOR, PURPLE_COLOR][: len(cat_stats)]
                fig, ax = plt.subplots(figsize=(6.5, 4.2))
                bars = ax.bar(cat_stats.index.astype(str).str.title(), cat_stats.values, color=bar_colors)
                ax.set_xlabel(cat_feat.title())
                ax.set_ylabel("Average Price (Millions ₹)")
                ax.set_title(f"Average {target_col.title()} by {cat_feat.title()}")
                for bar in bars:
                    h = bar.get_height()
                    ax.annotate(f"₹{h:.2f}M", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=9, fontweight="bold")
                ax.set_ylim(0, cat_stats.max() * 1.18)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.info("No categorical features available in this dataset for category breakdown.")

    with col6:
        with st.container(border=True):
            st.subheader("Numeric Feature Correlation Heatmap")
            num_cols = [target_col] + num_features[:7]
            corr = df[num_cols].corr()
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            im = ax.imshow(corr.values, cmap="YlGnBu", vmin=-0.2, vmax=1.0)
            ax.set_xticks(range(len(num_cols)))
            ax.set_yticks(range(len(num_cols)))
            ax.set_xticklabels(num_cols, rotation=30, ha="right")
            ax.set_yticklabels(num_cols)
            ax.set_title("Correlation Matrix")
            ax.grid(False)
            for i in range(len(num_cols)):
                for j in range(len(num_cols)):
                    val = corr.values[i, j]
                    text_color = "#0B1120" if val > 0.35 else "#F8FAFC"
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=9, fontweight="bold")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    # Property-Related Insights
    with st.container(border=True):
        st.subheader("Property-Related Market Insights")
        if {"area", "airconditioning", "prefarea"}.issubset(df.columns):
            ac_yes = df[df["airconditioning"] == "yes"][target_col].mean()
            ac_no = df[df["airconditioning"] == "no"][target_col].mean()
            pref_yes = df[df["prefarea"] == "yes"][target_col].mean()
            pref_no = df[df["prefarea"] == "no"][target_col].mean()
            area_corr = df["area"].corr(df[target_col])

            i1, i2, i3 = st.columns(3)
            i1.metric("Area–Price Correlation", f"{area_corr:.3f}")
            i2.metric("AC Premium", format_currency(ac_yes - ac_no))
            i3.metric("Preferred Area Premium", format_currency(pref_yes - pref_no))
        elif num_features:
            top_corr_feat = max(num_features, key=lambda c: abs(df[c].corr(df[target_col])))
            st.write(
                f"Strongest linear numeric driver of `{target_col}`: **`{top_corr_feat}`** "
                f"(Pearson r = `{df[top_corr_feat].corr(df[target_col]):.3f}`)."
            )


def render_model_performance_page(model_info: dict) -> None:
    """Render the Model Performance & Comparison page."""
    st.title("Model Performance")
    st.write(
        "All candidate regression pipelines are evaluated on the same held-out 20% test split "
        f"({model_info['test_size']} properties) using identical preprocessing inside each pipeline."
    )
    st.divider()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected Best Model", shorten_model_name(model_info["best_model_name"]), border=True)
    c2.metric("Test R² Score", f"{model_info['best_r2']:.4f}", border=True)
    c3.metric("Mean Absolute Error (MAE)", format_currency(model_info["best_mae"]), border=True)
    c4.metric("Root Mean Squared Error (RMSE)", format_currency(model_info["best_rmse"]), border=True)

    st.divider()

    col_left, col_right = st.columns([1.05, 1])

    with col_left:
        with st.container(border=True):
            st.subheader("Model Comparison Results")
            display_results = model_info["results_df"].copy()
            display_results["R² Score"] = display_results["R² Score"].map(lambda v: f"{v:.4f}")
            display_results["MAE"] = display_results["MAE"].map(format_currency)
            display_results["RMSE"] = display_results["RMSE"].map(format_currency)
            st.dataframe(display_results, width="stretch", hide_index=True)

            raw_df = model_info["results_df"]
            fig, ax = plt.subplots(figsize=(6.5, 3.8))
            short_names = [m.replace(" Regressor", "") for m in raw_df["Model"]]
            colors = [PRIMARY_COLOR if i == 0 else ACCENT_COLOR for i in range(len(raw_df))]
            bars = ax.barh(short_names[::-1], raw_df["R² Score"].values[::-1], color=colors[::-1])
            ax.set_xlabel("Test R² Score (Higher is Better)")
            ax.set_title("Regression Model Comparison (R² Score)")
            ax.set_xlim(min(0, raw_df["R² Score"].min() - 0.1), max(raw_df["R² Score"].max() * 1.18, 0.8))
            for bar in bars:
                w = bar.get_width()
                ax.annotate(f"{w:.4f}", (w + 0.01, bar.get_y() + bar.get_height() / 2), va="center", fontsize=9, fontweight="bold")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with col_right:
        with st.container(border=True):
            st.subheader("Actual vs. Predicted House Prices")
            y_test = model_info["y_test"] / 1e6
            y_pred = model_info["y_pred_best"] / 1e6

            fig, ax = plt.subplots(figsize=(6.5, 5.2))
            ax.scatter(y_test, y_pred, alpha=0.78, color=PRIMARY_COLOR, edgecolors="#0B1120", linewidth=0.5, s=48, label="Test Properties")
            min_val = min(y_test.min(), y_pred.min())
            max_val = max(y_test.max(), y_pred.max())
            ax.plot([min_val, max_val], [min_val, max_val], color=SECONDARY_COLOR, linestyle="--", linewidth=2, label="Ideal Fit (Actual = Predicted)")
            ax.set_xlabel("Actual Price (Millions ₹)")
            ax.set_ylabel("Predicted Price (Millions ₹)")
            ax.set_title(f"Actual vs. Predicted ({model_info['best_model_name']})")
            ax.legend()
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)


def render_dataset_explorer_page(
    df: pd.DataFrame, target_col: str, dataset_name: str
) -> None:
    """Render the Dataset Explorer page."""
    st.title("Dataset Explorer")
    st.write(f"Inspect `{dataset_name}` dimensions, column schema, and individual property records.")
    st.divider()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows (Properties)", f"{df.shape[0]:,}", border=True)
    c2.metric("Columns", f"{df.shape[1]}", border=True)
    c3.metric("Missing Values", f"{int(df.isnull().sum().sum())}", border=True)
    c4.metric("Duplicate Rows", f"{int(df.duplicated().sum())}", border=True)

    st.divider()

    with st.container(border=True):
        st.subheader("Column Information")
        col_info = pd.DataFrame(
            {
                "Column": df.columns,
                "Data Type": [str(df[c].dtype) for c in df.columns],
                "Non-Null Count": [int(df[c].notna().sum()) for c in df.columns],
                "Unique Values": [int(df[c].nunique()) for c in df.columns],
                "Sample / Range": [
                    f"{df[c].min():,} – {df[c].max():,}"
                    if pd.api.types.is_numeric_dtype(df[c])
                    else ", ".join(map(str, df[c].dropna().unique().tolist()[:5]))
                    for c in df.columns
                ],
            }
        )
        st.dataframe(col_info, width="stretch", hide_index=True)

    with st.container(border=True):
        st.subheader("Explore Property Records")
        filtered_df = df.copy()

        if {"furnishingstatus", "bedrooms"}.issubset(df.columns):
            f1, f2, f3 = st.columns(3)
            with f1:
                selected_furn = st.multiselect(
                    "Filter by Furnishing Status",
                    options=df["furnishingstatus"].dropna().unique().tolist(),
                    default=df["furnishingstatus"].dropna().unique().tolist(),
                )
            with f2:
                selected_beds = st.multiselect(
                    "Filter by Bedrooms",
                    options=sorted(df["bedrooms"].dropna().unique().tolist()),
                    default=sorted(df["bedrooms"].dropna().unique().tolist()),
                )
            with f3:
                price_range = st.slider(
                    f"{target_col.title()} Range (₹)",
                    min_value=int(df[target_col].min()),
                    max_value=int(df[target_col].max()),
                    value=(int(df[target_col].min()), int(df[target_col].max())),
                    step=100000,
                )

            filtered_df = df[
                df["furnishingstatus"].isin(selected_furn)
                & df["bedrooms"].isin(selected_beds)
                & df[target_col].between(price_range[0], price_range[1])
            ]
        else:
            min_t, max_t = float(df[target_col].min()), float(df[target_col].max())
            if max_t > min_t:
                t_range = st.slider(
                    f"Filter by {target_col.title()}",
                    min_value=min_t,
                    max_value=max_t,
                    value=(min_t, max_t),
                )
                filtered_df = df[df[target_col].between(t_range[0], t_range[1])]

        st.caption(f"Showing {len(filtered_df):,} of {len(df):,} properties.")
        st.dataframe(filtered_df, width="stretch", height=420)


# ---------------------------------------------------------------------------
# Main Application Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="SmartEstate AI – House Price Prediction",
        page_icon="🏠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Sidebar Branding & Dataset Upload
    st.sidebar.title("SmartEstate AI")
    st.sidebar.caption("Real Estate Valuation & Analytics")
    st.sidebar.divider()

    uploaded_file = st.sidebar.file_uploader(
        "Upload New Dataset (CSV)",
        type=["csv"],
        help="Upload any housing CSV dataset to retrain models and explore analytics.",
    )

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        dataset_name = uploaded_file.name
        numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if not numeric_cols:
            st.error("Uploaded CSV must contain at least one numeric target column.")
            st.stop()
        default_target_idx = (
            numeric_cols.index("price")
            if "price" in numeric_cols
            else len(numeric_cols) - 1
        )
        target_col = st.sidebar.selectbox(
            "Select Target Column",
            options=numeric_cols,
            index=default_target_idx,
        )
        st.sidebar.success(f"Loaded `{dataset_name}` ({len(df):,} rows)")
    else:
        df = load_default_dataset(DATA_PATH)
        dataset_name = "Housing.csv"
        target_col = "price"

    dataset_sig = compute_df_signature(df, target_col)
    model_info = train_and_evaluate_models(df, target_col, dataset_sig)

    st.sidebar.divider()
    page = st.sidebar.radio(
        "Navigation",
        options=[
            "Home Dashboard",
            "House Price Prediction",
            "Data Analytics",
            "Model Performance",
            "Dataset Explorer",
        ],
    )

    st.sidebar.divider()
    st.sidebar.subheader("Active ML Model")
    st.sidebar.write(f"**{model_info['best_model_name']}**")
    st.sidebar.write(f"R² Score: `{model_info['best_r2']:.4f}`")
    st.sidebar.write(f"MAE: `{format_currency(model_info['best_mae'])}`")
    st.sidebar.write(f"RMSE: `{format_currency(model_info['best_rmse'])}`")

    if page == "Home Dashboard":
        render_home_dashboard(df, target_col, dataset_name, model_info)
    elif page == "House Price Prediction":
        render_prediction_page(df, target_col, model_info)
    elif page == "Data Analytics":
        render_analytics_page(df, target_col, model_info)
    elif page == "Model Performance":
        render_model_performance_page(model_info)
    elif page == "Dataset Explorer":
        render_dataset_explorer_page(df, target_col, dataset_name)


if __name__ == "__main__":
    main()
