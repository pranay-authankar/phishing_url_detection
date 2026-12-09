"""
Exploratory Data Analysis (EDA) and Data Validation for the
UCI PhiUSIIL Phishing URL Dataset.

Run from the project root:
    python notebooks/eda_validation.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Paths relative to the project root
DATA_PATH = Path("data/PhiUSIIL_Phishing_URL_Dataset.csv")
OUTPUT_DIR = Path("outputs")


# Column groupings for the 56 columns in PhiUSIIL
RAW_TEXT_COLS = ["FILENAME", "URL", "Domain", "TLD", "Title"]
TARGET_COL = "label"

# Features computable directly from a raw URL string (no live scraping or external corpus needed)
PURE_URL_LEXICAL_COLS = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS",
    "CharContinuationRate",
]

# URL features in PhiUSIIL that depend on an external reference corpus / dataset statistics
CORPUS_DEPENDENT_URL_COLS = [
    "URLSimilarityIndex",
    "TLDLegitimateProb",
    "URLCharProb",
]

# Features that require downloading and parsing the live webpage HTML
WEBPAGE_HTML_COLS = [
    "LineOfCode",
    "LargestLineLength",
    "HasTitle",
    "DomainTitleMatchScore",
    "URLTitleMatchScore",
    "HasFavicon",
    "Robots",
    "IsResponsive",
    "NoOfURLRedirect",
    "NoOfSelfRedirect",
    "HasDescription",
    "NoOfPopup",
    "NoOfiFrame",
    "HasExternalFormSubmit",
    "HasSocialNet",
    "HasSubmitButton",
    "HasHiddenFields",
    "HasPasswordField",
    "Bank",
    "Pay",
    "Crypto",
    "HasCopyrightInfo",
    "NoOfImage",
    "NoOfCSS",
    "NoOfJS",
    "NoOfSelfRef",
    "NoOfEmptyRef",
    "NoOfExternalRef",
]


def validate_dataset(df: pd.DataFrame) -> list[str]:
    """Run data quality and integrity checks and return formatted report lines."""
    lines = []
    lines.append("=" * 65)
    lines.append("1. DATASET VALIDATION REPORT")
    lines.append("=" * 65)
    lines.append(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")

    # Verify our column taxonomy accounts for every column in the dataset
    accounted_cols = (
        RAW_TEXT_COLS
        + [TARGET_COL]
        + PURE_URL_LEXICAL_COLS
        + CORPUS_DEPENDENT_URL_COLS
        + WEBPAGE_HTML_COLS
    )
    missing_from_taxonomy = set(df.columns) - set(accounted_cols)
    extra_in_taxonomy = set(accounted_cols) - set(df.columns)
    lines.append(f"Columns accounted for: {len(accounted_cols)} / {df.shape[1]}")
    lines.append(f"Unaccounted columns: {sorted(missing_from_taxonomy)}")
    lines.append(f"Extra columns in list: {sorted(extra_in_taxonomy)}")

    # Missing & infinite values
    total_nulls = int(df.isnull().sum().sum())
    numeric_df = df.select_dtypes(include=[np.number])
    total_infs = int(np.isinf(numeric_df).sum().sum())
    constant_cols = [col for col in df.columns if df[col].nunique(dropna=False) <= 1]

    lines.append(f"Total missing (NaN/null) values: {total_nulls}")
    lines.append(f"Total infinite (+/-inf) values: {total_infs}")
    lines.append(f"Constant columns (<= 1 unique value): {constant_cols}")

    # Duplicates
    exact_dups = int(df.duplicated().sum())
    url_dups = int(df["URL"].duplicated().sum())
    lines.append(f"Exact duplicate rows: {exact_dups}")
    lines.append(f"Duplicate URL strings: {url_dups}")

    # Target distribution
    label_counts = df[TARGET_COL].value_counts().sort_index()
    total = len(df)
    lines.append("\nTarget Class Distribution (label):")
    lines.append(
        f"  0 (Phishing):   {label_counts.get(0, 0):>7,} ({label_counts.get(0, 0) / total * 100:.2f}%)"
    )
    lines.append(
        f"  1 (Legitimate): {label_counts.get(1, 0):>7,} ({label_counts.get(1, 0) / total * 100:.2f}%)"
    )

    # Check leakage signal on URLSimilarityIndex
    legit_sim = df.loc[df[TARGET_COL] == 1, "URLSimilarityIndex"]
    phish_sim = df.loc[df[TARGET_COL] == 0, "URLSimilarityIndex"]
    lines.append("\nTarget Leakage Check - URLSimilarityIndex:")
    lines.append(
        f"  Legitimate (label=1): min={legit_sim.min():.2f}, max={legit_sim.max():.2f}, mean={legit_sim.mean():.2f}"
    )
    lines.append(
        f"  Phishing   (label=0): min={phish_sim.min():.2f}, max={phish_sim.max():.2f}, mean={phish_sim.mean():.2f}"
    )

    return lines


def create_eda_plots(df: pd.DataFrame, output_dir: Path) -> None:
    """Generate and save EDA plots to the outputs directory."""
    sns.set_theme(style="whitegrid")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Class distribution plot
    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts = df[TARGET_COL].value_counts().sort_index()
    labels = ["Phishing (0)", "Legitimate (1)"]
    colors = ["#e74c3c", "#2ecc71"]
    bars = ax.bar(labels, [counts[0], counts[1]], color=colors, width=0.55)
    ax.set_title("Class Distribution in PhiUSIIL Dataset", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of URLs")
    for bar in bars:
        height = bar.get_height()
        pct = height / len(df) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 1500,
            f"{height:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.set_ylim(0, max(counts) * 1.18)
    plt.tight_layout()
    plt.savefig(output_dir / "01_class_distribution.png", dpi=150)
    plt.close(fig)

    # 2. URL length distribution by class (clipped at 99th percentile for readability)
    upper_clip = df["URLLength"].quantile(0.99)
    plot_df = df[df["URLLength"] <= upper_clip].copy()
    plot_df["Class"] = plot_df[TARGET_COL].map({0: "Phishing", 1: "Legitimate"})

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(
        data=plot_df,
        x="URLLength",
        hue="Class",
        bins=40,
        kde=True,
        palette={"Phishing": "#e74c3c", "Legitimate": "#2ecc71"},
        alpha=0.5,
        ax=ax,
    )
    ax.set_title(
        f"URL Length Distribution by Class (<= {int(upper_clip)} chars, 99th percentile)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("URL Length (characters)")
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_dir / "02_url_length_distribution.png", dpi=150)
    plt.close(fig)

    # 3. HTTPS usage vs class
    ct = pd.crosstab(df["IsHTTPS"], df[TARGET_COL], normalize="index") * 100
    ct.index = ["HTTP (IsHTTPS=0)", "HTTPS (IsHTTPS=1)"]
    ct.columns = ["Phishing (%)", "Legitimate (%)"]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ct.plot(
        kind="bar",
        stacked=True,
        color=["#e74c3c", "#2ecc71"],
        ax=ax,
        rot=0,
        width=0.5,
    )
    ax.set_title("Phishing vs Legitimate Share by Protocol (HTTPS)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 108)
    ax.legend(loc="upper right")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", label_type="center", color="white", fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "03_https_vs_label.png", dpi=150)
    plt.close(fig)

    # 4. Correlation of pure URL lexical features with target label
    corr_cols = PURE_URL_LEXICAL_COLS + [TARGET_COL]
    corr_with_target = (
        df[corr_cols]
        .corr(numeric_only=True)[TARGET_COL]
        .drop(TARGET_COL)
        .sort_values()
    )

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    bar_colors = ["#e74c3c" if v < 0 else "#2ecc71" for v in corr_with_target.values]
    corr_with_target.plot(kind="barh", color=bar_colors, ax=ax)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(
        "Correlation of Pure URL Lexical Features with Target Label (1=Legitimate)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_xlabel("Pearson Correlation with label")
    plt.tight_layout()
    plt.savefig(output_dir / "04_lexical_feature_correlation.png", dpi=150)
    plt.close(fig)


def summarize_lexical_features(df: pd.DataFrame) -> list[str]:
    """Compute descriptive statistics for pure URL lexical features by class."""
    lines = []
    lines.append("\n" + "=" * 65)
    lines.append("2. PURE URL LEXICAL FEATURES SUMMARY (MEAN BY CLASS)")
    lines.append("=" * 65)
    grouped = df.groupby(TARGET_COL)[PURE_URL_LEXICAL_COLS].mean().T
    grouped.columns = ["Phishing (0)", "Legitimate (1)"]
    grouped["Corr_with_label"] = df[PURE_URL_LEXICAL_COLS].corrwith(df[TARGET_COL])
    lines.append(grouped.round(4).to_string())
    return lines


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH.resolve()}")

    print(f"Loading dataset from {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)

    report_lines = validate_dataset(df)
    report_lines.extend(summarize_lexical_features(df))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUTPUT_DIR / "eda_summary.txt"
    summary_text = "\n".join(report_lines)
    summary_path.write_text(summary_text, encoding="utf-8")

    print(summary_text)
    print("\nGenerating EDA plots in outputs/...")
    create_eda_plots(df, OUTPUT_DIR)
    print(f"Saved summary to {summary_path} and 4 plots to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
