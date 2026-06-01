import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import chisquare, entropy
from scipy.spatial.distance import jensenshannon
from statsmodels.stats.diagnostic import acorr_ljungbox


# ============================================================
# CONFIG
# ============================================================

CSV_PATH = "llm_data_final.csv"

N_VALUES = 50
N_SAMPLES = 500

np.random.seed(42)

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(CSV_PATH)

# ============================================================
# VALIDATION
# ============================================================

required_cols = [
    "model",
    "language",
    "temperature",
    "system_prompt",
    "trial_index",
    "number"
]

missing = [c for c in required_cols if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")
#
# if df["number"].min() < 1 or df["number"].max() > 50:
#     raise ValueError("Numbers must be between 1 and 50")

print("Data validation passed.")


# ============================================================
# HELPERS
# ============================================================

def empirical_distribution(seq):
    counts = np.bincount(seq, minlength=N_VALUES + 1)[1:]
    probs = counts / counts.sum()
    return probs


def uniform_distribution():
    return np.ones(N_VALUES) / N_VALUES


def chi_square_uniform(seq):

    seq = np.asarray(seq)

    # keep only valid numbers
    seq = seq[(seq >= 1) & (seq <= N_VALUES)]

    counts = np.bincount(
        seq,
        minlength=N_VALUES + 1
    )[1:N_VALUES + 1]

    expected = np.ones(N_VALUES) * len(seq) / N_VALUES

    stat, p = chisquare(counts, expected)

    return stat, p

def kl_divergence_from_uniform(seq):
    p = empirical_distribution(seq)
    u = uniform_distribution()
    return entropy(p, u)


def sequence_entropy(seq):
    p = empirical_distribution(seq)
    return entropy(p)


def lag_autocorrelation(seq, lag=1):

    if len(seq) <= lag:
        return np.nan

    x1 = seq[:-lag]
    x2 = seq[lag:]

    return np.corrcoef(x1, x2)[0, 1]


def ljung_box_test(seq, lags=10):

    seq = np.asarray(seq)

    # Need enough observations
    max_allowed_lag = min(lags, len(seq) - 2)

    # Too short to test
    if max_allowed_lag < 1:
        return np.nan, np.nan

    result = acorr_ljungbox(
        seq,
        lags=[max_allowed_lag],
        return_df=True
    )

    return (
        result["lb_stat"].iloc[0],
        result["lb_pvalue"].iloc[0]
    )


def generate_python_rng():
    return np.random.randint(1, 51, N_SAMPLES)


# ============================================================
# GROUP CONDITIONS
# ============================================================

group_cols = [
    "model",
    "language",
    "temperature",
    "system_prompt"
]

grouped = df.groupby(group_cols)

records = []

all_sequences = {}

# ============================================================
# ANALYZE EACH CONDITION
# ============================================================

for condition, group in grouped:

    model, language, temperature, system_prompt = condition

    group = group.sort_values("trial_index")

    seq = group["number"].values
    invalid_51_count = np.sum(seq == 51)
    invalid_mask = (seq < 1) | (seq > 50)

    n_invalid = invalid_mask.sum()

    if n_invalid > 0:
        print(f"WARNING: {condition} has {n_invalid} invalid values")
        print("Invalid values:", seq[invalid_mask])

    seq = seq[~invalid_mask]

    if len(seq) == 0:
        print(f"Skipping {condition}: no valid samples")
        continue

    if len(seq) != N_SAMPLES:
        print(f"WARNING: {condition} has {len(seq)} samples")

    condition_name = (
        f"{model}_"
        f"{language}_"
        f"temp{temperature}_"
        f"{system_prompt}"
    )

    all_sequences[condition_name] = seq


    chi2, chi_p = chi_square_uniform(seq)

    kl = kl_divergence_from_uniform(seq)

    ent = sequence_entropy(seq)

    autocorr = lag_autocorrelation(seq)

    lb_stat, lb_p = ljung_box_test(seq)

    records.append({
        "condition": condition_name,
        "model": model,
        "language": language,
        "temperature": temperature,
        "system_prompt": system_prompt,

        "sample_count": len(seq),
        "invalid_count": n_invalid,

        "invalid_51_count": invalid_51_count,

        "chi_square": chi2,
        "chi_square_p": chi_p,
        "kl_divergence": kl,
        "entropy": ent,
        "lag1_autocorr": autocorr,
        "ljung_box_stat": lb_stat,
        "ljung_box_p": lb_p
    })


# ============================================================
# PYTHON RNG BASELINE
# ============================================================

python_rng = generate_python_rng()

all_sequences["python_rng"] = python_rng

python_metrics = {
    "condition": "python_rng",
    "model": "python",
    "language": "na",
    "temperature": "na",
    "system_prompt": "na",
    "chi_square": chi_square_uniform(python_rng)[0],
    "chi_square_p": chi_square_uniform(python_rng)[1],
    "kl_divergence": kl_divergence_from_uniform(python_rng),
    "entropy": sequence_entropy(python_rng),
    "lag1_autocorr": lag_autocorrelation(python_rng),
    "ljung_box_stat": ljung_box_test(python_rng)[0],
    "ljung_box_p": ljung_box_test(python_rng)[1]
}

records.append(python_metrics)

results_df = pd.DataFrame(records)

results_df.to_csv("rng_analysis_results.csv", index=False)

print(results_df.head())


# ============================================================
# HEATMAP:
# KL DIVERGENCE BY LANGUAGE/TEMP
# ============================================================

heatmap_df = results_df[
    results_df["model"] != "python"
]

pivot = heatmap_df.pivot_table(
    values="kl_divergence",
    index=["model", "language"],
    columns=["temperature", "system_prompt"]
)

plt.figure(figsize=(12, 8))

sns.heatmap(
    pivot,
    annot=True,
    cmap="viridis"
)

plt.title("KL Divergence from Uniform Distribution")

plt.tight_layout()

plt.savefig("heatmap_kl_divergence.png")

plt.close()


# ============================================================
# HEATMAP:
# AUTOCORRELATION
# ============================================================

pivot_auto = heatmap_df.pivot_table(
    values="lag1_autocorr",
    index=["model", "language"],
    columns=["temperature", "system_prompt"]
)

plt.figure(figsize=(12, 8))

sns.heatmap(
    pivot_auto,
    annot=True,
    center=0,
    cmap="coolwarm"
)

plt.title("Lag-1 Autocorrelation")

plt.tight_layout()

plt.savefig("heatmap_autocorrelation.png")

plt.close()


# ============================================================
# DISTRIBUTION PLOTS
# ============================================================

uniform = uniform_distribution()

for key, seq in list(all_sequences.items())[:12]:

    probs = empirical_distribution(seq)

    plt.figure(figsize=(10, 4))

    plt.plot(
        range(1, 51),
        probs,
        label=key
    )

    plt.plot(
        range(1, 51),
        uniform,
        linestyle="--",
        label="uniform"
    )

    plt.xlabel("Number")

    plt.ylabel("Probability")

    plt.title(f"Distribution: {key}")

    plt.legend()

    plt.tight_layout()

    filename = f"distribution_{key}.png"

    plt.savefig(filename)

    plt.close()


# ============================================================
# COVARIANCE / CORRELATION MATRICES
# ============================================================
MIN_SAMPLES = 100
dist_vectors = []

labels = []

for key, seq in all_sequences.items():

    if len(seq) < MIN_SAMPLES:
        print(f"Skipping covariance analysis for {key}")
        continue

    probs = empirical_distribution(seq)

    dist_vectors.append(probs)

    labels.append(key)

dist_matrix = np.array(dist_vectors)

cov_matrix = np.cov(dist_matrix)

corr_matrix = np.corrcoef(dist_matrix)

cov_df = pd.DataFrame(
    cov_matrix,
    index=labels,
    columns=labels
)

corr_df = pd.DataFrame(
    corr_matrix,
    index=labels,
    columns=labels
)

cov_df.to_csv("covariance_matrix.csv")

corr_df.to_csv("correlation_matrix.csv")


# ============================================================
# CORRELATION HEATMAP
# ============================================================

plt.figure(figsize=(18, 14))

sns.heatmap(
    corr_df,
    cmap="coolwarm",
    center=0
)

plt.title(
    "Correlation Between Empirical Distributions"
)

plt.tight_layout()

plt.savefig("correlation_heatmap.png")

plt.close()


# ============================================================
# JS DISTANCE TO PYTHON RNG
# ============================================================

python_probs = empirical_distribution(python_rng)

js_records = []

for key, seq in all_sequences.items():

    if key == "python_rng":
        continue

    probs = empirical_distribution(seq)

    js = jensenshannon(
        probs,
        python_probs
    )

    js_records.append({
        "condition": key,
        "js_distance_to_python": js
    })

js_df = pd.DataFrame(js_records)

js_df.to_csv(
    "js_distance_to_python.csv",
    index=False
)

plt.figure(figsize=(14, 12))

sns.barplot(
    data=js_df.sort_values(
        "js_distance_to_python"
    ),
    x="js_distance_to_python",
    y="condition"
)

plt.title(
    "Jensen-Shannon Distance to Python RNG"
)

plt.tight_layout()

plt.savefig(
    "js_distance_to_python.png"
)

plt.close()


# ============================================================
# TEMPERATURE EFFECT ANALYSIS
# ============================================================

temp_summary = (
    results_df[
        results_df["model"] != "python"
    ]
    .groupby("temperature")
    [
        [
            "kl_divergence",
            "entropy",
            "lag1_autocorr"
        ]
    ]
    .mean()
)

print("\nTEMPERATURE SUMMARY")
print(temp_summary)

temp_summary.to_csv(
    "temperature_summary.csv"
)


# ============================================================
# LANGUAGE EFFECT ANALYSIS
# ============================================================

language_summary = (
    results_df[
        results_df["model"] != "python"
    ]
    .groupby("language")
    [
        [
            "kl_divergence",
            "entropy",
            "lag1_autocorr"
        ]
    ]
    .mean()
)

print("\nLANGUAGE SUMMARY")
print(language_summary)

language_summary.to_csv(
    "language_summary.csv"
)


# ============================================================
# SYSTEM PROMPT EFFECT
# ============================================================

prompt_summary = (
    results_df[
        results_df["model"] != "python"
    ]
    .groupby("system_prompt")
    [
        [
            "kl_divergence",
            "entropy",
            "lag1_autocorr"
        ]
    ]
    .mean()
)

print("\nSYSTEM PROMPT SUMMARY")
print(prompt_summary)

prompt_summary.to_csv(
    "system_prompt_summary.csv"
)

# ============================================================
# INVALID 51 ANALYSIS
# ============================================================

pivot_51 = results_df[
    results_df["model"] != "python"
].pivot_table(
    values="invalid_51_count",
    index=["model", "language"],
    columns=["temperature", "system_prompt"],
    fill_value=0
)

plt.figure(figsize=(12, 8))

sns.heatmap(
    pivot_51,
    annot=True,
    cmap="Reds",
    fmt=".0f"
)

plt.title("Frequency of Invalid Value 51")

plt.tight_layout()

plt.savefig("invalid_51_heatmap.png")

plt.close()


# ============================================================
# BARPLOT OF INVALID 51 COUNTS
# ============================================================

invalid_51_df = results_df[
    (results_df["invalid_51_count"] > 0)
    &
    (results_df["model"] != "python")
]

if len(invalid_51_df) > 0:

    plt.figure(figsize=(14, 8))

    sns.barplot(
        data=invalid_51_df.sort_values(
            "invalid_51_count",
            ascending=False
        ),
        x="invalid_51_count",
        y="condition"
    )

    plt.title("Conditions Producing Invalid Value 51")

    plt.xlabel("Count of 51s")

    plt.ylabel("Condition")

    plt.tight_layout()

    plt.savefig("invalid_51_barplot.png")

    plt.close()

# ============================================================
# GLOBAL DISTRIBUTION COMPARISON
# ============================================================

plt.figure(figsize=(14, 8))

x_vals = np.arange(1, 51)

uniform_probs = np.ones(50) / 50

# ------------------------------------------------------------
# PLOT UNIFORM BASELINE
# ------------------------------------------------------------

plt.plot(
    x_vals,
    uniform_probs,
    linestyle="--",
    linewidth=3,
    label="Uniform Distribution"
)
# # ------------------------------------------------------------
# # MARK NUMBER
# # ------------------------------------------------------------
#
# plt.axvline(
#     x=42,
#     linestyle=":",
#     linewidth=2,
#     alpha=0.8,
#     label="x = 42"
# )
# ------------------------------------------------------------
# AGGREGATE EACH MODEL
# ------------------------------------------------------------

models = ["chatgpt", "claude", "gemini"]

for model_name in models:

    model_numbers = df[
        (df["model"] == model_name)
        &
        (df["number"] >= 1)
        &
        (df["number"] <= 50)
    ]["number"].values

    probs = empirical_distribution(model_numbers)

    plt.plot(
        x_vals,
        probs,
        linewidth=2,
        label=model_name.capitalize()
    )

# ------------------------------------------------------------
# FORMATTING
# ------------------------------------------------------------

plt.xlabel("Generated Number")

plt.ylabel("Empirical Probability")

plt.title(
    "LLM Number Distributions vs Uniform Distribution"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    "global_distribution_comparison.png"
)

plt.close()
# ============================================================
# REPETITION AVOIDANCE ANALYSIS
# ============================================================

repeat_records = []

models_for_repeat = ["chatgpt", "claude", "gemini"]

# ------------------------------------------------------------
# LLM REPEAT RATES
# ------------------------------------------------------------

for model_name in models_for_repeat:

    seq = df[
        (df["model"] == model_name)
        &
        (df["number"] >= 1)
        &
        (df["number"] <= 50)
    ]["number"].values

    repeats = np.sum(seq[1:] == seq[:-1])

    repeat_prob = repeats / (len(seq) - 1)

    repeat_records.append({
        "model": model_name.capitalize(),
        "repeat_probability": repeat_prob
    })

# ------------------------------------------------------------
# PYTHON RNG BASELINE
# ------------------------------------------------------------

python_seq = np.random.randint(1, 51, 100000)

python_repeats = np.sum(
    python_seq[1:] == python_seq[:-1]
)

python_repeat_prob = (
    python_repeats /
    (len(python_seq) - 1)
)

repeat_records.append({
    "model": "Python RNG",
    "repeat_probability": python_repeat_prob
})

repeat_df = pd.DataFrame(repeat_records)

print("\nREPEAT PROBABILITIES")
print(repeat_df)

# ============================================================
# BARPLOT
# ============================================================

plt.figure(figsize=(10, 6))

sns.barplot(
    data=repeat_df,
    x="model",
    y="repeat_probability"
)

# ------------------------------------------------------------
# THEORETICAL UNIFORM LINE
# ------------------------------------------------------------

plt.axhline(
    y=1/50,
    linestyle="--",
    linewidth=2,
    label="True Uniform Repeat Probability (1/50)"
)

plt.ylabel("P(X_t = X_{t-1})")

plt.title(
    "LLM Avoidance of Consecutive Number Repetition"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    "repeat_probability_comparison.png"
)

plt.close()
# ============================================================
# SYSTEM PROMPT EFFECT ON KL DIVERGENCE
# ============================================================

prompt_kl = (
    results_df[
        results_df["model"] != "python"
    ]
    .groupby("system_prompt")["kl_divergence"]
    .mean()
    .reset_index()
)

print("\nSYSTEM PROMPT KL DIVERGENCE")
print(prompt_kl)

# ============================================================
# BARPLOT
# ============================================================

plt.figure(figsize=(8, 6))

sns.barplot(
    data=prompt_kl,
    x="system_prompt",
    y="kl_divergence",
    errorbar="sd"
)
plt.ylabel("Mean KL Divergence")

plt.xlabel("System Prompt")

plt.title(
    "System Prompt Increases Divergence from Uniform Randomness"
)

plt.tight_layout()

plt.savefig(
    "system_prompt_kl_divergence.png"
)

plt.close()

# ============================================================
# TRANSITION MATRIX HEATMAPS
# ============================================================

import matplotlib.colors as colors

models_for_transition = [
    "chatgpt",
    "claude",
    "gemini"
]

# ------------------------------------------------------------
# BUILD TRANSITION MATRIX FUNCTION
# ------------------------------------------------------------

def build_transition_matrix(seq, n_values=50):

    matrix = np.zeros((n_values, n_values))

    for i in range(len(seq) - 1):

        current_num = seq[i]
        next_num = seq[i + 1]

        # safety check
        if (
            1 <= current_num <= n_values
            and
            1 <= next_num <= n_values
        ):

            matrix[
                current_num - 1,
                next_num - 1
            ] += 1

    # normalize rows into probabilities
    row_sums = matrix.sum(axis=1, keepdims=True)

    row_sums[row_sums == 0] = 1

    matrix = matrix / row_sums

    return matrix


# ============================================================
# CREATE SUBPLOTS
# ============================================================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(18, 16)
)

axes = axes.flatten()

# ============================================================
# GENERATE MODEL HEATMAPS
# ============================================================

all_transition_matrices = []

# ------------------------------------------------------------
# BUILD ALL MATRICES FIRST
# ------------------------------------------------------------

for model_name in models_for_transition:

    seq = df[
        (df["model"] == model_name)
        &
        (df["number"] >= 1)
        &
        (df["number"] <= 50)
    ]["number"].values

    matrix = build_transition_matrix(seq)

    all_transition_matrices.append(matrix)

# ------------------------------------------------------------
# PYTHON RNG BASELINE
# ------------------------------------------------------------

python_seq = np.random.randint(
    1,
    51,
    100000
)

python_matrix = build_transition_matrix(python_seq)

all_transition_matrices.append(python_matrix)

# ------------------------------------------------------------
# GLOBAL COLOR SCALE
# ------------------------------------------------------------

global_max = max(
    matrix.max()
    for matrix in all_transition_matrices
)

# ============================================================
# PLOT EACH MATRIX
# ============================================================

plot_names = [
    "ChatGPT",
    "Claude",
    "Gemini",
    "Python RNG"
]

for ax, matrix, title in zip(
    axes,
    all_transition_matrices,
    plot_names
):

    sns.heatmap(
        matrix,
        ax=ax,
        cmap="viridis",
        vmin=0,
        vmax=global_max,
        square=True,
        cbar=True
    )

    ax.set_title(
        f"{title} Transition Matrix"
    )

    ax.set_xlabel(
        r"$X_{t+1}$"
    )

    ax.set_ylabel(
        r"$X_t$"
    )

# ============================================================
# FINAL FORMATTING
# ============================================================

plt.suptitle(
    "Transition Probability Heatmaps\n"
    "Suppression Along the Diagonal Indicates Repetition Avoidance",
    fontsize=18
)

plt.tight_layout()

plt.savefig(
    "transition_matrix_heatmaps.png",
    dpi=300
)

plt.close()
# ============================================================
# CHI-SQUARE VISUALIZATIONS
# ============================================================

# ------------------------------------------------------------
# HEATMAP: CHI-SQUARE STATISTICS
# ------------------------------------------------------------

chi2_heatmap = results_df[
    results_df["model"] != "python"
].pivot_table(
    values="chi_square",
    index=["model", "language"],
    columns=["temperature", "system_prompt"]
)

plt.figure(figsize=(14, 8))

sns.heatmap(
    chi2_heatmap,
    annot=True,
    cmap="magma",
    fmt=".1f"
)

plt.title(
    "Chi-Square Statistics vs Uniform Distribution"
)

plt.tight_layout()

plt.savefig(
    "chi_square_heatmap.png",
    dpi=300
)

plt.close()


# ------------------------------------------------------------
# HEATMAP: CHI-SQUARE P-VALUES
# ------------------------------------------------------------

chi_p_heatmap = results_df[
    results_df["model"] != "python"
].pivot_table(
    values="chi_square_p",
    index=["model", "language"],
    columns=["temperature", "system_prompt"]
)

plt.figure(figsize=(14, 8))

sns.heatmap(
    chi_p_heatmap,
    annot=True,
    cmap="viridis",
    fmt=".2e"
)

plt.title(
    "Chi-Square Test P-Values\n"
    "(Lower = Less Uniform)"
)

plt.tight_layout()

plt.savefig(
    "chi_square_pvalue_heatmap.png",
    dpi=300
)

plt.close()


# ============================================================
# WORST CONDITIONS BARPLOT
# ============================================================

top_chi2 = (
    results_df[
        results_df["model"] != "python"
    ]
    .sort_values(
        "chi_square",
        ascending=False
    )
    .head(15)
)

plt.figure(figsize=(14, 8))

sns.barplot(
    data=top_chi2,
    x="chi_square",
    y="condition"
)

plt.title(
    "Conditions Furthest from Uniform Randomness\n"
    "(Largest Chi-Square Statistics)"
)

plt.xlabel("Chi-Square Statistic")

plt.ylabel("Condition")

plt.tight_layout()

plt.savefig(
    "worst_chi_square_conditions.png",
    dpi=300
)

plt.close()
# ============================================================
# LAG-1 AUTOCORRELATION HEATMAP
# ============================================================

lag1_heatmap = results_df[
    results_df["model"] != "python"
].pivot_table(
    values="lag1_autocorr",
    index=["model", "language"],
    columns=["temperature", "system_prompt"]
)

plt.figure(figsize=(14, 8))

sns.heatmap(
    lag1_heatmap,
    annot=True,
    cmap="coolwarm",
    center=0,
    fmt=".2f"
)

plt.title(
    "Lag-1 Autocorrelation Heatmap\n"
    "(Negative Values Indicate Repetition Avoidance)"
)

plt.tight_layout()

plt.savefig(
    "lag1_autocorrelation_heatmap.png",
    dpi=300
)

plt.close()


# ============================================================
# ENTROPY HEATMAP
# ============================================================

entropy_heatmap = results_df[
    results_df["model"] != "python"
].pivot_table(
    values="entropy",
    index=["model", "language"],
    columns=["temperature", "system_prompt"]
)

plt.figure(figsize=(14, 8))

sns.heatmap(
    entropy_heatmap,
    annot=True,
    cmap="viridis",
    fmt=".3f"
)

plt.title(
    "Entropy Heatmap\n"
    "(Uniform Randomness ≈ log(50) = 3.912)"
)

plt.tight_layout()

plt.savefig(
    "entropy_heatmap.png",
    dpi=300
)

plt.close()


# ============================================================
# LJUNG-BOX P-VALUE HEATMAP
# ============================================================

ljung_p_heatmap = results_df[
    results_df["model"] != "python"
].pivot_table(
    values="ljung_box_p",
    index=["model", "language"],
    columns=["temperature", "system_prompt"]
)

plt.figure(figsize=(14, 8))

sns.heatmap(
    ljung_p_heatmap,
    annot=True,
    cmap="magma_r",
    fmt=".1e"
)

plt.title(
    "Ljung–Box Test P-Values\n"
    "(Lower Values = Stronger Sequential Dependence)"
)

plt.tight_layout()

plt.savefig(
    "ljung_box_pvalue_heatmap.png",
    dpi=300
)

plt.close()


# ============================================================
# LJUNG-BOX SIGNIFICANCE HEATMAP
# ============================================================

# convert tiny p-values into interpretable scale
ljung_significance = results_df.copy()

ljung_significance["neg_log10_p"] = (
    -np.log10(
        ljung_significance["ljung_box_p"]
        + 1e-300
    )
)

ljung_sig_heatmap = ljung_significance[
    ljung_significance["model"] != "python"
].pivot_table(
    values="neg_log10_p",
    index=["model", "language"],
    columns=["temperature", "system_prompt"]
)

plt.figure(figsize=(14, 8))

sns.heatmap(
    ljung_sig_heatmap,
    annot=True,
    cmap="rocket",
    fmt=".1f"
)

plt.title(
    r"Ljung–Box Sequential Dependence Significance "
    r"$(-\log_{10}(p))$"
)

plt.tight_layout()

plt.savefig(
    "ljung_box_significance_heatmap.png",
    dpi=300
)

plt.close()
# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n============================")
print("TOP CONDITIONS CLOSEST TO PYTHON RNG")
print("============================")

print(
    js_df.sort_values(
        "js_distance_to_python"
    ).head(10)
)

print("\nAnalysis complete.")