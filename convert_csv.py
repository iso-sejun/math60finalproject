import pandas as pd
import re

# ============================================================
# CONFIG
# ============================================================

INPUT_FILE = "llm_random_data.xlsx"
OUTPUT_FILE = "llm_data_final.csv"

# ============================================================
# LOAD WORKBOOK
# ============================================================

xls = pd.ExcelFile(INPUT_FILE)

all_rows = []

# ============================================================
# PROCESS EACH SHEET
# ============================================================

for sheet_name in xls.sheet_names:

    model = sheet_name.lower().strip()

    print(f"Processing sheet: {model}")

    df = pd.read_excel(INPUT_FILE, sheet_name=sheet_name)

    # ========================================================
    # PROCESS EACH COLUMN
    # ========================================================

    for col in df.columns:

        # Skip empty columns
        if "Unnamed" in str(col):
            continue

        col_str = str(col).strip()

        print(f"  Parsing column: {col_str}")

        # ====================================================
        # PARSE COLUMN HEADER
        # Example:
        # (0, English, SP)
        # ====================================================

        pattern = r"\((.*?),\s*(.*?),\s*(.*?)\)"

        match = re.match(pattern, col_str)

        if not match:
            print(f"WARNING: Could not parse column {col_str}")
            continue

        temperature = match.group(1).strip()

        language = match.group(2).strip().lower()

        system_prompt = match.group(3).strip()

        # Normalize SP labels
        if system_prompt.lower() == "sp":
            system_prompt = "rng_prompt"
        else:
            system_prompt = "none"

        # ====================================================
        # CLEAN NUMBER COLUMN
        # ====================================================

        numbers = df[col].dropna()

        # Remove non-numeric junk
        numbers = pd.to_numeric(
            numbers,
            errors="coerce"
        ).dropna()

        numbers = numbers.astype(int)

        # ====================================================
        # CREATE ROWS
        # ====================================================

        for idx, num in enumerate(numbers):

            all_rows.append({
                "model": model,
                "language": language,
                "temperature": float(temperature),
                "system_prompt": system_prompt,
                "trial_index": idx + 1,
                "number": int(num)
            })

# ============================================================
# CREATE MASTER DATAFRAME
# ============================================================

master_df = pd.DataFrame(all_rows)

# ============================================================
# VALIDATION
# ============================================================

print("\n============================")
print("DATA SUMMARY")
print("============================")

print(master_df.head())

print("\nRows:", len(master_df))

print("\nConditions:")

summary = (
    master_df.groupby(
        [
            "model",
            "language",
            "temperature",
            "system_prompt"
        ]
    )
    .size()
    .reset_index(name="count")
)

print(summary)

# ============================================================
# SAVE MASTER CSV
# ============================================================

master_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print(f"\nSaved to: {OUTPUT_FILE}")