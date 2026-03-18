import pandas as pd
import numpy as np

# =====================================
# 1. PHÂN TÍCH DATA THÔ
# =====================================

def analyze_raw_data(df):

    stats = {
        "Total Rows": int(df.shape[0]),
        "Total Columns": int(df.shape[1]),
        "Total Null Values": int(df.isnull().sum().sum()),
        "Duplicate Rows": int(df.duplicated().sum()),
        "Columns with Nulls": df.columns[df.isnull().any()].tolist()
    }

    return stats

# =====================================
# 2. CLEAN DATA
# =====================================

def clean_data(df):

    df = df.copy()

    # =====================================
    # STANDARDIZE DATASET
    # =====================================

    df.columns = df.columns.str.strip().str.lower()

    df = df.replace(
        ["None","none","nan","NaN","NULL","null",""],
        np.nan
    )

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip().str.lower()

    # =====================================
    # REMOVE DUPLICATES
    # =====================================

    df = df.drop_duplicates()

    # =====================================
    # USER_ID
    # =====================================

    df["user_id"] = df["user_id"].fillna(0)

    # =====================================
    # ARCHETYPE ↔ ACTIVITY
    # =====================================

    mask = (df["activity_type"] == "passive") & (df["user_archetype"].isna())
    df.loc[mask, "user_archetype"] = "passive scroller"

    mask = (df["user_archetype"] == "passive scroller") & (df["activity_type"].isna())
    df.loc[mask, "activity_type"] = "passive"

    active_archetypes = [
        "hyper-connected",
        "digital minimalist",
        "average user"
    ]

    mask = (df["user_archetype"].isin(active_archetypes)) & (df["activity_type"].isna())
    df.loc[mask, "activity_type"] = "active"

    group_mode = (
        df.groupby(["primary_platform","dominant_content_type"])["user_archetype"]
        .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else np.nan)
    )

    def fill_archetype(row):

        if pd.isna(row["user_archetype"]):

            key = (
                row["primary_platform"],
                row["dominant_content_type"]
            )

            if key in group_mode:
                return group_mode[key]

        return row["user_archetype"]

    df["user_archetype"] = df.apply(fill_archetype, axis=1)

    df["user_archetype"] = df["user_archetype"].fillna(df["user_archetype"].mode()[0])

    df.loc[df["user_archetype"] == "passive scroller","activity_type"] = "passive"
    df.loc[df["user_archetype"].isin(active_archetypes),"activity_type"] = "active"

    # =====================================
    # PLATFORM ↔ CONTENT
    # =====================================

    platform_content_mode = (
        df.groupby("primary_platform")["dominant_content_type"]
        .agg(lambda x: x.mode().iloc[0])
    )

    def fill_content(row):

        if pd.isna(row["dominant_content_type"]) and pd.notna(row["primary_platform"]):

            if row["primary_platform"] in platform_content_mode:
                return platform_content_mode[row["primary_platform"]]

        return row["dominant_content_type"]

    df["dominant_content_type"] = df.apply(fill_content, axis=1)

    content_platform_mode = (
        df.groupby("dominant_content_type")["primary_platform"]
        .agg(lambda x: x.mode().iloc[0])
    )

    def fill_platform(row):

        if pd.isna(row["primary_platform"]) and pd.notna(row["dominant_content_type"]):

            if row["dominant_content_type"] in content_platform_mode:
                return content_platform_mode[row["dominant_content_type"]]

        return row["primary_platform"]

    df["primary_platform"] = df.apply(fill_platform, axis=1)

    df["primary_platform"] = df["primary_platform"].fillna(df["primary_platform"].mode()[0])
    df["dominant_content_type"] = df["dominant_content_type"].fillna(df["dominant_content_type"].mode()[0])

    # =====================================
    # GENDER
    # =====================================

    gender_group = (
        df.groupby(["dominant_content_type","primary_platform"])["gender"]
        .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else np.nan)
    )

    def fill_gender(row):

        if pd.isna(row["gender"]):

            key = (
                row["dominant_content_type"],
                row["primary_platform"]
            )

            if key in gender_group:
                return gender_group[key]

        return row["gender"]

    df["gender"] = df.apply(fill_gender, axis=1)

    arch_gender = df.groupby("user_archetype")["gender"].agg(lambda x: x.mode().iloc[0])

    def fill_gender_arch(row):

        if pd.isna(row["gender"]):

            if row["user_archetype"] in arch_gender:
                return arch_gender[row["user_archetype"]]

        return row["gender"]

    df["gender"] = df.apply(fill_gender_arch, axis=1)

    df["gender"] = df["gender"].fillna(df["gender"].mode()[0])

    # =====================================
    # AGE
    # =====================================

    Q1 = df["age"].quantile(0.25)
    Q3 = df["age"].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    valid_age = df[(df["age"] >= lower) & (df["age"] <= upper)]

    age_group = (
        valid_age.groupby(["primary_platform","user_archetype"])["age"]
        .median()
    )

    def fill_age(row):

        if pd.isna(row["age"]):

            key = (
                row["primary_platform"],
                row["user_archetype"]
            )

            if key in age_group:
                return age_group[key]

        return row["age"]

    df["age"] = df.apply(fill_age, axis=1)

    df["age"] = df["age"].fillna(valid_age["age"].median())

    # =====================================
    # GAD7
    # =====================================

    def gad7_severity(score):

        if pd.isna(score): return None
        if score <= 4: return "minimal"
        elif score <= 9: return "mild"
        elif score <= 14: return "moderate"
        else: return "severe"

    mask = df["gad_7_severity"].isna() & df["gad_7_score"].notna()
    df.loc[mask,"gad_7_severity"] = df.loc[mask,"gad_7_score"].apply(gad7_severity)

    severity_median = df.groupby("gad_7_severity")["gad_7_score"].median()

    def fill_gad_score(row):

        if pd.isna(row["gad_7_score"]) and pd.notna(row["gad_7_severity"]):

            if row["gad_7_severity"] in severity_median:
                return severity_median[row["gad_7_severity"]]

        return row["gad_7_score"]

    df["gad_7_score"] = df.apply(fill_gad_score, axis=1)

    behavior_gad = (
        df.groupby(["user_archetype","activity_type"])["gad_7_score"]
        .median()
    )

    def fill_gad_behavior(row):

        if pd.isna(row["gad_7_score"]):

            key = (row["user_archetype"],row["activity_type"])

            if key in behavior_gad:
                return behavior_gad[key]

        return row["gad_7_score"]

    df["gad_7_score"] = df.apply(fill_gad_behavior, axis=1)

    mask = df["gad_7_severity"].isna() & df["gad_7_score"].notna()
    df.loc[mask,"gad_7_severity"] = df.loc[mask,"gad_7_score"].apply(gad7_severity)

    # =====================================
    # PHQ9
    # =====================================

    def phq9_severity(score):

        if pd.isna(score): return None
        if score <= 4: return "none-minimal"
        elif score <= 9: return "mild"
        elif score <= 14: return "moderate"
        elif score <= 19: return "moderately severe"
        else: return "severe"

    mask = df["phq_9_severity"].isna() & df["phq_9_score"].notna()
    df.loc[mask,"phq_9_severity"] = df.loc[mask,"phq_9_score"].apply(phq9_severity)

    severity_median = df.groupby("phq_9_severity")["phq_9_score"].median()

    def fill_phq_score(row):

        if pd.isna(row["phq_9_score"]) and pd.notna(row["phq_9_severity"]):

            if row["phq_9_severity"] in severity_median:
                return severity_median[row["phq_9_severity"]]

        return row["phq_9_score"]

    df["phq_9_score"] = df.apply(fill_phq_score, axis=1)

    gad_phq = df.groupby("gad_7_severity")["phq_9_score"].median()

    def fill_phq_gad(row):

        if pd.isna(row["phq_9_score"]):

            if row["gad_7_severity"] in gad_phq:
                return gad_phq[row["gad_7_severity"]]

        return row["phq_9_score"]

    df["phq_9_score"] = df.apply(fill_phq_gad, axis=1)

    mask = df["phq_9_severity"].isna() & df["phq_9_score"].notna()
    df.loc[mask,"phq_9_severity"] = df.loc[mask,"phq_9_score"].apply(phq9_severity)

    # =====================================
    # NUMERIC OUTLIER + FILL
    # =====================================

    numeric_cols = [
        "daily_screen_time_hours",
        "sleep_duration_hours",
        "late_night_usage",
        "social_comparison_trigger"
    ]

    for col in numeric_cols:

        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)

        IQR = Q3 - Q1

        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        valid = df[(df[col] >= lower) & (df[col] <= upper)][col]

        df[col] = df[col].fillna(valid.median())

    # =====================================
    # MENTAL HEALTH LEVEL
    # =====================================

    def mental_health_level(row):

        gad = row["gad_7_score"]
        phq = row["phq_9_score"]

        if gad <= 4 and phq <= 4:
            return 0
        elif gad <= 9 and phq <= 9:
            return 1
        elif gad <= 14 and phq <= 14:
            return 2
        else:
            return 3

    df["mental_health_level"] = df.apply(mental_health_level, axis=1)

    return df