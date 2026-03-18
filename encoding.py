import pandas as pd
import random

# import hàm clean từ data_processor
from data_processor import clean_data


# =====================================
# ENCODE DATA
# =====================================

def encode_data(df):

    df = df.copy()
    encoders = {}

    # =====================================
    # 1. USER_ID
    # =====================================

    # lấy các user_id khác 0
    unique_ids = df.loc[df["user_id"] != 0, "user_id"].unique()

    # tạo danh sách số ngẫu nhiên từ 1 → 8000
    random_numbers = random.sample(range(1, 8001), len(unique_ids))

    # mapping id gốc → số encode
    id_map = dict(zip(unique_ids, random_numbers))

    # encode
    df["user_id"] = df["user_id"].apply(
        lambda x: 0 if x == 0 else id_map[x]
    )

    encoders["user_id"] = id_map


    # =====================================
    # 2. GAD7 SEVERITY (ORDERED)
    # =====================================

    gad_mapping = {
        "minimal": 0,
        "mild": 1,
        "moderate": 2,
        "severe": 3
    }

    df["gad_7_severity"] = df["gad_7_severity"].map(gad_mapping)

    encoders["gad_7_severity"] = gad_mapping


    # =====================================
    # 3. PHQ9 SEVERITY (ORDERED)
    # =====================================

    phq_mapping = {
        "none-minimal": 0,
        "mild": 1,
        "moderate": 2,
        "moderately severe": 3,
        "severe": 4
    }

    df["phq_9_severity"] = df["phq_9_severity"].map(phq_mapping)

    encoders["phq_9_severity"] = phq_mapping


    # =====================================
    # 4. ENCODE CATEGORICAL COLUMNS
    # =====================================

    categorical_cols = df.select_dtypes(include="object").columns

    for col in categorical_cols:

        unique_vals = sorted(df[col].dropna().unique())

        mapping = {v: i for i, v in enumerate(unique_vals)}

        df[col] = df[col].map(mapping)

        encoders[col] = mapping


    # =====================================
    # 5. FLOAT → INTEGER
    # =====================================

    float_cols = df.select_dtypes(include="float").columns

    for col in float_cols:

        df[col] = df[col].round().astype(int)


    return df, encoders


# =====================================
# MAIN PIPELINE
# =====================================

if __name__ == "__main__":

    # đọc dataset gốc
    df_raw = pd.read_csv("social_media_mental_health.csv")

    # clean dữ liệu
    df_clean = clean_data(df_raw)

    # encode dữ liệu
    df_encoded, encoders = encode_data(df_clean)

    # lưu file CSV kết quả cuối
    df_encoded.to_csv(
        "after_encoding.csv",
        index=False
    )
