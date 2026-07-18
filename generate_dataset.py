"""""
#STEP 1 — Dataset Generation

#Generates a training dataset from the disease-symptom knowledge base.

#How it works:
  * Each disease has a set of typical symptoms.
  * For each disease we generate N sample "patients".
  * Each patient shows a random subset (60-100%) of the disease's symptoms
    — because in real life not every patient shows every symptom.
  * A small amount of noise (a random unrelated symptom) is added to ~10%
    of samples to make the model robust.
  * Symptoms are one-hot encoded: 1 = present, 0 = absent.

#Output:
  dataset/disease_dataset.csv  (features = symptoms, target = disease)
"""

import os
import random
import pandas as pd

SAMPLES_PER_DISEASE = 150   # 30 diseases x 150 = 4500 rows
NOISE_PROBABILITY = 0.10    # 10% of samples get one random extra symptom
RANDOM_SEED = 42


def generate_dataset():
    random.seed(RANDOM_SEED)
    all_symptoms = get_all_symptoms()
    rows = []

    for disease, info in DISEASE_DATA.items():
        symptoms = info["symptoms"]
        for _ in range(SAMPLES_PER_DISEASE):
            # Patient shows 60-100% of the typical symptoms
            k = random.randint(max(3, int(len(symptoms) * 0.6)), len(symptoms))
            present = set(random.sample(symptoms, k))

            # Occasionally add one unrelated symptom (noise)
            if random.random() < NOISE_PROBABILITY:
                present.add(random.choice(all_symptoms))

            row = {s: (1 if s in present else 0) for s in all_symptoms}
            row["disease"] = disease
            rows.append(row)

    df = pd.DataFrame(rows)
    # Shuffle rows so diseases are mixed
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    return df


if __name__ == "__main__":
    os.makedirs("dataset", exist_ok=True)
    df = generate_dataset()
    df.to_csv("dataset/disease_dataset.csv", index=False)

    print("Dataset generated: dataset/disease_dataset.csv")
    print(f"  Rows (patients)  : {len(df)}")
    print(f"  Features (symptoms): {len(df.columns) - 1}")
    print(f"  Classes (diseases) : {df['disease'].nunique()}")
