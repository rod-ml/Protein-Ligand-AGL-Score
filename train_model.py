import pandas as pd
import os
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from feature_extracter import generate_full_feature_vector
from tqdm import tqdm

if os.path.exists("final_features.parquet"):
    print("Final features file found. Beginning model training...")
    final_features_df = pd.read_parquet("final_features.parquet")
    X = final_features_df.drop('pkd', axis=1)
    y = final_features_df['pkd']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("\nTraining Gradient Boosting Regressor model...")
    gbt_model = GradientBoostingRegressor(n_estimators=100, random_state=42, verbose=1)
    gbt_model.fit(X_train, y_train)

    print("model training complete.")
    train_score = gbt_model.score(X_train, y_train)
    test_score = gbt_model.score(X_test, y_test)

    print(f"Model R^2 score on trianing data: {train_score: .4f}")
    print(f"Model R^2 score on testing data: {test_score:.4f}")

else:
    print("Final features file not found. Generating features from master data file...")
    data_file = "master_complex_data.parquet"
    master_df = pd.read_parquet('master_complex_data.parquet')

    print("Generating full feature vectors for all complexes...")
    all_features = []
    for index, row in tqdm(master_df.iterrows(), total=len(master_df)):
        complex_data = row.to_dict()
        features = generate_full_feature_vector(complex_data)
        features["pdb_id"] = complex_data["pdb_id"]
        all_features.append(features)

    features_df = pd.DataFrame(all_features).set_index("pdb_id")

    final_df = features_df.join(master_df.set_index('pdb_id')['pkd'])
    final_df = final_df.fillna(0)
    final_df.to_parquet('final_features.parquet')
    print("Final features saved to final_features.parquet. Please rerun the script to train the model.")

