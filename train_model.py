import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from feature_extracter import generate_full_feature_vector

data_file = "master_complex_data.parquet"
master_df = pd.read_parquet('master_complex_data.parquet')

print("Generating full feature vectors for all complexes...")
all_features = []
for index, row in master_df.iterrows():
    print(f"Processing {row['pdb_id']}...")
    complex_data = row.to_dict()
    features = generate_full_feature_vector(complex_data)
    features["pdb_id"] = complex_data["pdb_id"]
    all_features.append(features)

features_df = pd.DataFrame(all_features).set_index("pdb_id")

final_df = features_df.join(master_df.set_index('pdb_id')['pkd'])
final_df = final_df.dropna()
final_df.to_parquet('final_features.parquet')

X = final_df.drop('pkd', axis=1)
y = final_df['pkd']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\nTraining Gradient Boosting Regressor model...")
gbt_model = GradientBoostingRegressor(n_estimators=100, random_state=42, verbose=1)
gbt_model.fit(X_train, y_train)

print("model training complete.")
train_score = gbt_model.score(X_train, y_train)
test_score = gbt_model.score(X_test, y_test)

print(f"Model R^2 score on trianing data: {train_score: .4f}")
print(f"Model R^2 score on testing data: {test_score:.4f}")

