import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
import joblib
import os

def train_and_save_model():
    """
    This function trains a Random Forest model using the real dataset from data.csv,
    handles categorical features, and saves the entire processing pipeline.
    """
    data_path = os.path.join('data', 'data.csv')
    
    if not os.path.exists(data_path):
        print(f"Error: Data file not found at '{data_path}'")
        print("Please make sure 'data.csv' is inside a 'data' folder.")
        return

    print(f"Loading training data from '{data_path}'...")
    df = pd.read_csv(data_path)

    # Define the features (X) and targets (y)
    # Based on the columns available in the CSV and what can be parsed from G-code
    features = [
        'layer_height', 'wall_thickness', 'infill_density', 'infill_pattern', 
        'nozzle_temperature', 'bed_temperature', 'print_speed', 'material', 'fan_speed'
    ]
    targets = ['tension_strenght', 'roughness', 'elongation']

    X = df[features]
    y = df[targets]

    # Identify categorical and numerical features for preprocessing
    categorical_features = ['infill_pattern', 'material']
    numerical_features = [col for col in features if col not in categorical_features]

    # Create a preprocessing pipeline to handle different data types.
    # OneHotEncoder is used for categorical data to convert it to a numerical format.
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', 'passthrough', numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])

    # Create the full model pipeline
    # This bundles the preprocessing steps and the final regressor model.
    # This is best practice as it prevents data leakage and simplifies prediction.
    model_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
    ])

    print("Training the Random Forest Regressor pipeline...")
    model_pipeline.fit(X, y)
    print("Model training complete.")

    # Save the entire pipeline to a file
    model_filename = 'random_forest_model.joblib'
    joblib.dump(model_pipeline, model_filename)
    print(f"Model pipeline saved successfully as '{model_filename}'")

if __name__ == '__main__':
    # Create data directory if it doesn't exist to avoid errors
    if not os.path.exists('data'):
        os.makedirs('data')
        print("Created 'data' directory. Please place 'data.csv' inside it.")
    train_and_save_model()

