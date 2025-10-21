import re
import joblib
from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pandas as pd
from skopt import gp_minimize
from skopt.space import Real, Integer, Categorical
from skopt.utils import use_named_args

# Initialize Flask App
app = Flask(__name__, static_folder=".", static_url_path="")
CORS(app)  # Enable Cross-Origin Resource Sharing

# --- LOAD MODEL AND NORMALIZATION STATS ---
try:
    model = joblib.load("random_forest_model.joblib")
    df = pd.read_csv("data/data.csv")
    normalization_stats = {
        "tension_strenght": {
            "min": df["tension_strenght"].min(),
            "max": df["tension_strenght"].max(),
        },
        "roughness": {"min": df["roughness"].min(), "max": df["roughness"].max()},
        "elongation": {"min": df["elongation"].min(), "max": df["elongation"].max()},
    }
except FileNotFoundError:
    print("\nERROR: Model file or data file not found.")
    print(
        "Please run 'python train_model.py' first to generate the model file and ensure 'data/data.csv' exists.\n"
    )
    exit()

# --- SERVER STATE ---
# This will hold the settings from the last uploaded file.
# Note: This simple state is for single-user operation.
last_uploaded_settings = {}


# --- G-CODE PARSER ---
def parse_gcode(gcode_content):
    """Parses G-code text to extract key slicer settings based on specified conventions."""

    # Isolate the configuration block if it exists, otherwise use the whole file
    config_block_match = re.search(
        r"; CONFIG_BLOCK_START\n(.*?)\n; CONFIG_BLOCK_END", gcode_content, re.DOTALL
    )
    parse_content = config_block_match.group(1) if config_block_match else gcode_content

    settings = {}
    # Naming conventions: {data.csv_name: g-code_regex}
    # Corrected regex to handle leading semicolons and whitespace
    param_regex = {
        "layer_height": r";\s*layer_height\s*=\s*([\d.]+)",
        "infill_density": r";\s*sparse_infill_density\s*=\s*([\d.]+)%",
        "infill_pattern": r";\s*sparse_infill_pattern\s*=\s*(\w+)",
        "nozzle_temperature": r";\s*nozzle_temperature\s*=\s*([\d.]+)",
        "bed_temperature": r";\s*hot_plate_temp\s*=\s*([\d.]+)",
        "print_speed": r";\s*outer_wall_speed\s*=\s*([\d.]+)",  # Corrected to use outer_wall_speed
        "material": r";\s*filament_type\s*=\s*(\w+)",
        "fan_speed": r";\s*fan_speed_min\s*=\s*([\d.]+)",
    }

    defaults = {
        "layer_height": 0.2,
        "wall_thickness": 1.2,
        "infill_density": 20.0,
        "infill_pattern": "grid",
        "nozzle_temperature": 215.0,
        "bed_temperature": 60.0,
        "print_speed": 50.0,
        "material": "pla",
        "fan_speed": 100.0,
    }

    # Process standard parameters from the regex dictionary
    for key, regex in param_regex.items():
        match = re.search(regex, parse_content, re.IGNORECASE)
        if match:
            value = match.group(1)
            try:
                settings[key] = float(value)
            except ValueError:
                settings[key] = value.lower()
        else:
            settings[key] = defaults[key]

    # Fallback for print_speed if outer_wall_speed is not found
    if settings.get("print_speed") == defaults["print_speed"]:
        match = re.search(
            r";\s*print_speed\s*=\s*([\d.]+)", parse_content, re.IGNORECASE
        )
        if match:
            settings["print_speed"] = float(match.group(1))

    # Special handling for Wall Thickness with multiple fallbacks
    wall_thickness_found = False
    nozzle_dia_match = re.search(
        r";\s*nozzle_diameter\s*=\s*([\d.]+)", parse_content, re.IGNORECASE
    )
    inner_width_match = re.search(
        r";\s*inner_wall_line_width\s*=\s*([\d.]+)(%)?", parse_content, re.IGNORECASE
    )
    outer_width_match = re.search(
        r";\s*outer_wall_line_width\s*=\s*([\d.]+)(%)?", parse_content, re.IGNORECASE
    )
    wall_loops_match = re.search(
        r";\s*wall_loops\s*=\s*(\d+)", parse_content, re.IGNORECASE
    )

    # METHOD 1: Accurate calculation based on widths and loops
    if (
        nozzle_dia_match
        and inner_width_match
        and outer_width_match
        and wall_loops_match
    ):
        try:
            nozzle_dia = float(nozzle_dia_match.group(1))
            wall_loops = int(wall_loops_match.group(1))

            # Calculate inner wall actual width, handling percentages
            inner_width_val = float(inner_width_match.group(1))
            if inner_width_match.group(2) == "%":
                inner_width_val /= 100.0
            inner_wall_actual_width = nozzle_dia * inner_width_val

            # Calculate outer wall actual width, handling percentages
            outer_width_val = float(outer_width_match.group(1))
            if outer_width_match.group(2) == "%":
                outer_width_val /= 100.0
            outer_wall_actual_width = nozzle_dia * outer_width_val

            # Total thickness = outer wall + (inner walls)
            calculated_thickness = outer_wall_actual_width + (
                inner_wall_actual_width * (wall_loops - 1)
            )
            settings["wall_thickness"] = round(calculated_thickness, 2)
            wall_thickness_found = True
        except (ValueError, IndexError):
            pass  # Calculation failed, proceed to fallbacks

    # METHOD 2: Fallback to direct parameter if calculation fails
    if not wall_thickness_found:
        wall_match = re.search(
            r";\s*wall_thickness\s*=\s*([\d.]+)", parse_content, re.IGNORECASE
        )
        if wall_match:
            settings["wall_thickness"] = float(wall_match.group(1))
        else:
            settings["wall_thickness"] = defaults["wall_thickness"]

    # Handle fan_speed fallback (some slicers use a different key)
    if settings.get("fan_speed") == defaults["fan_speed"]:
        match = re.search(r";\s*fan_speed\s*=\s*([\d.]+)", gcode_content, re.IGNORECASE)
        if match:
            settings["fan_speed"] = float(match.group(1))

    return settings


# --- ML PREDICTION ENGINE ---
def get_predictions(settings):
    """Generates predictions using the loaded ML pipeline."""
    input_df = pd.DataFrame([settings])
    predictions_array = model.predict(input_df)[0]
    return {
        "tension_strenght": round(predictions_array[0], 2),
        "roughness": round(predictions_array[1], 2),
        "elongation": round(predictions_array[2], 2),
    }


# --- OPTIMIZATION ENGINE ---
# Define the complete search space
search_space = [
    Real(0.02, 0.3, name="layer_height"),
    Integer(1, 10, name="wall_thickness"),
    Integer(10, 100, name="infill_density"),
    Categorical(["grid", "honeycomb"], name="infill_pattern"),
    Integer(190, 250, name="nozzle_temperature"),
    Integer(60, 80, name="bed_temperature"),
    Integer(30, 150, name="print_speed"),
    Categorical(["pla", "abs"], name="material"),  # Increased range for print_speed
    Integer(0, 100, name="fan_speed"),
]

# Global dictionary to hold optimization goals
optimization_globals = {"goals": []}


def calculate_composite_score(predictions):
    """Calculates a composite score from predictions based on global goals."""
    normalized_scores = []
    for goal in optimization_globals["goals"]:
        value, stats = predictions[goal], normalization_stats[goal]
        normalized_value = (
            (value - stats["min"]) / (stats["max"] - stats["min"])
            if (stats["max"] - stats["min"]) != 0
            else 0
        )
        score = 1.0 - normalized_value if goal == "roughness" else normalized_value
        normalized_scores.append(score)
    return np.mean(normalized_scores) if normalized_scores else 0


# --- API ENDPOINTS ---
@app.route("/upload", methods=["POST"])
def upload_file():
    global last_uploaded_settings
    if "gcode" not in request.files:
        return jsonify({"error": "No file part"}), 400
    file = request.files["gcode"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400
    if file:
        gcode_content = file.read().decode("utf-8", errors="ignore")
        settings = parse_gcode(gcode_content)
        predictions = get_predictions(settings)
        last_uploaded_settings = settings  # Store settings for the optimizer
        return jsonify({"settings": settings, "predictions": predictions})


@app.route("/optimize", methods=["POST"])
def optimize_parameters():
    global optimization_globals, last_uploaded_settings
    if not last_uploaded_settings:
        return jsonify({"error": "Please upload a G-code file before optimizing."}), 400

    data = request.get_json()
    if not data or "goals" not in data or not data["goals"]:
        return jsonify({"error": "No optimization goals provided"}), 400

    optimization_globals["goals"] = data["goals"]
    locked_parameters = data.get("locked_parameters", {})

    # Enforce that bed/nozzle temperature and material are always locked to their current values
    for param_to_lock in ["bed_temperature", "nozzle_temperature", "material"]:
        if param_to_lock in last_uploaded_settings:
            locked_parameters[param_to_lock] = last_uploaded_settings[param_to_lock]

    # Create a dynamic search space that excludes locked parameters
    dynamic_search_space = [
        dim for dim in search_space if dim.name not in locked_parameters
    ]

    # Define the objective function within this scope to access locked_parameters
    @use_named_args(dynamic_search_space)
    def objective(**dynamic_params):
        # Combine locked parameters with the current dynamic ones for prediction
        full_params = {**locked_parameters, **dynamic_params}
        predictions = get_predictions(full_params)
        composite_score = calculate_composite_score(predictions)
        return -composite_score  # gp_minimize minimizes the objective

    if not dynamic_search_space:
        return jsonify(
            {
                "recommendedSettings": locked_parameters,
                "optimizedPredictions": get_predictions(locked_parameters),
            }
        )

    result = gp_minimize(
        objective, dynamic_search_space, n_calls=50, random_state=42, n_jobs=-1
    )

    # Combine locked parameters with the best found dynamic parameters
    best_dynamic_settings = {
        dim.name: value for dim, value in zip(dynamic_search_space, result.x)
    }
    best_settings = {**locked_parameters, **best_dynamic_settings}

    optimized_predictions = get_predictions(best_settings)

    # Sanitize for JSON
    for key, value in best_settings.items():
        if isinstance(value, np.integer):
            best_settings[key] = int(value)
        elif isinstance(value, np.floating):
            best_settings[key] = float(round(value, 2))

    return jsonify(
        {
            "recommendedSettings": best_settings,
            "optimizedPredictions": optimized_predictions,
        }
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
