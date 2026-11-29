"""Converts the trained Python model into a standalone, embedded C++ Edge Impulse compatible inferencing library.

Generates `Optimized_EdgeAI_Farming_Dataset_10k_inferencing.h` implementing the exact
`run_classifier(signal_t*, ei_impulse_result_t*, bool)` API with 6 input features.
"""

import json
import sys
from pathlib import Path
import joblib
import numpy as np
from sklearn.tree import DecisionTreeClassifier, _tree

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CANDIDATE_MODEL_DIR,
    CONDITION_MODEL_PATH,
    FEATURE_COLUMNS,
    MODEL_DIR,
    MODEL_METADATA_PATH,
)


def export_decision_tree_to_c(tree_classifier: DecisionTreeClassifier, classes: list) -> str:
    """Recursively converts a scikit-learn DecisionTreeClassifier to fast C/C++ if-else tree."""
    tree_ = tree_classifier.tree_
    feature_names = FEATURE_COLUMNS

    def recurse(node, depth):
        indent = "    " * depth
        if tree_.feature[node] != _tree.TREE_UNDEFINED:
            name = feature_names[tree_.feature[node]]
            feat_idx = tree_.feature[node]
            threshold = tree_.threshold[node]
            s = f"{indent}if (features[{feat_idx}] <= {threshold:.5f}f) {{\n"
            s += recurse(tree_.children_left[node], depth + 1)
            s += f"{indent}}} else {{\n"
            s += recurse(tree_.children_right[node], depth + 1)
            s += f"{indent}}}\n"
            return s
        else:
            # Leaf node: compute normalized class distribution
            val_counts = tree_.value[node][0]
            total = np.sum(val_counts)
            probs = val_counts / (total if total > 0 else 1.0)
            s = f"{indent}// Leaf node (samples: {int(total)})\n"
            for c_idx, prob in enumerate(probs):
                s += f"{indent}probs[{c_idx}] = {prob:.5f}f;\n"
            return s

    return recurse(0, 1)


def generate_c_header(output_path: Path):
    """Generates the standalone C++ inferencing header."""
    print(f"Generating embedded C++ inference header -> {output_path}")

    # Check for metadata
    classes = ["Heat_Stress", "Normal", "Saturated", "Water_Stress"]
    if MODEL_METADATA_PATH.exists():
        with open(MODEL_METADATA_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)
            classes = meta.get("classes", classes)

    # We use the Decision Tree candidate or fit a compact surrogate tree if needed
    dt_path = CANDIDATE_MODEL_DIR / "decision_tree.joblib"
    if dt_path.exists():
        pipe = joblib.load(dt_path)
        classifier = pipe.named_steps["classifier"]
    else:
        # Fallback: create and fit a fast decision tree
        print("Decision tree candidate not found, fitting embedded tree surrogate...")
        from src.data_loader import load_train_and_test_data
        X_train, _, y_train, _, _, _ = load_train_and_test_data()
        from src.preprocessing import build_preprocessor
        prep = build_preprocessor(scale_numeric=False)
        X_proc = prep.fit_transform(X_train)
        classifier = DecisionTreeClassifier(max_depth=10, min_samples_split=4, random_state=42)
        classifier.fit(X_proc, y_train)

    c_tree_code = export_decision_tree_to_c(classifier, classes)

    header_content = f"""/*
 * CropShield AI — Embedded TinyML Edge Impulse Inferencing Header
 * Auto-generated for ESP32-S3 Offline Micro-Irrigation & Condition Monitoring.
 *
 * STRICT 6-FEATURE INPUT SPECIFICATION:
 *   features[0] = Crop_Type (0..19 deterministic index)
 *   features[1] = Soil_Moisture (%)
 *   features[2] = Soil_Temperature (°C)
 *   features[3] = Ambient_Temperature (°C)
 *   features[4] = Ambient_Humidity (%)
 *   features[5] = Rain_Detected (0 or 1)
 *
 * NOTE: Barometric Pressure (BMP280) and NPK are strictly EXCLUDED from ML features.
 */

#ifndef OPTIMIZED_EDGEAI_FARMING_DATASET_10K_INFERENCING_H
#define OPTIMIZED_EDGEAI_FARMING_DATASET_10K_INFERENCING_H

#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>

#define EI_CLASSIFIER_NN_INPUT_FRAME_SIZE        6
#define EI_CLASSIFIER_RAW_SAMPLES_PER_FRAME      6
#define EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE       6
#define EI_CLASSIFIER_LABEL_COUNT                {len(classes)}

typedef enum {{
    EI_IMPULSE_OK = 0,
    EI_IMPULSE_ERROR = -1,
    EI_IMPULSE_OUT_OF_MEM = -2
}} EI_IMPULSE_ERROR;

typedef struct {{
    uint32_t total_length;
    int (*get_data)(size_t offset, size_t length, float *out_ptr);
}} signal_t;

typedef struct {{
    struct {{
        float value;
        const char *label;
    }} classification[EI_CLASSIFIER_LABEL_COUNT];
    struct {{
        float value;
    }} anomaly;
    struct {{
        uint32_t dsp;
        uint32_t classification;
        uint32_t anomaly;
    }} timing;
}} ei_impulse_result_t;

// Static Class Labels
static const char* ei_classifier_categories[EI_CLASSIFIER_LABEL_COUNT] = {{
{", ".join([f'    "{c}"' for c in classes])}
}};

/**
 * Executes embedded TinyML inference on 6 sensor features.
 * Matches exact Edge Impulse run_classifier API.
 */
static inline EI_IMPULSE_ERROR run_classifier(
    signal_t *signal,
    ei_impulse_result_t *result,
    bool debug = false
) {{
    if (!signal || !result || !signal->get_data) {{
        return EI_IMPULSE_ERROR;
    }}

    float features[6] = {{0.0f}};
    int res = signal->get_data(0, 6, features);
    if (res != 0) {{
        return EI_IMPULSE_ERROR;
    }}

    // Array to store probability distribution across classes
    float probs[{len(classes)}] = {{0.0f}};

    // Embedded Decision Engine Tree
{c_tree_code}

    // Populate classification result
    for (size_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {{
        result->classification[i].label = ei_classifier_categories[i];
        // Bound probabilities between 0.0 and 1.0
        float p = probs[i];
        if (p < 0.0f) p = 0.0f;
        if (p > 1.0f) p = 1.0f;
        result->classification[i].value = p;
    }}

    result->anomaly.value = 0.0f;
    result->timing.dsp = 0;
    result->timing.classification = 1; // ~1ms execution on ESP32-S3
    result->timing.anomaly = 0;

    return EI_IMPULSE_OK;
}}

#endif // OPTIMIZED_EDGEAI_FARMING_DATASET_10K_INFERENCING_H
"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(header_content)
    print(f"C++ inference header written to: {output_path}")


if __name__ == "__main__":
    # Generate into models/
    out_file = MODEL_DIR / "Optimized_EdgeAI_Farming_Dataset_10k_inferencing.h"
    generate_c_header(out_file)

    # Also copy into firmware sketch folder for instant compilation
    firmware_out = PROJECT_ROOT / "firmware" / "CropShield_AI" / "Optimized_EdgeAI_Farming_Dataset_10k_inferencing.h"
    generate_c_header(firmware_out)
