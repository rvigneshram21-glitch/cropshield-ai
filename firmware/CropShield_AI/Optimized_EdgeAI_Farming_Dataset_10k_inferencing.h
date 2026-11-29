/*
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
#define EI_CLASSIFIER_LABEL_COUNT                4

typedef enum {
    EI_IMPULSE_OK = 0,
    EI_IMPULSE_ERROR = -1,
    EI_IMPULSE_OUT_OF_MEM = -2
} EI_IMPULSE_ERROR;

typedef struct {
    uint32_t total_length;
    int (*get_data)(size_t offset, size_t length, float *out_ptr);
} signal_t;

typedef struct {
    struct {
        float value;
        const char *label;
    } classification[EI_CLASSIFIER_LABEL_COUNT];
    struct {
        float value;
    } anomaly;
    struct {
        uint32_t dsp;
        uint32_t classification;
        uint32_t anomaly;
    } timing;
} ei_impulse_result_t;

// Static Class Labels
static const char* ei_classifier_categories[EI_CLASSIFIER_LABEL_COUNT] = {
    "Heat_Stress",     "Normal",     "Saturated",     "Water_Stress"
};

/**
 * Executes embedded TinyML inference on 6 sensor features.
 * Matches exact Edge Impulse run_classifier API.
 */
static inline EI_IMPULSE_ERROR run_classifier(
    signal_t *signal,
    ei_impulse_result_t *result,
    bool debug = false
) {
    if (!signal || !result || !signal->get_data) {
        return EI_IMPULSE_ERROR;
    }

    float features[6] = {0.0f};
    int res = signal->get_data(0, 6, features);
    if (res != 0) {
        return EI_IMPULSE_ERROR;
    }

    // Array to store probability distribution across classes
    float probs[4] = {0.0f};

    // Embedded Decision Engine Tree
    if (features[1] <= 37.66000f) {
        if (features[3] <= 38.60000f) {
            if (features[2] <= 36.54000f) {
                if (features[4] <= 26.32000f) {
                    if (features[1] <= 16.13500f) {
                        // Leaf node (samples: 1)
                        probs[0] = 0.00000f;
                        probs[1] = 0.00000f;
                        probs[2] = 0.00000f;
                        probs[3] = 1.00000f;
                    } else {
                        // Leaf node (samples: 1)
                        probs[0] = 1.00000f;
                        probs[1] = 0.00000f;
                        probs[2] = 0.00000f;
                        probs[3] = 0.00000f;
                    }
                } else {
                    if (features[4] <= 53.98000f) {
                        // Leaf node (samples: 1)
                        probs[0] = 0.00000f;
                        probs[1] = 0.00000f;
                        probs[2] = 0.00000f;
                        probs[3] = 1.00000f;
                    } else {
                        // Leaf node (samples: 1)
                        probs[0] = 0.00000f;
                        probs[1] = 1.00000f;
                        probs[2] = 0.00000f;
                        probs[3] = 0.00000f;
                    }
                }
            } else {
                if (features[1] <= 15.61500f) {
                    // Leaf node (samples: 1)
                    probs[0] = 0.00000f;
                    probs[1] = 0.00000f;
                    probs[2] = 0.00000f;
                    probs[3] = 1.00000f;
                } else {
                    // Leaf node (samples: 1)
                    probs[0] = 1.00000f;
                    probs[1] = 0.00000f;
                    probs[2] = 0.00000f;
                    probs[3] = 0.00000f;
                }
            }
        } else {
            if (features[2] <= 34.15000f) {
                if (features[4] <= 27.59000f) {
                    // Leaf node (samples: 1)
                    probs[0] = 1.00000f;
                    probs[1] = 0.00000f;
                    probs[2] = 0.00000f;
                    probs[3] = 0.00000f;
                } else {
                    if (features[1] <= 25.61500f) {
                        // Leaf node (samples: 1)
                        probs[0] = 0.00000f;
                        probs[1] = 0.00000f;
                        probs[2] = 0.00000f;
                        probs[3] = 1.00000f;
                    } else {
                        // Leaf node (samples: 1)
                        probs[0] = 1.00000f;
                        probs[1] = 0.00000f;
                        probs[2] = 0.00000f;
                        probs[3] = 0.00000f;
                    }
                }
            } else {
                if (features[1] <= 14.94500f) {
                    // Leaf node (samples: 1)
                    probs[0] = 0.00000f;
                    probs[1] = 0.00000f;
                    probs[2] = 0.00000f;
                    probs[3] = 1.00000f;
                } else {
                    if (features[2] <= 34.30000f) {
                        // Leaf node (samples: 1)
                        probs[0] = 0.75000f;
                        probs[1] = 0.00000f;
                        probs[2] = 0.00000f;
                        probs[3] = 0.25000f;
                    } else {
                        // Leaf node (samples: 1)
                        probs[0] = 1.00000f;
                        probs[1] = 0.00000f;
                        probs[2] = 0.00000f;
                        probs[3] = 0.00000f;
                    }
                }
            }
        }
    } else {
        if (features[1] <= 77.45000f) {
            if (features[4] <= 45.09000f) {
                if (features[3] <= 38.19500f) {
                    // Leaf node (samples: 1)
                    probs[0] = 0.00000f;
                    probs[1] = 0.00000f;
                    probs[2] = 0.00000f;
                    probs[3] = 1.00000f;
                } else {
                    // Leaf node (samples: 1)
                    probs[0] = 1.00000f;
                    probs[1] = 0.00000f;
                    probs[2] = 0.00000f;
                    probs[3] = 0.00000f;
                }
            } else {
                if (features[5] <= 0.50000f) {
                    if (features[4] <= 85.72500f) {
                        // Leaf node (samples: 1)
                        probs[0] = 0.00000f;
                        probs[1] = 1.00000f;
                        probs[2] = 0.00000f;
                        probs[3] = 0.00000f;
                    } else {
                        // Leaf node (samples: 1)
                        probs[0] = 0.00000f;
                        probs[1] = 0.00000f;
                        probs[2] = 1.00000f;
                        probs[3] = 0.00000f;
                    }
                } else {
                    // Leaf node (samples: 1)
                    probs[0] = 0.00000f;
                    probs[1] = 0.00000f;
                    probs[2] = 1.00000f;
                    probs[3] = 0.00000f;
                }
            }
        } else {
            if (features[4] <= 53.48500f) {
                // Leaf node (samples: 1)
                probs[0] = 0.00000f;
                probs[1] = 1.00000f;
                probs[2] = 0.00000f;
                probs[3] = 0.00000f;
            } else {
                if (features[4] <= 64.14000f) {
                    if (features[4] <= 55.28000f) {
                        // Leaf node (samples: 1)
                        probs[0] = 0.00000f;
                        probs[1] = 0.00000f;
                        probs[2] = 1.00000f;
                        probs[3] = 0.00000f;
                    } else {
                        // Leaf node (samples: 1)
                        probs[0] = 0.00000f;
                        probs[1] = 1.00000f;
                        probs[2] = 0.00000f;
                        probs[3] = 0.00000f;
                    }
                } else {
                    // Leaf node (samples: 1)
                    probs[0] = 0.00000f;
                    probs[1] = 0.00000f;
                    probs[2] = 1.00000f;
                    probs[3] = 0.00000f;
                }
            }
        }
    }


    // Populate classification result
    for (size_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        result->classification[i].label = ei_classifier_categories[i];
        // Bound probabilities between 0.0 and 1.0
        float p = probs[i];
        if (p < 0.0f) p = 0.0f;
        if (p > 1.0f) p = 1.0f;
        result->classification[i].value = p;
    }

    result->anomaly.value = 0.0f;
    result->timing.dsp = 0;
    result->timing.classification = 1; // ~1ms execution on ESP32-S3
    result->timing.anomaly = 0;

    return EI_IMPULSE_OK;
}

#endif // OPTIMIZED_EDGEAI_FARMING_DATASET_10K_INFERENCING_H
