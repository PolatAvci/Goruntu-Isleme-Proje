def calculate_age_point(age, max_age=60):
    if age <= 20:
        return 4
    return max(0, 4 - ((age - 20) / ((max_age - 20) / 4)))


def calculate_face_point(points, CONFIG=None):

    if CONFIG is None:
        CONFIG = {
            "skin_points": {3: 3, 2: 2, 1: 1, 0: 1},
            "acne_points": {3: 0, 2: 1, 1: 3, 0: 4},

            "age_max_point": 4,

            "weights": {
                "skin": 0.35,
                "age": 0.30,
                "acne": 0.35
            },

            "min_score": 25
        }

    # ------------------ VERİLER ------------------
    skin_idx = points["skin_type"]["predicted_class_index"]
    acne_idx = points["acne"]["predicted_class_index"]
    age = points["age"]["predicted_age_int"]

    skin_label = points["skin_type"]["predicted_class_label"]
    acne_label = points["acne"]["predicted_class_label"]

    skin_prob = points["skin_type"]["probabilities"][skin_label]
    acne_prob = points["acne"]["probabilities"][acne_label]

    # ------------------ PUANLAR ------------------
    skin_point = CONFIG["skin_points"].get(skin_idx, 0)
    acne_point = CONFIG["acne_points"].get(acne_idx, 0)
    age_point = calculate_age_point(age)

    # ------------------ MAX PUANLAR ------------------
    max_points = {
        "skin": max(CONFIG["skin_points"].values()),
        "acne": max(CONFIG["acne_points"].values()),
        "age": CONFIG["age_max_point"]
    }

    w = CONFIG["weights"]

    # ------------------ NORMALIZED SCORE ------------------
    normalized_score = (
        (skin_point / max_points["skin"]) * skin_prob * w["skin"] +
        (age_point / max_points["age"]) * w["age"] +
        (acne_point / max_points["acne"]) * acne_prob * w["acne"]
    )

    final_score = round(normalized_score * 100, 2)

    if final_score < CONFIG["min_score"]:
        final_score = CONFIG["min_score"]

    return final_score

