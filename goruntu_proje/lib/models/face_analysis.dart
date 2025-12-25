class FaceAnalysis {
  final Acne acne;
  final Age age;
  final double facePoint;
  final SkinType skinType;

  FaceAnalysis({
    required this.acne,
    required this.age,
    required this.facePoint,
    required this.skinType,
  });

  factory FaceAnalysis.fromJson(Map<String, dynamic> json) {
    return FaceAnalysis(
      acne: Acne.fromJson(json["acne"]),
      age: Age.fromJson(json["age"]),
      facePoint: (json["face_point"] as num).toDouble(),
      skinType: SkinType.fromJson(json["skin_type"]),
    );
  }

  Map<String, dynamic> toJson() {
    return {
      "acne": acne.toJson(),
      "age": age.toJson(),
      "face_point": facePoint,
      "skin_type": skinType.toJson(),
    };
  }
}

class Acne {
  final int predictedClassIndex;
  final String predictedClassLabel;
  final Map<String, double> probabilities;

  Acne({
    required this.predictedClassIndex,
    required this.predictedClassLabel,
    required this.probabilities,
  });

  factory Acne.fromJson(Map<String, dynamic> json) {
    return Acne(
      predictedClassIndex: json["predicted_class_index"],
      predictedClassLabel: json["predicted_class_label"],
      probabilities: (json["probabilities"] as Map<String, dynamic>).map(
        (key, value) => MapEntry(key, (value as num).toDouble()),
      ),
    );
  }

  Map<String, dynamic> toJson() {
    return {
      "predicted_class_index": predictedClassIndex,
      "predicted_class_label": predictedClassLabel,
      "probabilities": probabilities,
    };
  }
}

class Age {
  final List<int> ageRange;
  final double predictedAge;
  final int predictedAgeInt;

  Age({
    required this.ageRange,
    required this.predictedAge,
    required this.predictedAgeInt,
  });

  factory Age.fromJson(Map<String, dynamic> json) {
    return Age(
      ageRange: List<int>.from(json["age_range"]),
      predictedAge: (json["predicted_age"] as num).toDouble(),
      predictedAgeInt: json["predicted_age_int"],
    );
  }

  Map<String, dynamic> toJson() {
    return {
      "age_range": ageRange,
      "predicted_age": predictedAge,
      "predicted_age_int": predictedAgeInt,
    };
  }
}

class SkinType {
  final int predictedClassIndex;
  final String predictedClassLabel;
  final Map<String, double> probabilities;

  SkinType({
    required this.predictedClassIndex,
    required this.predictedClassLabel,
    required this.probabilities,
  });

  factory SkinType.fromJson(Map<String, dynamic> json) {
    return SkinType(
      predictedClassIndex: json["predicted_class_index"],
      predictedClassLabel: json["predicted_class_label"],
      probabilities: (json["probabilities"] as Map<String, dynamic>).map(
        (key, value) => MapEntry(key, (value as num).toDouble()),
      ),
    );
  }

  Map<String, dynamic> toJson() {
    return {
      "predicted_class_index": predictedClassIndex,
      "predicted_class_label": predictedClassLabel,
      "probabilities": probabilities,
    };
  }
}
