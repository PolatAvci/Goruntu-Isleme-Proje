import os
from pathlib import Path
from flask import Flask, request, jsonify
from flask_cors import CORS
from ai_models.age_model import AgeModel
from ai_models.acne_model import AcneModel
from ai_models.skin_type_model import SkinTypeModel
from services.calculate_face_point import calculate_face_point
from dto.response import Response


app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"
CORS(app)
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

BASE_DIR = Path(__file__).resolve().parent


skin_type_model = SkinTypeModel(model_path=f"{BASE_DIR}/ai_weights/skin_type_model.pth")
age_model = AgeModel(model_path=f"{BASE_DIR}/ai_weights/age_model.pth")
acne_model = AcneModel(model_path=f"{BASE_DIR}/ai_weights/acne_model.pth")

@app.route('/api/predict-skin-type', methods=['POST'])
def predict_skin_type():
    if 'file' not in request.files:
        return jsonify(Response.error(status=400, message="File not found").to_dict())
    
    file = request.files['file']
    if file.filename == '':
        return jsonify(Response.error(status=400, message="No selected file").to_dict())

    try:
        result = skin_type_model.predict(file.read())  # byte image'i read ile al
    except Exception as e:
        return jsonify(Response.error(status=500, message=str(e)).to_dict())

    return jsonify(Response.success(data=result).to_dict())


@app.route('/api/predict-age', methods=['POST'])
def predict_age():
    if 'file' not in request.files:
        return jsonify(Response.error(status=400, message="File not found").to_dict())

    file = request.files['file']
    if file.filename == '':
        return jsonify(Response.error(status=400, message="No selected file").to_dict())

    try:
        result = age_model.predict(file.read())  # byte image'i read ile al
    except Exception as e:
        return jsonify(Response.error(status=500, message=str(e)).to_dict())

    return jsonify(Response.success(data=result).to_dict())



@app.route('/api/predict-acne', methods=['POST'])
def predict_acne():
    if 'file' not in request.files:
        return jsonify(Response.error(status=400, message="File not found").to_dict())

    file = request.files['file']
    if file.filename == '':
        return jsonify(Response.error(status=400, message="No selected file").to_dict())

    try:
        result = acne_model.predict(file.read())  # byte image'i read ile al
    except Exception as e:
        return jsonify(Response.error(status=500, message=str(e)).to_dict())

    return jsonify(Response.success(data=result).to_dict())



@app.route('/api/predict-all', methods=['POST'])
def predict_all():
    if 'file' not in request.files:
        return jsonify(Response.error(status=400, message="File not found").to_dict())

    file = request.files['file']
    if file.filename == '':
        return jsonify(Response.error(status=400, message="No selected file").to_dict())

    try:
        image = file.read()
        skin_type_result = skin_type_model.predict(image)
        age_result = age_model.predict(image)
        acne_result = acne_model.predict(image)

    except Exception as e:
        return jsonify(Response.error(status=500, message=str(e)).to_dict())

    data = {
        "skin_type": skin_type_result,
        "age": age_result,
        "acne": acne_result
    }

    face_point = calculate_face_point(data)

    data["face_point"] = face_point

    return jsonify(Response.success(data=data).to_dict())


if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000)