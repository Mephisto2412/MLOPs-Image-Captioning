# app/serve.py
from flask import Flask, request, jsonify
from scripts.inference import Captioner
from PIL import Image
import io

app = Flask(__name__)
captioner = Captioner(model_dir="models")  # ensure models/ contains trained model

@app.route("/caption", methods=["POST"])
def caption():
    if 'image' not in request.files:
        return jsonify({"error": "no image"}), 400
    f = request.files['image'].read()
    img = Image.open(io.BytesIO(f)).convert("RGB")
    text = captioner.caption(img)
    return jsonify({"caption": text})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
