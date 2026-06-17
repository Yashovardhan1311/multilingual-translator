from flask import Flask, request, jsonify, render_template
from transformers import M2M100Tokenizer, M2M100ForConditionalGeneration
import torch

app = Flask(__name__)

MODEL_NAME = "facebook/m2m100_418M"

# -------------------------------
# Load Model Once
# -------------------------------
print("🔄 Loading multilingual model...")

tokenizer = M2M100Tokenizer.from_pretrained(MODEL_NAME)
model = M2M100ForConditionalGeneration.from_pretrained(MODEL_NAME)

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

model.to(device)

print(f"✅ Model loaded on device: {device}")

# -------------------------------
# Home Route
# -------------------------------
@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

# -------------------------------
# Translation API
# -------------------------------
@app.route("/translate", methods=["POST"])
def translate():

    data = request.get_json()

    if not data:
        return jsonify({
            "error": "Invalid JSON input"
        }), 400

    text = data.get("text")
    source_lang = data.get("source_lang")
    target_lang = data.get("target_lang")

    if not text:
        return jsonify({
            "error": "Text is required"
        }), 400

    if not source_lang:
        return jsonify({
            "error": "Source language is required"
        }), 400

    if not target_lang:
        return jsonify({
            "error": "Target language is required"
        }), 400

    try:

        # Set source language selected by user
        tokenizer.src_lang = source_lang

        # Get target language ID
        lang_id = tokenizer.get_lang_id(target_lang)

        # Encode text
        encoded = tokenizer(
            text,
            return_tensors="pt"
        ).to(device)

        # Generate translation
        generated_tokens = model.generate(
            **encoded,
            forced_bos_token_id=lang_id,
            max_length=256
        )

        # Decode translation
        translated_text = tokenizer.batch_decode(
            generated_tokens,
            skip_special_tokens=True
        )[0]

        return jsonify({
            "input_text": text,
            "translated_text": translated_text,
            "source_language": source_lang,
            "target_language": target_lang
        })

    except KeyError:
        return jsonify({
            "error": f"Language code '{target_lang}' is not supported"
        }), 400

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500

# -------------------------------
# Run Server
# -------------------------------
if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=8000,
        debug=False
    )