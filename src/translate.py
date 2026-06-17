from transformers import M2M100Tokenizer, M2M100ForConditionalGeneration
import torch

MODEL_NAME = "facebook/m2m100_418M"

def load_model():
print(”— Loading Multilingual Model —”)

tokenizer = M2M100Tokenizer.from_pretrained(MODEL_NAME)
model = M2M100ForConditionalGeneration.from_pretrained(MODEL_NAME)
device = torch.device(
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)
model.to(device)
return tokenizer, model, device

def translate_text(
text,
source_lang,
target_lang,
tokenizer,
model,
device
):
try:

    tokenizer.src_lang = source_lang
    lang_id = tokenizer.get_lang_id(target_lang)
    encoded = tokenizer(
        text,
        return_tensors="pt"
    ).to(device)
    generated_tokens = model.generate(
        **encoded,
        forced_bos_token_id=lang_id,
        max_length=256
    )
    translated_text = tokenizer.batch_decode(
        generated_tokens,
        skip_special_tokens=True
    )[0]
    return translated_text
except Exception as e:
    return f"Error: {str(e)}"

if name == “main”:

tokenizer, model, device = load_model()
print("\n🌍 Universal Translator (100 Languages) 🌍")
while True:
    source_lang = input(
        "\nSource Language Code (en, hi, fr, de, es...) or q: "
    ).strip().lower()
    if source_lang == "q":
        break
    target_lang = input(
        "Target Language Code: "
    ).strip().lower()
    text = input(
        "Enter text: "
    ).strip()
    if not text:
        continue
    print("\nTranslating...")
    result = translate_text(
        text,
        source_lang,
        target_lang,
        tokenizer,
        model,
        device
    )
    print("\nResult:")
    print(result)
    print("-" * 50)