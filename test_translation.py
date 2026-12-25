
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "facebook/nllb-200-distilled-600M"

print("Loading translation model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

print("Model loaded successfully!")

queries = [
    "What punishment applies to an unlicensed driver who causes an accident and injures someone?",
    "What punishment applies to a vehicle owner who allows an unlicensed person to drive?",
    "What happens if a driver causes bodily impairment in a vehicle accident?"
]

for query in queries:
    inputs = tokenizer(
        query,
        return_tensors="pt",
        truncation=True
    )

    translated_tokens = model.generate(
        **inputs,
        forced_bos_token_id=tokenizer.convert_tokens_to_ids("npi_Deva"),
        max_length=128
    )

    translation = tokenizer.batch_decode(
        translated_tokens,
        skip_special_tokens=True
    )[0]

    print("\nEnglish:", query)
    print("Nepali:", translation)
