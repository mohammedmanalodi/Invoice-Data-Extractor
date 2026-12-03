"""Turn a photo or scan of an invoice into structured JSON and CSV.

PaddleOCR reads the text, then Mistral-7B-Instruct picks out the invoice
number, dates, customer, line items and GST totals.

    python invoice_parsing.py invoice.jpg
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd
import torch
from paddleocr import PaddleOCR
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.1"

PROMPT = """You are reading the OCR text of an invoice. Return only a JSON object with these keys:
"Invoice Number", "Invoice Date", "Customer Name", "Customer Address",
"Purchased Items" (a list of objects with "Item Name", "Quantity", "Rate", "Amount"),
"CGST", "SGST", "Taxable Value", "Total Amount".
Use numbers for amounts and null for anything you can't find.

Invoice text:
{text}"""


def ocr_text(image_path: Path) -> str:
    ocr = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
    result = ocr.ocr(str(image_path), cls=True)
    lines = [word[1][0] for page in result if page for word in page]
    return "\n".join(lines)


def first_json_object(text: str):
    """Return the first complete {...} block in the model's reply, parsed."""
    start = text.find("{")
    while start != -1:
        depth = 0
        for i, ch in enumerate(text[start:], start):
            depth += ch == "{"
            depth -= ch == "}"
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    break
        start = text.find("{", start + 1)
    return None


def parse_with_llm(text: str, model_id: str = MODEL_ID) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device)

    messages = [{"role": "user", "content": PROMPT.format(text=text)}]
    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(device)
    with torch.no_grad():
        output = model.generate(inputs, max_new_tokens=700, do_sample=False,
                                pad_token_id=tokenizer.eos_token_id)
    # Decode only the new tokens, not the prompt we sent.
    reply = tokenizer.decode(output[0][inputs.shape[1]:], skip_special_tokens=True)

    data = first_json_object(reply)
    if data is None:
        return {"error": "The model did not return valid JSON", "model_reply": reply, "raw_text": text}
    return data


def to_rows(invoice: dict) -> pd.DataFrame:
    """One row per line item, with the invoice-level fields repeated on each row."""
    header = {k: v for k, v in invoice.items() if not isinstance(v, (list, dict))}
    items = invoice.get("Purchased Items") or [{}]
    return pd.DataFrame([{**header, **item} for item in items])


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("image", type=Path, help="invoice image (png, jpg)")
    p.add_argument("--out", type=Path, default=Path("output"), help="folder for the JSON and CSV")
    p.add_argument("--model", default=MODEL_ID, help="Hugging Face model id")
    a = p.parse_args()

    if not a.image.exists():
        raise SystemExit(f"No such file: {a.image}")

    text = ocr_text(a.image)
    print(f"OCR read {len(text.splitlines())} lines")
    invoice = parse_with_llm(text, a.model)

    a.out.mkdir(parents=True, exist_ok=True)
    json_path = a.out / f"{a.image.stem}.json"
    json_path.write_text(json.dumps(invoice, indent=2, ensure_ascii=False))
    print(json.dumps(invoice, indent=2, ensure_ascii=False))

    if "error" not in invoice:
        csv_path = a.out / f"{a.image.stem}.csv"
        to_rows(invoice).to_csv(csv_path, index=False)
        print(f"\nSaved {json_path} and {csv_path}")
    else:
        print(f"\nSaved {json_path} (the model's reply couldn't be parsed)")


if __name__ == "__main__":
    main()
