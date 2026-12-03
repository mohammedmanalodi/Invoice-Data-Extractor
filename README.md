# Invoice Data Extractor

Turns a photo or scan of an Indian GST invoice into structured data. PaddleOCR reads the text off the image, then Mistral-7B-Instruct picks out the fields an accounts team actually types in by hand: invoice number, date, customer, line items, CGST, SGST and totals.

```
$ python invoice_parsing.py invoice.jpg
{
  "Invoice Number": "9118",
  "Invoice Date": "16-Feb-21",
  "Customer Name": "ABC Enterprises",
  "Purchased Items": [
    { "Item Name": "Item XYZ", "Quantity": 4, "Rate": 4539.55, "Amount": 18158.2 }
  ],
  "CGST": 320.62,
  "SGST": 320.62,
  "Taxable Value": 18158.2,
  "Total Amount": 18799.44
}
```

Trimmed for space; the full output of that run is in [`examples/`](examples).

## How it works

1. **OCR.** PaddleOCR detects text regions, corrects their angle and reads them, which copes better with phone photos than plain Tesseract.
2. **Extraction.** The OCR text goes to Mistral-7B-Instruct with a prompt listing the exact keys to return. Only the model's new tokens are decoded, and the first complete JSON object in its reply is parsed, so a chatty answer ("Sure! Here's the JSON…") still works.
3. **Output.** The result is saved as JSON, plus a CSV with one row per line item so it opens cleanly in Excel or imports into an accounting system.

If the model's reply can't be parsed, the JSON file keeps the reply and the OCR text so nothing is lost.

## Run it

Mistral-7B needs about 15 GB of memory, so a GPU (or Colab) is strongly recommended.

```
git clone https://github.com/mohammedmanalodi/Invoice-Data-Extractor
cd Invoice-Data-Extractor
pip install -r requirements.txt
python invoice_parsing.py path/to/invoice.jpg
```

Results go to `output/<image name>.json` and `.csv`. Use `--out` to change the folder and `--model` to try a different Hugging Face model.

## Limits

LLMs read numbers well but are poor at checking them. In the example run the amounts are right, but the "amount in words" fields don't match the totals. Anything feeding real accounts should check that line items add up to the total and that CGST and SGST match the tax rate before trusting the result.

## License

MIT
