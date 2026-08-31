# Intelligent Invoice Processing

An end-to-end AI pipeline for converting invoice images into structured, machine-readable data using OCR, rule-based extraction, and a lightweight Large Language Model (LLM).

## Overview

This project transforms an invoice image into structured information such as:

- Seller information
- Buyer information
- Invoice number
- Invoice date
- Products / line items
- Quantity
- Unit price
- Line total
- Subtotal
- Discount
- Tax-related amounts
- Total / amount due

The pipeline was designed to work with different invoice layouts rather than depending on one fixed template.

## Pipeline

```text
                 Invoice Image
                       │
                       ▼
              ┌─────────────────┐
              │   OCR / Vision  │
              │   DeepSeek-OCR  │
              └────────┬────────┘
                       │
                       ▼
                Raw OCR / Markdown
                       │
                       ▼
        ┌────────────────────────────┐
        │ Hybrid Structuring Layer   │
        │                            │
        │  Regex + Rules + Qwen LLM  │
        └─────────────┬──────────────┘
                      │
                      ▼
              Structured JSON
                      │
                      ▼
                  CSV Output
                      │
                      ▼
              Data Analysis
```

## Key Design Decisions

### 1. OCR with DeepSeek-OCR

[DeepSeek-OCR](https://huggingface.co/deepseek-ai/DeepSeek-OCR) is used to extract text and document structure from invoice images.

The OCR stage was evaluated on 750 invoices from the 7000 Invoice Images dataset.

**Reported OCR macro recall: 98.28%**

### 2. Hybrid Information Extraction

Instead of relying entirely on an LLM, the project uses a hybrid approach:

**Regex and deterministic rules**
- Extract numeric fields and table information.
- Handle product line items.
- Identify totals and financial values.
- Apply priority rules such as preferring `Grand Total` over `Subtotal` when appropriate.
- Handle multiple tables in a single invoice.

**Qwen2.5-1.5B-Instruct**
- Used as a lightweight fallback for descriptive fields.
- Helps extract fields such as invoice number, date, seller, and buyer information when deterministic rules are insufficient.
- Numeric and table fields are intentionally protected from unnecessary LLM generation.

**Hallucination protection**
- LLM-generated values are validated against the original OCR text before being accepted.

## Data Normalization

The original dataset contains multiple invoice JSON schemas/templates.

The preprocessing pipeline:

1. Discovers image/JSON pairs.
2. Inspects the JSON schemas.
3. Detects different template signatures.
4. Converts different schemas into a canonical schema.
5. Saves normalized ground truth.
6. Creates dataset indexes for evaluation.
7. Builds a stratified development subset.

This makes evaluation more consistent across different invoice layouts.

## Evaluation

The project includes OCR evaluation, structured extraction evaluation, and error analysis.

### Reported Results

| Metric | Result |
|---|---:|
| OCR evaluation invoices | 750 |
| OCR macro recall | 98.28% |
| Structuring evaluation invoices | 250 |
| Structuring macro recall | 90.99% |
| Invoices with OCR accuracy ≥ 90% | 96.4% |

### Structuring Performance

| Field Group | Recall / Accuracy |
|---|---:|
| Products | 100.0% |
| Payment | 98.9% |
| Seller | 96.1% |
| Invoice | 95.4% |
| Buyer | 93.5% |

The structuring recall improved from **88.74% to 90.99%** after iterative error analysis and rule/prompt improvements.

## Error Analysis

Several real extraction problems were identified and addressed:

| Problem | Solution |
|---|---|
| Buyer information spans a variable number of lines | Content-based block classification |
| Markdown symbols such as `**` break regex matching | OCR text cleaning |
| `Subtotal` incorrectly matched as `Total` | Total-priority rules and negative lookbehind |
| Multiple tables in one invoice | Tables classified according to their content |
| Description split across empty columns | Consecutive empty columns merged into the description |
| Buyer/Seller confusion | Improved extraction prompt and block interpretation |
| Ambiguous `due` field | Explicit extraction rules |
| Invalid JSON caused by unquoted dates | Safe JSON parsing and date-value repair |

## Project Structure

```text
.
├── FinalDemoNLP (1).ipynb
├── NLP.ipynb
├── nlp_project_OCR_(6)_(2).ipynb
├── AnalysisNLP.ipynb
├── structured_invoices_clean.csv
├── structured_products_clean.csv
├── Team_names.txt
├── README.md
└── .gitignore
```

### Notebook Roles

- **FinalDemoNLP** — final interactive demo using DeepSeek-OCR + Qwen + hybrid extraction.
- **NLP** — main development/evaluation notebook containing normalization, OCR, structuring, evaluation, and iterative fixes.
- **nlp_project_OCR** — dataset exploration, schema analysis, normalization, PaddleOCR experiments, and evaluation workflow.
- **AnalysisNLP** — exploratory analysis and visualization of the structured invoice data.

## Dataset

The project uses the **7000 Invoice Images with JSON** dataset:

https://www.kaggle.com/datasets/ananthakrishnanpv/7000-invoice-images-with-json

The dataset is synthetic and generated automatically. It should therefore not be treated as a representative sample of real-world invoices.

The raw invoice images and ground-truth JSON files are intentionally not included in this repository.

## Requirements

The project was developed primarily in Google Colab and requires a CUDA-enabled GPU for the DeepSeek-OCR and Qwen models.

Main technologies:

- Python
- PyTorch
- Transformers
- DeepSeek-OCR
- Qwen2.5-1.5B-Instruct
- PaddleOCR
- Pandas
- NumPy
- Matplotlib
- Regex
- JSON
- ipywidgets
- Google Colab

## Running the Demo

### Option 1 — Google Colab

1. Open `FinalDemoNLP (1).ipynb` in Google Colab.
2. Enable a GPU runtime.
3. Install the required dependencies.
4. Download/access the invoice dataset if you want to run the evaluation pipeline.
5. Run the model-loading cells.
6. Upload an invoice image.
7. Run the demo cell.
8. The pipeline extracts the invoice and returns structured JSON.

### Expected Output

```json
{
  "invoice": {
    "invoice_number": "...",
    "invoice_date": "..."
  },
  "seller": {
    "name": "...",
    "company_name": "..."
  },
  "buyer": {
    "name": "...",
    "company_name": "..."
  },
  "products": [
    {
      "description": "...",
      "quantity": 1,
      "unit_price": 100.0,
      "line_total": 100.0
    }
  ],
  "payment": {
    "subtotal": 100.0,
    "discount_percentage": 10.0,
    "total": 90.0
  }
}
```

The exact returned fields depend on what is visible in the invoice.

## Data Analysis

`AnalysisNLP.ipynb` performs exploratory analysis on the structured invoice data, including:

- Invoice value distribution
- Average invoice value
- Highest and lowest invoices
- Total amount due
- Product count per invoice
- Discount distribution
- Monthly revenue
- Yearly revenue
- Quarterly revenue
- Frequent sellers and buyers
- Correlation between financial variables

## Limitations

- The main OCR/VLM pipeline requires substantial GPU memory.
- The dataset is synthetic.
- Invoice layouts outside the evaluated distribution may reduce extraction accuracy.
- Some fields may remain `null` when they are not visible or cannot be reliably extracted.
- The current project focuses on English invoice layouts.
- The repository contains notebooks rather than a fully packaged Python application/API.

## Future Improvements

- Add support for real-world invoice datasets.
- Support Arabic and multilingual invoices.
- Build a production-ready FastAPI service.
- Add a web interface for invoice upload.
- Add confidence scores for extracted fields.
- Improve table extraction for highly complex invoices.
- Evaluate on a larger and more diverse benchmark.
- Replace or complement the lightweight LLM with a stronger model when needed.
- Add automated unit and integration tests.
- Containerize the complete pipeline with Docker.

## Team

- Aya Ibrahim Ramadan Abdel Razak
- Asmaa Mahmoud Mohammed Skarn
- Asmaa Reda Mohammed El Kosary

## License

This project is intended for educational and research purposes.
