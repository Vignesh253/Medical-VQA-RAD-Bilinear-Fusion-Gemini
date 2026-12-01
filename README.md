# Medical VQA-RAD Assistant (Bilinear Fusion + Gemini AI)

An end-to-end multimodal **Medical Visual Question Answering (VQA)** system trained on the **VQA-RAD** radiology dataset (`flaviagiammarino/vqa-rad`), combining a **CLIP + DistilBERT Bilinear Fusion** classifier with **Gemini 1.5 Flash** for clinically grounded explanations through an interactive **Gradio** web interface.

---

## Architecture Overview

1. **Vision Encoder:** Frozen `openai/clip-vit-base-patch32` vision backbone projected to 256 dimensions.
2. **Text Encoder:** Frozen `distilbert-base-uncased` language backbone projected to 256 dimensions.
3. **Multimodal Fusion:** `nn.Bilinear(256, 256, 256)` interaction layer followed by ReLU, Dropout, and linear bottleneck layers.
4. **Answer Classification:** Predicts across the Top-100 most frequent clinical answers in VQA-RAD with confidence calibration and Top-5 probability ranking.
5. **Explainable Clinical Reasoning (Optional):** Uses **Gemini 1.5 Flash** to analyze the uploaded medical scan alongside the model prediction and generate structured radiological reasoning.

---

## Repository Structure

```text
Medical-VQA-RAD-Bilinear-Fusion-Gemini/
├── app.py              # Training, evaluation, inference, and Gradio UI entry point
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template for GEMINI_API_KEY
├── .gitignore          # Excludes checkpoints (*.pt), vocab (*.pkl), and secrets
└── README.md
```

---

## Quick Start

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/Vignesh253/Medical-VQA-RAD-Bilinear-Fusion-Gemini.git
cd Medical-VQA-RAD-Bilinear-Fusion-Gemini
pip install -r requirements.txt
```

### 2. Set Gemini API Key

Copy `.env.example` or export your Gemini API key directly:

```bash
# Linux / macOS
export GEMINI_API_KEY="your_gemini_api_key_here"

# Windows PowerShell
$env:GEMINI_API_KEY="your_gemini_api_key_here"
```

### 3. Train & Launch the Gradio Interface

```bash
python app.py
```

- On first run (if `best_model_bilinear.pt` and `idx_to_answer.pkl` are missing), the script automatically downloads `flaviagiammarino/vqa-rad`, trains the Bilinear Fusion model for up to 10 epochs with early stopping, evaluates on the test split, and saves the best checkpoint.
- Once trained, it launches the Gradio web interface where you can upload X-ray, CT, or MRI scans and ask clinical questions.

---

## Author

**Vignesh S**  
GitHub: [@Vignesh253](https://github.com/Vignesh253)
