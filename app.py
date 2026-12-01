"""
VQA-RAD Medical Visual Question Answering Pipeline
Combines a CLIP ViT-B/32 + DistilBERT Bilinear Fusion classifier with Gemini AI
for explainable medical image analysis via a Gradio web interface.
"""

import os
import pickle
import sys
import traceback
import warnings

import google.generativeai as genai
import gradio as gr
import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, CLIPModel, CLIPProcessor

warnings.filterwarnings("ignore")

# ==============================================================================
# CONFIGURATION
# ==============================================================================
SEED = 42
MAX_TRAIN_SAMPLES = 800
MAX_VAL_SAMPLES = 200
MAX_TEST_SAMPLES = 300
NUM_CLASSES = 100
NUM_EPOCHS = 10
BATCH_SIZE = 4
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
PATIENCE = 3

MODEL_CHECKPOINT_PATH = "best_model_bilinear.pt"
VOCAB_MAPPING_PATH = "idx_to_answer.pkl"
VISION_MODEL_NAME = "openai/clip-vit-base-patch32"
TEXT_MODEL_NAME = "distilbert-base-uncased"
DATASET_NAME = "flaviagiammarino/vqa-rad"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

torch.manual_seed(SEED)
np.random.seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================================================================
# DATASET & VOCABULARY
# ==============================================================================
def load_vqa_rad_splits(
    max_train: int = MAX_TRAIN_SAMPLES,
    max_val: int = MAX_VAL_SAMPLES,
    max_test: int = MAX_TEST_SAMPLES,
):
    """Load the VQA-RAD dataset and create train/validation/test subsets."""
    print("=" * 70)
    print("LOADING VQA-RAD DATASET")
    print("=" * 70)

    try:
        ds = load_dataset(DATASET_NAME)
        print(f"Dataset loaded: Train={len(ds['train'])}, Test={len(ds['test'])}")

        train_indices = list(range(len(ds["train"])))
        train_idx, val_idx = train_test_split(
            train_indices, test_size=0.2, random_state=SEED
        )

        train_data = ds["train"].select(train_idx)
        val_data = ds["train"].select(val_idx)
        test_data = ds["test"]

        train_data = train_data.select(range(min(max_train, len(train_data))))
        val_data = val_data.select(range(min(max_val, len(val_data))))
        test_data = test_data.select(range(min(max_test, len(test_data))))

        print(
            f"Using subsets -> Train: {len(train_data)} | "
            f"Val: {len(val_data)} | Test: {len(test_data)}"
        )
        return train_data, val_data, test_data
    except Exception as exc:
        print(f"Error loading dataset: {exc}")
        sys.exit(1)


def build_answer_vocabulary(train_data, num_classes: int = NUM_CLASSES):
    """Build top-K answer vocabulary and save index-to-answer mapping."""
    print("\n" + "=" * 70)
    print("CREATING ANSWER VOCABULARY")
    print("=" * 70)

    all_answers = [str(item["answer"]).lower().strip() for item in train_data]
    answer_counts = {}
    for ans in all_answers:
        answer_counts[ans] = answer_counts.get(ans, 0) + 1

    sorted_answers = sorted(
        answer_counts.items(), key=lambda x: x[1], reverse=True
    )
    top_answers = sorted_answers[:num_classes]

    answer_to_idx = {ans: idx for idx, (ans, _) in enumerate(top_answers)}
    idx_to_answer = {idx: ans for ans, idx in answer_to_idx.items()}

    with open(VOCAB_MAPPING_PATH, "wb") as f:
        pickle.dump(idx_to_answer, f)

    coverage = sum(count for _, count in top_answers) / max(len(all_answers), 1) * 100
    print(f"Using top {len(answer_to_idx)} answers (Coverage: {coverage:.1f}%)")
    print(f"Saved vocabulary mapping to {VOCAB_MAPPING_PATH}")
    return answer_to_idx, idx_to_answer


class VQARADDataset(Dataset):
    """PyTorch Dataset wrapper for filtered VQA-RAD question-image pairs."""

    def __init__(
        self,
        dataset_split,
        tokenizer,
        processor,
        answer_to_idx: dict,
        max_length: int = 128,
    ):
        self.data = dataset_split
        self.tokenizer = tokenizer
        self.processor = processor
        self.answer_to_idx = answer_to_idx
        self.max_length = max_length

        self.valid_indices = [
            idx
            for idx in range(len(self.data))
            if str(self.data[idx]["answer"]).lower().strip() in self.answer_to_idx
        ]

    def __len__(self) -> int:
        return len(self.valid_indices)

    def __getitem__(self, idx: int) -> dict:
        real_idx = self.valid_indices[idx]
        item = self.data[real_idx]

        question = str(item.get("question", ""))
        answer = str(item.get("answer", "")).lower().strip()
        label = self.answer_to_idx.get(answer, 0)

        try:
            image = item["image"]
            if hasattr(image, "convert"):
                image = image.convert("RGB")
            else:
                image = Image.new("RGB", (224, 224), color="white")
        except Exception:
            image = Image.new("RGB", (224, 224), color="white")

        question_encoded = self.tokenizer(
            question,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        image_processed = self.processor(images=image, return_tensors="pt")

        return {
            "question": question,
            "answer": answer,
            "label": label,
            "question_input_ids": question_encoded["input_ids"].squeeze(0),
            "question_attention_mask": question_encoded["attention_mask"].squeeze(0),
            "image_pixel_values": image_processed["pixel_values"].squeeze(0),
        }


# ==============================================================================
# MODEL ARCHITECTURE
# ==============================================================================
class BilinearFusion(nn.Module):
    """Bilinear interaction module combining projected vision and text features."""

    def __init__(self, vision_dim: int = 256, text_dim: int = 256, hidden_dim: int = 256):
        super().__init__()
        self.bilinear = nn.Bilinear(vision_dim, text_dim, hidden_dim)
        self.fusion = nn.Sequential(
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

    def forward(self, vision_feat: torch.Tensor, text_feat: torch.Tensor) -> torch.Tensor:
        bilinear_out = self.bilinear(vision_feat, text_feat)
        return self.fusion(bilinear_out)


class MultimodalVQARAD(nn.Module):
    """Multimodal VQA classifier using frozen CLIP + DistilBERT backbones and Bilinear Fusion."""

    def __init__(self, num_classes: int = NUM_CLASSES, freeze_backbones: bool = True):
        super().__init__()
        self.vision_model = CLIPModel.from_pretrained(VISION_MODEL_NAME).vision_model
        self.vision_projection = nn.Linear(768, 256)

        self.text_model = AutoModel.from_pretrained(TEXT_MODEL_NAME)
        self.text_projection = nn.Linear(768, 256)

        self.fusion = BilinearFusion(vision_dim=256, text_dim=256, hidden_dim=256)
        self.classifier = nn.Linear(128, num_classes)

        if freeze_backbones:
            for param in self.vision_model.parameters():
                param.requires_grad = False
            for param in self.text_model.parameters():
                param.requires_grad = False

    def forward(
        self,
        image_pixel_values: torch.Tensor,
        question_input_ids: torch.Tensor,
        question_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        vision_outputs = self.vision_model(pixel_values=image_pixel_values)
        vision_features = vision_outputs.last_hidden_state[:, 0, :]
        vision_proj = self.vision_projection(vision_features)

        text_outputs = self.text_model(
            input_ids=question_input_ids,
            attention_mask=question_attention_mask,
        )
        text_features = text_outputs.last_hidden_state[:, 0, :]
        text_proj = self.text_projection(text_features)

        fused = self.fusion(vision_proj, text_proj)
        return self.classifier(fused)


# ==============================================================================
# TRAINING & EVALUATION
# ==============================================================================
def train_epoch(model, dataloader, optimizer, criterion, device):
    """Run one training epoch and return average loss and accuracy."""
    model.train()
    total_loss = 0.0
    predictions = []
    true_labels = []

    for batch in dataloader:
        image_pixel = batch["image_pixel_values"].to(device)
        question_ids = batch["question_input_ids"].to(device)
        question_mask = batch["question_attention_mask"].to(device)
        labels = torch.as_tensor(batch["label"], dtype=torch.long).to(device)

        optimizer.zero_grad()
        logits = model(image_pixel, question_ids, question_mask)
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        predictions.extend(preds.cpu().tolist())
        true_labels.extend(labels.cpu().tolist())

    accuracy = accuracy_score(true_labels, predictions)
    return total_loss / max(len(dataloader), 1), accuracy


def validate(model, dataloader, criterion, device):
    """Evaluate model on validation/test split and return loss, accuracy, and weighted F1."""
    model.eval()
    total_loss = 0.0
    predictions = []
    true_labels = []

    with torch.no_grad():
        for batch in dataloader:
            image_pixel = batch["image_pixel_values"].to(device)
            question_ids = batch["question_input_ids"].to(device)
            question_mask = batch["question_attention_mask"].to(device)
            labels = torch.as_tensor(batch["label"], dtype=torch.long).to(device)

            logits = model(image_pixel, question_ids, question_mask)
            loss = criterion(logits, labels)

            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            predictions.extend(preds.cpu().tolist())
            true_labels.extend(labels.cpu().tolist())

    accuracy = accuracy_score(true_labels, predictions)
    f1 = f1_score(true_labels, predictions, average="weighted", zero_division=0)
    return total_loss / max(len(dataloader), 1), accuracy, f1


def train_model():
    """Load dataset, train the Bilinear Fusion VQA model, and save best weights."""
    print("\n" + "=" * 70)
    print(f"BILINEAR FUSION TRAINING ({NUM_EPOCHS} Epochs)")
    print("=" * 70)

    train_data, val_data, test_data = load_vqa_rad_splits()
    answer_to_idx, _ = build_answer_vocabulary(train_data, num_classes=NUM_CLASSES)

    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_NAME)
    processor = CLIPProcessor.from_pretrained(VISION_MODEL_NAME)

    train_dataset = VQARADDataset(train_data, tokenizer, processor, answer_to_idx)
    val_dataset = VQARADDataset(val_data, tokenizer, processor, answer_to_idx)
    test_dataset = VQARADDataset(test_data, tokenizer, processor, answer_to_idx)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    model = MultimodalVQARAD(num_classes=len(answer_to_idx)).to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    best_val_acc = 0.0
    patience_counter = 0

    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}")
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, DEVICE)
        val_loss, val_acc, val_f1 = validate(model, val_loader, criterion, DEVICE)
        scheduler.step(val_acc)

        print(f"  Train -> Loss: {train_loss:.4f} | Acc: {train_acc:.4f}")
        print(f"  Val   -> Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | F1: {val_f1:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), MODEL_CHECKPOINT_PATH)
            print(f"  Saved best model checkpoint (Val Acc: {val_acc:.4f})")
        else:
            patience_counter += 1
            print(f"  No improvement ({patience_counter}/{PATIENCE})")

        if patience_counter >= PATIENCE:
            print("  Early stopping triggered.")
            break

    print("\nEvaluating best model on test set...")
    model.load_state_dict(torch.load(MODEL_CHECKPOINT_PATH, map_location=DEVICE))
    test_loss, test_acc, test_f1 = validate(model, test_loader, criterion, DEVICE)
    print(f"  Test  -> Loss: {test_loss:.4f} | Acc: {test_acc:.4f} | F1: {test_f1:.4f}")

    return tokenizer, processor


# ==============================================================================
# INFERENCE & GRADIO INTERFACE
# ==============================================================================
class GradioVQASystem:
    """Inference wrapper combining trained Bilinear Fusion VQA model with Gemini AI."""

    def __init__(self, model_path: str, idx_to_answer_path: str, device: torch.device):
        self.device = device

        with open(idx_to_answer_path, "rb") as f:
            self.idx_to_answer = pickle.load(f)

        print("Loading tokenizer and image processor...")
        self.tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_NAME)
        self.processor = CLIPProcessor.from_pretrained(VISION_MODEL_NAME)

        print("Loading trained VQA model weights...")
        self.model = MultimodalVQARAD(num_classes=len(self.idx_to_answer)).to(device)
        self.model.load_state_dict(torch.load(model_path, map_location=device))
        self.model.eval()
        print("VQA model ready for inference.")

        if GEMINI_API_KEY:
            genai.configure(api_key=GEMINI_API_KEY)
            self.gemini = genai.GenerativeModel("gemini-1.5-flash")
            print("Gemini AI configured.")
        else:
            self.gemini = None
            print("Warning: GEMINI_API_KEY not set. Gemini explanation disabled.")

    def predict(self, image, question: str, use_gemini: bool = True):
        """Run Bilinear Fusion inference and optional Gemini radiological explanation."""
        if image is None:
            return "Please upload a medical image.", "", ""

        if not question or not question.strip():
            return "Please enter a question.", "", ""

        try:
            pil_image = (
                Image.fromarray(image).convert("RGB")
                if isinstance(image, np.ndarray)
                else image.convert("RGB")
            )

            question_encoded = self.tokenizer(
                question,
                max_length=128,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            image_processed = self.processor(images=pil_image, return_tensors="pt")

            with torch.no_grad():
                image_tensor = image_processed["pixel_values"].to(self.device)
                q_ids = question_encoded["input_ids"].to(self.device)
                q_mask = question_encoded["attention_mask"].to(self.device)

                logits = self.model(image_tensor, q_ids, q_mask)
                probs = torch.softmax(logits, dim=1)
                predicted_idx = torch.argmax(logits, dim=1).item()
                confidence = probs[0, predicted_idx].item()

                top_k = min(5, len(self.idx_to_answer))
                top5_probs, top5_indices = torch.topk(probs, top_k)
                top5_answers = [
                    (self.idx_to_answer[idx.item()], prob.item())
                    for idx, prob in zip(top5_indices[0], top5_probs[0])
                ]

            short_answer = self.idx_to_answer[predicted_idx]

            result_lines = [
                "## Model Prediction (Bilinear Fusion)",
                f"### Answer: **{short_answer}**",
                f"**Confidence:** {confidence:.1%}",
                "---",
                "## Top 5 Predictions",
            ]
            for rank, (ans, prob) in enumerate(top5_answers, start=1):
                bar_length = int(prob * 30)
                bar = "#" * bar_length + "-" * (30 - bar_length)
                result_lines.append(f"{rank}. **{ans}** {prob:.1%} `{bar}`")

            result_text = "\n\n".join(result_lines)

            if use_gemini and self.gemini is not None:
                try:
                    prompt = (
                        "You are an expert radiologist AI assistant analyzing a medical image.\n\n"
                        f"Question: {question}\n"
                        f"Model's Predicted Answer: {short_answer}\n"
                        f"Model Confidence: {confidence:.1%}\n\n"
                        "Your task:\n"
                        "1. Carefully analyze the medical image\n"
                        "2. Provide a detailed, accurate medical explanation (3-4 sentences)\n"
                        "3. Confirm, refine, or correct the model's prediction if needed\n"
                        "4. Explain specific findings you observe in the image\n"
                        "5. Use appropriate medical terminology\n\n"
                        "Be thorough and medically accurate."
                    )
                    response = self.gemini.generate_content([prompt, pil_image])
                    gemini_text = f"## Gemini AI Analysis\n\n{response.text}"
                except Exception as exc:
                    gemini_text = f"Gemini analysis unavailable: {exc}"
            elif use_gemini and self.gemini is None:
                gemini_text = "Set GEMINI_API_KEY environment variable to enable Gemini AI analysis."
            else:
                gemini_text = "Gemini AI enhancement disabled."

            return result_text, gemini_text, short_answer

        except Exception as exc:
            traceback.print_exc()
            return f"Error during inference: {exc}", "", ""


def create_gradio_interface() -> gr.Blocks:
    """Build and configure the Gradio web UI."""
    print("\n" + "=" * 70)
    print("LAUNCHING GRADIO INTERFACE")
    print("=" * 70)

    vqa_system = GradioVQASystem(
        model_path=MODEL_CHECKPOINT_PATH,
        idx_to_answer_path=VOCAB_MAPPING_PATH,
        device=DEVICE,
    )

    example_questions = [
        "Is this chest X-ray normal or abnormal?",
        "What abnormality is present?",
        "Is there a fracture?",
        "What organ is affected?",
        "What is the diagnosis?",
        "Where is the pathology located?",
        "Is there any opacity visible?",
        "What type of imaging modality is this?",
    ]

    with gr.Blocks(theme=gr.themes.Soft(), title="Medical VQA with Gemini") as demo:
        gr.Markdown(
            "# Medical VQA Assistant - Bilinear Fusion Model + Gemini AI\n"
            "Upload a medical image and ask clinical questions to get both "
            "Bilinear Fusion model predictions and Gemini radiological explanations."
        )

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Upload Medical Image")
                image_input = gr.Image(type="pil", label="Medical Image (X-ray, CT, MRI)")

                gr.Markdown("### Ask Your Question")
                question_input = gr.Textbox(
                    label="Question",
                    placeholder="e.g., Is this chest X-ray normal or abnormal?",
                    lines=2,
                )

                example_dropdown = gr.Dropdown(
                    choices=example_questions,
                    label="Select an example question",
                    interactive=True,
                )
                example_dropdown.change(
                    fn=lambda q: q,
                    inputs=example_dropdown,
                    outputs=question_input,
                )

                use_gemini = gr.Checkbox(
                    label="Enable Gemini AI Analysis",
                    value=True,
                    info="Generate detailed medical reasoning using Gemini 1.5 Flash",
                )

                analyze_btn = gr.Button("Analyze Image", variant="primary")

                gr.Markdown(
                    "---\n"
                    "**Architecture Summary:**\n"
                    "- Vision Encoder: CLIP ViT-B/32\n"
                    "- Text Encoder: DistilBERT\n"
                    "- Fusion: Bilinear Interaction Layer\n"
                    "- Reasoning: Gemini 1.5 Flash"
                )

            with gr.Column(scale=1):
                gr.Markdown("### Analysis Results")
                result_output = gr.Markdown(label="Model Prediction")
                gemini_output = gr.Markdown(label="Gemini AI Analysis")
                quick_answer = gr.Textbox(label="Quick Answer", visible=False)

        analyze_btn.click(
            fn=vqa_system.predict,
            inputs=[image_input, question_input, use_gemini],
            outputs=[result_output, gemini_output, quick_answer],
        )

    return demo


# ==============================================================================
# ENTRY POINT
# ==============================================================================
if __name__ == "__main__":
    print(f"Using device: {DEVICE}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    if not os.path.exists(MODEL_CHECKPOINT_PATH) or not os.path.exists(VOCAB_MAPPING_PATH):
        print("Trained checkpoint not found. Starting training pipeline...")
        train_model()
        print("Training complete.")
    else:
        print("Found existing trained checkpoint and vocabulary mapping.")

    app_demo = create_gradio_interface()
    app_demo.launch(share=True, debug=True)
