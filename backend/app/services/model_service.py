
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms


PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = PROJECT_ROOT / "model" / "best_model.pth"

DEVICE = torch.device("cpu")

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224), antialias=True),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])


class CropDiseaseModel:

    def __init__(self):
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Model checkpoint not found: {MODEL_PATH}"
            )

        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=False
        )

        if checkpoint.get("architecture") != "efficientnet_b0":
            raise ValueError("Unexpected model architecture")

        self.class_names = checkpoint["class_names"]
        num_classes = checkpoint["num_classes"]

        if len(self.class_names) != num_classes:
            raise ValueError("Class mapping does not match model output")

        self.model = models.efficientnet_b0(weights=None)

        self.model.classifier[1] = nn.Linear(
            self.model.classifier[1].in_features,
            num_classes
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.to(DEVICE)
        self.model.eval()

    def predict(self, image: Image.Image, top_k: int = 3):
        image = image.convert("RGB")
        tensor = IMAGE_TRANSFORM(image).unsqueeze(0).to(DEVICE)

        with torch.inference_mode():
            logits = self.model(tensor)
            probabilities = torch.softmax(logits, dim=1)[0]

        k = min(top_k, len(self.class_names))
        scores, indices = torch.topk(probabilities, k=k)

        predictions = []

        for score, index in zip(scores.tolist(), indices.tolist()):
            predictions.append({
                "class_name": self.class_names[index],
                "confidence": round(score * 100, 2)
            })

        return predictions


# Load the model once when the service is initialized.
crop_disease_model = CropDiseaseModel()
