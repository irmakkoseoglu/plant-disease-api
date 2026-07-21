import io
import time
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

from app.class_names import CLASS_NAMES

# The same transforms used during training's evaluation phase.
# The image MUST be processed identically to how the model was trained,
# otherwise predictions will be wrong.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# Load the model ONCE when the app starts, then keep it in memory.
# We do NOT reload it on every request — that would be extremely slow.

MODEL_PATH = "models/resnet50_finetuned.pth"
device = torch.device("cpu")   # inference on CPU is fine; no GPU needed

def load_model():
    """Build the ResNet50 architecture and load our trained weights into it."""
    # 1. Recreate the exact architecture we trained
    model = models.resnet50(weights=None)   # weights=None: don't download ImageNet
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))  # 38-class head

    # 2. Load our saved weights (the "brain") into the architecture
    state_dict = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict)

    # 3. Switch to evaluation mode (turns off dropout, etc.)
    model.eval()
    model.to(device)
    return model

# Load at import time — happens once when the server starts
model = load_model()

def predict(image_bytes):
    """
    Take raw image bytes, return the prediction result as a dictionary.
    """
    start = time.time()

    # 1. Turn raw bytes into a PIL image
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # 2. Preprocess and add a batch dimension: [3,224,224] -> [1,3,224,224]
    input_tensor = preprocess(image).unsqueeze(0).to(device)

    # 3. Run the model (no gradients needed — we're only predicting)
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]  # convert logits to probabilities

    # 4. Get the top prediction and top-3
    top3_prob, top3_idx = torch.topk(probabilities, 3)

    predicted_class = CLASS_NAMES[top3_idx[0].item()]
    confidence = top3_prob[0].item()

    top_3 = [
        {"class": CLASS_NAMES[idx.item()], "confidence": round(prob.item(), 4)}
        for prob, idx in zip(top3_prob, top3_idx)
    ]

    inference_time_ms = round((time.time() - start) * 1000, 1)

    return {
        "predicted_class": predicted_class,
        "confidence": round(confidence, 4),
        "top_3": top_3,
        "inference_time_ms": inference_time_ms,
    }