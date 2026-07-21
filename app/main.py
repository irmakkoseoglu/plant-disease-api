import logging
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse

from app.model import predict, model

# Set up basic logging (we'll use this for monitoring later)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create the FastAPI application
app = FastAPI(
    title="Plant Disease Classification API",
    description="Classifies plant leaf images into 38 disease categories using a fine-tuned ResNet50.",
    version="1.0.0",
)
@app.get("/")
def root():
    """Welcome endpoint — points users to the interactive docs."""
    return {"message": "Plant Disease Classification API. See /docs for usage."}


@app.get("/health")
def health():
    """Health check — verifies the service is alive and the model is loaded."""
    model_ok = model is not None
    status = "ok" if model_ok else "error"
    return {
        "status": status,
        "model_loaded": model_ok,
        "num_classes": model.fc.out_features if model_ok else 0,
    }
@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)):
    """
    Accept an uploaded leaf image and return the predicted disease.
    """
    # 1. Validate that the uploaded file is an image
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"File must be an image. Received: {file.content_type}",
        )

    # 2. Read the raw bytes of the uploaded file
    image_bytes = await file.read()

    # 3. Run prediction (delegated to model.py)
    try:
        result = predict(image_bytes)
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed.")

    # 4. Log the prediction (for monitoring)
    logger.info(
        f"Prediction: {result['predicted_class']} "
        f"({result['confidence']:.2f}) in {result['inference_time_ms']}ms"
    )

    return JSONResponse(content=result)