from fastapi import FastAPI, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import shutil
import os
import uuid

from inference.pipeline import DeepfakeInferencePipeline

app = FastAPI(title="Multimodal Deepfake Detector API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the ML Pipeline globally
print("Initializing Inference Pipeline...")
# Pass model_path='saved_models/best_model.pth' if you have a trained model
try:
    pipeline = DeepfakeInferencePipeline(model_path='saved_models/best_model.pth')
except Exception as e:
    print(f"Failed to load specific model weights. Loading default untrained graph. {e}")
    pipeline = DeepfakeInferencePipeline()

os.makedirs("temp_uploads", exist_ok=True)

@app.post("/detect")
async def detect_deepfake(video: UploadFile = File(...)):
    """
    Endpoint to receive a video, save it temporarily, run inference, and return results.
    """
    file_id = str(uuid.uuid4())
    ext = video.filename.split('.')[-1]
    temp_path = os.path.join("temp_uploads", f"{file_id}.{ext}")
    
    try:
        # Save uploaded file
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(video.file, buffer)
            
        # Run inference
        result = pipeline.check_deepfake(temp_path)
        
        return JSONResponse(content={
            "success": True,
            "prediction": result["prediction"],
            "confidence": result["confidence"],
            "message": "Analysis complete."
        })
        
    except Exception as e:
        return JSONResponse(status_code=500, content={
            "success": False,
            "error": str(e)
        })
    finally:
        # Cleanup
        if os.path.exists(temp_path):
            os.remove(temp_path)
            
# Mount frontend
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
