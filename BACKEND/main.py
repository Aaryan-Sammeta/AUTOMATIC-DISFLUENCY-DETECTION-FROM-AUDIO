from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import shutil
import os
import tempfile
import pandas as pd
from inference import DisfluencyDetector

app = FastAPI(title="Disfluency Detection API")

# Output directory for CSV files
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "OUTPUTS(CSV)")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Allow CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# Global variable to hold the model
detector = None

@app.on_event("startup")
async def startup_event():
    global detector
    print("Initializing Disfluency Detector...")
    detector = DisfluencyDetector()
    print("Disfluency Detector ready!")

@app.get("/")
def read_root():
    return {"message": "Disfluency Detection API is running. Use POST /predict to analyze audio."}

@app.post("/predict")
async def predict_audio(file: UploadFile = File(...)):
    if not detector:
        raise HTTPException(status_code=503, detail="Model not initialized yet.")
    
    # Create a temporary file to save the uploaded audio
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_audio:
        shutil.copyfileobj(file.file, temp_audio)
        temp_path = temp_audio.name

    try:
        # Run prediction
        results = detector.predict(temp_path)
        
        # Save results to CSV
        df = pd.DataFrame(results)
        base_name = os.path.splitext(file.filename)[0]
        csv_filename = f"{base_name}_output.csv"
        csv_path = os.path.join(OUTPUT_DIR, csv_filename)
        df.to_csv(csv_path, index=False)
        print(f"Saved CSV to: {csv_path}")

        return {"filename": file.filename, "results": results, "csv_path": csv_path}
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Clean up the temp file
        if os.path.exists(temp_path):
            os.remove(temp_path)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)


