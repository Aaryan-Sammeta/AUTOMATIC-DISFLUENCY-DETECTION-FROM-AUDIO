import os
import shutil
import subprocess
import pandas as pd
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# Allow CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
async def health_check():
    """Lightweight endpoint to check if server is running."""
    return {"status": "online"}

@app.get("/", response_class=HTMLResponse)
async def get_frontend():
    """Serves the frontend HTML file."""
    try:
        with open("client.html", "r") as f:
            return f.read()
    except FileNotFoundError:
        return "<h1>Error: client.html not found.</h1>"

@app.post("/predict")
def analyze_audio(file: UploadFile = File(...)):
    temp_input = f"temp_in_{file.filename}"
    temp_output = f"temp_out_{file.filename}.csv"
    
    try:
        with open(temp_input, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # 1. ADD '-u' flag to force unbuffered output
        command = [
            "python3", "-u", "demo.py", 
            "--audio_file", temp_input,
            "--output_file", temp_output,
            "--modality", "multimodal"
        ]

        print(f"Starting processing for {file.filename}...")
        
        # 2. MERGE stderr into stdout using stderr=subprocess.STDOUT
        with subprocess.Popen(
            command, 
            stdout=subprocess.PIPE, 
            stderr=subprocess.STDOUT,  # <--- Merge streams
            text=True, 
            bufsize=1, 
            universal_newlines=True
        ) as p:
            # 3. Read and print in real-time
            for line in p.stdout:
                print(line, end='')  # Print exactly what comes in

        if p.returncode != 0:
            raise Exception("Script finished with errors.")

        if not os.path.exists(temp_output):
            raise Exception("Output CSV was not generated.")

        df = pd.read_csv(temp_output)
        results = df.to_dict(orient='records')
        csv_string = df.to_csv(index=False)

        return JSONResponse(content={
            "status": "success",
            "results": results,
            "csv_content": csv_string
        })

    except Exception as e:
        print(f"Server Error: {e}")
        return JSONResponse(content={"status": "error", "message": str(e)}, status_code=500)
    
    finally:
        if os.path.exists(temp_input): os.remove(temp_input)
        if os.path.exists(temp_output): os.remove(temp_output)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)