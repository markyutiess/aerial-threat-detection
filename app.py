from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse
from ultralytics import YOLO
import cv2
import numpy as np
import base64

app = FastAPI()

model = YOLO("best.pt")

html_content = """
<!DOCTYPE html>
<html>
<head>
    <title>Drone Threat Detection System</title>
    <style>
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: #1a1a2e;
            color: white;
            margin: 0;
            padding: 20px;
            text-align: center;
        }
        .container {
            max-width: 800px;
            margin: 0 auto;
            background: #16213e;
            padding: 30px;
            border-radius: 15px;
        }
        h1 {
            color: #e94560;
        }
        .upload-area {
            border: 2px dashed #e94560;
            border-radius: 10px;
            padding: 40px;
            margin: 20px 0;
            cursor: pointer;
        }
        .upload-area:hover {
            background: #0f3460;
        }
        img {
            max-width: 100%;
            border-radius: 10px;
            margin-top: 20px;
        }
        .detection-list {
            background: #0f3460;
            border-radius: 10px;
            padding: 15px;
            margin-top: 20px;
            text-align: left;
        }
        .soldier {
            color: #ff4757;
            font-weight: bold;
        }
        .civilian {
            color: #2ed573;
            font-weight: bold;
        }
        button {
            background: #e94560;
            color: white;
            border: none;
            padding: 10px 20px;
            border-radius: 5px;
            cursor: pointer;
            margin-top: 10px;
        }
        button:hover {
            background: #ff6b81;
        }
        .note {
            font-size: 12px;
            opacity: 0.7;
            margin-top: 15px;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🚁 Aerial Threat Detection System</h1>
        <p>Soldier and Civilian Detection from Drone Imagery</p>
        
        <div class="upload-area" onclick="document.getElementById('fileInput').click()">
            <p>📁 Click here to upload an image</p>
            <input type="file" id="fileInput" accept="image/*" style="display:none">
        </div>
        
        <button onclick="detect()">🔍 Detect Threats</button>
        
        <div id="result"></div>
        <img id="outputImage" style="display:none">
        <div class="note">Note: Only soldiers and civilians are displayed in results.</div>
    </div>

    <script>
        async function detect() {
            const file = document.getElementById('fileInput').files[0];
            if (!file) {
                alert("Please select an image first!");
                return;
            }
            
            document.getElementById('result').innerHTML = '<p>⏳ Processing...</p>';
            
            const formData = new FormData();
            formData.append('file', file);
            
            const response = await fetch('/detect', { method: 'POST', body: formData });
            const data = await response.json();
            
            document.getElementById('outputImage').src = 'data:image/jpeg;base64,' + data.image;
            document.getElementById('outputImage').style.display = 'block';
            
            let html = '<div class="detection-list"><h3>🔍 Detected Objects:</h3>';
            if (data.detections.length === 0) {
                html += '<p>No soldiers or civilians detected.</p>';
            }
            data.detections.forEach(d => {
                html += `<p class="${d.class}">${d.class.toUpperCase()}: ${(d.confidence * 100).toFixed(1)}% confidence</p>`;
            });
            html += '</div>';
            document.getElementById('result').innerHTML = html;
        }
        
        document.getElementById('fileInput').addEventListener('change', function(e) {
            const file = e.target.files[0];
            if (file) {
                const reader = new FileReader();
                reader.onload = function(event) {
                    document.getElementById('outputImage').src = event.target.result;
                    document.getElementById('outputImage').style.display = 'block';
                    document.getElementById('result').innerHTML = '<div class="detection-list"><h3>🔍 Click "Detect Threats" to start scanning</h3></div>';
                };
                reader.readAsDataURL(file);
            }
        });
    </script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
async def get():
    return html_content

@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    # Read the uploaded image
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    # Run detection
    results = model(img)[0]
    
    # Extract detections (soldier and civilian only)
    detections = []
    for box in results.boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        
        # cls: 0 = car, 1 = civilian, 2 = soldier
        if cls == 2:
            detections.append({"class": "soldier", "confidence": conf})
        elif cls == 1:
            detections.append({"class": "civilian", "confidence": conf})
        # cls == 0 (car) is ignored
    
    # Annotate the image
    annotated = results.plot()
    _, buffer = cv2.imencode('.jpg', annotated)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    
    return {"detections": detections, "image": img_base64}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)