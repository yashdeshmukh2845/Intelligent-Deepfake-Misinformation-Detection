# Multimodal Deepfake Detector

A state-of-the-art Deepfake Detection system that leverages a **Multimodal Architecture** to analyze videos for manipulation. By combining spatial inconsistencies (Video), physiological artifacts (rPPG), and auditory anomalies (Audio), this system provides a robust defense against modern deepfakes.

## 🌟 Key Features
- **Multimodal Fusion Engine:** Uses Attention Fusion to intelligently weigh importance across three distinct branches.
- **rPPG (Remote Photoplethysmography) Analysis:** Extracts microscopic color changes in the human face to estimate heart rate and blood flow, which AI-generated deepfakes often fail to replicate realistically.
- **Audio & Temporal Analysis:** Uses spectral audio features and Temporal ViT (Vision Transformer) over sequence lengths of 64 frames.
- **Ready-to-Use Web GUI:** Includes a built-in FastAPI and HTML/JS frontend to upload and scan videos instantly.

## 🚀 Getting Started

### 1. Installation
Clone the repository and install the dependencies:
```bash
git clone https://github.com/your-username/multimodal-deepfake-detector.git
cd multimodal-deepfake-detector
pip install -r requirements.txt
```

### 2. Running the Web Interface
You can immediately start the Web UI. A set of unoptimized initial weights is included in `saved_models/best_model.pth` so the application runs out-of-the-box for demonstrations.

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```
Open your browser and navigate to `http://localhost:8000` to upload videos and see the analysis in real-time.

### 3. Evaluating via Command Line
If you want to evaluate a specific video via the command line:
```bash
python eval.py path/to/your/video.mp4
```

### 4. Training the Model
To achieve accurate detection, you must train the model on a dataset (such as FaceForensics++ or FakeAVCeleb). 

Organize your dataset into two folders (e.g., `real_videos/` and `fake_videos/`), then run:
```bash
python train.py --real_dir path/to/real_videos --fake_dir path/to/fake_videos --batch_size 4 --epochs 40
```
The script will automatically parse the directories, extract the 64-frame sequences, process the rPPG and Audio, and begin training the multimodal attention fusion model.

## 🏗️ Architecture Stack
* **Backend:** FastAPI, PyTorch, LibRosa, MediaPipe
* **Frontend:** HTML5, CSS3, Vanilla JavaScript
* **Models:** Vision Transformer (ViT), Bidirectional LSTM, 1D/2D CNNs, Attention Fusion Layers

## 📜 License
MIT License
