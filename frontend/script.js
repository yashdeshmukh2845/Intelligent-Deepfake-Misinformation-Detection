document.addEventListener('DOMContentLoaded', () => {
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const previewContainer = document.getElementById('preview-container');
    const videoPreview = document.getElementById('video-preview');
    const analyzeBtn = document.getElementById('analyze-btn');
    
    const statusSection = document.getElementById('status-section');
    const progressFill = document.getElementById('progress-fill');
    const statusText = document.getElementById('status-text');
    
    const resultSection = document.getElementById('result-section');
    const resultCard = document.getElementById('result-card');
    const ringFill = document.getElementById('ring-fill');
    const confidenceVal = document.getElementById('confidence-val');
    const finalVerdict = document.getElementById('final-verdict');
    const predSpan = document.getElementById('pred-span');
    
    let currentFile = null;

    // Handle Drag & Drop
    dropZone.addEventListener('click', () => fileInput.click());
    
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });
    
    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('dragover');
    });
    
    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        
        if (e.dataTransfer.files.length > 0) {
            handleFile(e.dataTransfer.files[0]);
        }
    });
    
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFile(e.target.files[0]);
        }
    });

    function handleFile(file) {
        if (file.type.indexOf('video') === -1) {
            alert('Please upload a valid video file.');
            return;
        }
        
        currentFile = file;
        const fileURL = URL.createObjectURL(file);
        videoPreview.src = fileURL;
        
        dropZone.style.display = 'none';
        previewContainer.style.display = 'flex';
        resultSection.style.display = 'none';
    }

    // Handle Analysis
    analyzeBtn.addEventListener('click', async () => {
        if (!currentFile) return;
        
        // UI State
        analyzeBtn.disabled = true;
        statusSection.style.display = 'block';
        resultSection.style.display = 'none';
        
        // Fake Progress Animation
        let progress = 0;
        const interval = setInterval(() => {
            if (progress < 90) {
                progress += Math.random() * 5;
                updateProgress(progress);
            }
        }, 500);

        // API Call
        const formData = new FormData();
        formData.append('video', currentFile);
        
        try {
            const response = await fetch('/detect', {
                method: 'POST',
                body: formData
            });
            
            const data = await response.json();
            
            clearInterval(interval);
            updateProgress(100);
            
            setTimeout(() => {
                statusSection.style.display = 'none';
                showResults(data);
            }, 800);
            
        } catch (error) {
            clearInterval(interval);
            alert('Error connecting to the server. Make sure FastAPI is running.');
            statusSection.style.display = 'none';
            analyzeBtn.disabled = false;
        }
    });

    function updateProgress(val) {
        progressFill.style.width = `${Math.min(val, 100)}%`;
        
        if (val < 30) statusText.innerText = "Extracting frames and facial bounding boxes...";
        else if (val < 60) statusText.innerText = "Processing rPPG physiological signals...";
        else if (val < 90) statusText.innerText = "Analyzing acoustic spectrum via librosa...";
        else statusText.innerText = "Running Attention-based Multimodal Fusion...";
    }

    function showResults(data) {
        const isFake = data.prediction === 'fake';
        const confidence = (data.confidence * 100).toFixed(1);
        
        resultSection.style.display = 'block';
        analyzeBtn.disabled = false;
        
        // Reset classes
        resultCard.className = 'result-card';
        if (isFake) {
            resultCard.classList.add('is-fake');
            finalVerdict.innerText = 'FAKE';
            predSpan.innerText = 'AI MANIPULATED';
            predSpan.style.color = 'var(--fake-color)';
        } else {
            resultCard.classList.add('is-real');
            finalVerdict.innerText = 'REAL';
            predSpan.innerText = 'AUTHENTIC';
            predSpan.style.color = 'var(--real-color)';
        }
        
        confidenceVal.innerText = 0;
        
        // Animate counter
        let currScore = 0;
        const scoreInterval = setInterval(() => {
            currScore += 2;
            if (currScore >= confidence) {
                currScore = confidence;
                clearInterval(scoreInterval);
            }
            confidenceVal.innerText = currScore.toFixed(1);
        }, 20);
        
        // Animate Ring
        // 100 is the total dash array
        setTimeout(() => {
            ringFill.setAttribute('stroke-dasharray', `${confidence}, 100`);
        }, 100);
        
        drawSimulatedrPPG(isFake);
    }
    
    // Aesthetic canvas wave generator to simulate the physiological feedback loop output
    function drawSimulatedrPPG(isFake) {
        const canvas = document.getElementById('rppg-canvas');
        const ctx = canvas.getContext('2d');
        
        // Resize canvas to match display size
        canvas.width = canvas.offsetWidth;
        canvas.height = canvas.offsetHeight;
        
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        
        ctx.beginPath();
        ctx.moveTo(0, canvas.height / 2);
        
        // Fake videos show chaotic / flat rPPG signatures. Real videos show sinusoidal peaks (heartbeats)
        ctx.strokeStyle = '#3b82f6';
        ctx.lineWidth = 2;
        
        for (let i = 0; i < canvas.width; i++) {
            let y;
            if (isFake) {
                // Chaotic high frequency noise representing failed rPPG extraction from static synthetic images
                y = (canvas.height / 2) + (Math.sin(i * 0.1) * 10) + (Math.random() * 20 - 10);
            } else {
                // Clean rhythmic heartbeat
                const beat = Math.sin(i * 0.05) * 20;
                // Add dicrotic notch
                const dicrotic = Math.sin(i * 0.1 + 1) * 5;
                y = (canvas.height / 2) + beat + dicrotic + (Math.random() * 2 - 1);
            }
            ctx.lineTo(i, y);
        }
        ctx.stroke();
    }
});
