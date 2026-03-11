import os
import argparse
from inference.pipeline import DeepfakeInferencePipeline

def main():
    parser = argparse.ArgumentParser(description="Evaluate a video for deepfake manipulation.")
    parser.add_argument("video_path", type=str, help="Path to the video file to analyze.")
    parser.add_argument("--model", type=str, default="saved_models/best_model.pth", help="Path to best model weights")
    args = parser.parse_args()
    
    if not os.path.exists(args.video_path):
        print(f"Error: Video file not found at {args.video_path}")
        return
        
    print(f"Loading Inference Pipeline...")
    try:
        pipeline = DeepfakeInferencePipeline(model_path=args.model)
    except Exception as e:
        print(f"Could not load specific weights. Running with base model for testing. {e}")
        pipeline = DeepfakeInferencePipeline(model_path=None)
        
    print(f"\nAnalyzing video: {args.video_path} ...\n")
    
    try:
        results = pipeline.check_deepfake(args.video_path)
        
        print("+" + "-"*40 + "+")
        print(f"| DEEPFAKE DETECTION RESULTS             |")
        print("+" + "-"*40 + "+")
        print(f"| Prediction: {results['prediction'].upper():<26} |")
        print(f"| Confidence: {results['confidence']*100:.2f}%{' ':>24}|")
        print(f"| Probability Fake: {results['probability']:.4f}{' ':>16}|")
        print("+" + "-"*40 + "+")
        
    except Exception as e:
        print(f"An error occurred during inference: {e}")

if __name__ == "__main__":
    main()
