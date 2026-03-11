import argparse
import os
import glob
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader

from models.fusion import MultimodalDeepfakeDetector
from training.dataset import DeepfakeDataset
from training.trainer import DeepfakeTrainer

def get_video_files(directory):
    """Recursively finds all mp4 and avi files in the directory."""
    files = []
    for ext in ('*.mp4', '*.avi'):
        files.extend(glob.glob(os.path.join(directory, '**', ext), recursive=True))
    return files

def main():
    parser = argparse.ArgumentParser(description="Train the Multimodal Deepfake Detector")
    parser.add_argument("--real_dir", type=str, required=True, help="Directory containing real videos")
    parser.add_argument("--fake_dir", type=str, required=True, help="Directory containing fake/manipulated videos")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for training")
    parser.add_argument("--epochs", type=int, default=40, help="Number of training epochs")
    parser.add_argument("--val_split", type=float, default=0.2, help="Validation split ratio")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to use (cuda or cpu)")
    parser.add_argument("--save_dir", type=str, default="saved_models", help="Directory to save the best model weights")
    
    args = parser.parse_args()
    
    # 1. Gather samples
    print(f"Gathering samples from directories...")
    real_videos = get_video_files(args.real_dir)
    fake_videos = get_video_files(args.fake_dir)
    
    print(f"Found {len(real_videos)} real videos and {len(fake_videos)} fake videos.")
    if len(real_videos) == 0 and len(fake_videos) == 0:
        print("Error: No videos found. Please check your directories.")
        return
        
    samples = [(path, 0.0) for path in real_videos] + [(path, 1.0) for path in fake_videos]
    
    # 2. Split dataset
    train_samples, val_samples = train_test_split(samples, test_size=args.val_split, random_state=42)
    print(f"Training on {len(train_samples)} samples, Validating on {len(val_samples)} samples.")
    
    # 3. Initialize Datasets and DataLoaders
    # Note: Using small batch sizes as multimodal architectures require significant VRAM
    train_dataset = DeepfakeDataset(train_samples, is_train=True)
    val_dataset = DeepfakeDataset(val_samples, is_train=False)
    
    # Create num_workers according to OS/System (0 is safer on Windows)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)
    
    # 4. Initialize Model
    print(f"Initializing Multimodal Model on {args.device}...")
    model = MultimodalDeepfakeDetector()
    
    # Optional: Load existing weights to resume training
    best_model_path = os.path.join(args.save_dir, 'best_model.pth')
    if os.path.exists(best_model_path):
        print(f"Found existing weights at {best_model_path}. Resuming training...")
        try:
            model.load_state_dict(torch.load(best_model_path, map_location=args.device))
        except Exception as e:
            print(f"Could not load weights: {e}. Starting fresh.")
    
    # 5. Initialize Trainer
    trainer = DeepfakeTrainer(model=model, train_loader=train_loader, val_loader=val_loader, device=args.device)
    
    # 6. Start Training
    print("Starting Training Loop...")
    trainer.train(epochs=args.epochs, save_dir=args.save_dir)

if __name__ == "__main__":
    main()
