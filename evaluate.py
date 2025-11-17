import torch
import numpy as np
import pandas as pd
import os
import cv2
from tqdm import tqdm

from model import UNetLext
from utils import dice_score_from_logits
from args import get_args 

INPUT_CHANNELS = 3
OUTPUT_CHANNELS = 1
IMG_SIZE = 256
RESULTS_DIR = "results/"

MODEL_BASIC_WIDTH = 32
MODEL_DEPTH = 5

def load_and_preprocess_image(path, img_size):
    full_path = os.path.join('data', path)
    img = cv2.imread(full_path, cv2.IMREAD_COLOR) 
    if img is None:
        print(f"Warning: Unable to read image {full_path}")
        return None
    img = cv2.resize(img, (img_size, img_size))
    img = img / 255.0

    img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float()
    return img

def load_and_preprocess_mask(path, img_size):
    full_path = os.path.join('data', path)
    mask = cv2.imread(full_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(f"Warning: Cannot read mask {full_path}")
        return None
    mask = cv2.resize(mask, (img_size, img_size))
    mask = (mask > 0).astype(np.uint8)

    mask = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).float()
    return mask

def evaluate_on_validation_set(args, model, device):
    
    print("--- 1. Start evaluating Dice scores on the validation set (val.csv) ---")
    
    val_csv_path = os.path.join(args.csv_dir, "val.csv") 
    if not os.path.exists(val_csv_path):
        print(f"Wrong:can't find {val_csv_path}")
        print("Make sure you have run the 'create_csvs.py' script.")
        return
        
    val_df = pd.read_csv(val_csv_path)
    model.eval()
    all_dice_scores = []
    
    with torch.no_grad():
        for _, row in tqdm(val_df.iterrows(), total=len(val_df), desc="Evaluating (val)"):
            img_path = row['xrays']
            mask_path = row['masks']
            
            image = load_and_preprocess_image(img_path, IMG_SIZE)
            target_mask = load_and_preprocess_mask(mask_path, IMG_SIZE)
            
            if image is None or target_mask is None:
                print(f"{img_path} is skipped because the file failed to load.")
                continue
                
            image = image.to(device)
            target_mask = target_mask.to(device)
            
            logits = model(image)
            dice = dice_score_from_logits(logits, target_mask) 
            all_dice_scores.append(dice)
            
    if not all_dice_scores:
        print("Error: No images were evaluated. Please check the path")
        return

    avg_dice = np.mean(all_dice_scores)
    print(f"\n--- Evaluation complete ---")
    print(f"Number of validation set images: {len(all_dice_scores)}")
    print(f"Average Dice score: {avg_dice:.4f}")
    return avg_dice

def generate_test_predictions(args, model, device):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    print(f"\n--- 2. Start generating prediction masks on the test set (test.csv)---")
    print(f"Prediction results will be stored in: {RESULTS_DIR}")
    
    test_csv_path = os.path.join(args.csv_dir, "test.csv")
    if not os.path.exists(test_csv_path):
        print(f"Error: {test_csv_path} not found")
        print("Please ensure you have run the 'create_csvs.py' script")
        return
        
    test_df = pd.read_csv(test_csv_path)
    model.eval()
    
    with torch.no_grad():
        for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Generate Prediction (test)"):
            img_path = row['xrays']
            
            image = load_and_preprocess_image(img_path, IMG_SIZE)
            if image is None:
                print(f"Skip {img_path} because file loading failed.")
                continue

            image = image.to(device)
            logits = model(image)
            
            probs = torch.sigmoid(logits)
            pred_mask = (probs > 0.5).float()
            
            pred_mask_np = pred_mask.squeeze().cpu().numpy()
            pred_mask_np = (pred_mask_np * 255).astype(np.uint8)
            
            save_filename = os.path.basename(row['xrays'])
            save_path = os.path.join(RESULTS_DIR, save_filename)
            cv2.imwrite(save_path, pred_mask_np)
            
    print("--- Prediction mask generation complete ---")


def main_evaluate():
    args = get_args() 
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {DEVICE}")

    model = UNetLext(
        input_channels=INPUT_CHANNELS,
        output_channels=OUTPUT_CHANNELS,
        basic_width=MODEL_BASIC_WIDTH,
        depth=MODEL_DEPTH
    ).to(DEVICE)
    
    model_weights_path = os.path.join(args.out_dir, "best_model.pth")
    if not os.path.exists(model_weights_path):
        print(f"Error: Model weights not found in '{model_weights_path}'")
        return
        
    try:
        model.load_state_dict(torch.load(model_weights_path, map_location=DEVICE))
        print(f"Successfully loaded model weights from '{model_weights_path}'.")
    except Exception as e:
        print(f"Error: Failed to load model weights")
        print(f"Specific error: {e}")
        return

    evaluate_on_validation_set(args, model, DEVICE)
    
    generate_test_predictions(args, model, DEVICE)

if __name__ == "__main__":
    main_evaluate()