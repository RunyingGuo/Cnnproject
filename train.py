import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import os
from tqdm import tqdm

from model import UNetLext
from utils import dice_loss_from_logits, dice_score_from_logits

try:
    from dataset import XRayDataset
except ImportError:
    print("Error: 'dataset.py' not found.")
    print("Make sure you have created 'dataset.py' and it is in the same folder.")
    exit()

INPUT_CHANNELS = 3
OUTPUT_CHANNELS = 1
MODEL_BASIC_WIDTH = 32
MODEL_DEPTH = 5


def run_training(args):
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {DEVICE}")
    os.makedirs(args.out_dir, exist_ok=True) 
    train_csv_path = os.path.join(args.csv_dir, 'train.csv')
    val_csv_path = os.path.join(args.csv_dir, 'val.csv')
    
    try:
        df_train = pd.read_csv(train_csv_path)
        df_val = pd.read_csv(val_csv_path)
    except FileNotFoundError as e:
        print(f"Error: CSV file not found: {e}")
        print(f"Please check 'train.csv' and 'val.csv' in the '{args.csv_dir}' folder.")
        print("Have you run the 'create_csvs.py' script?")
        return

    train_dataset = XRayDataset(df_train, is_train=True)
    val_dataset = XRayDataset(df_val, is_train=False)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    model = UNetLext(
        input_channels=INPUT_CHANNELS,
        output_channels=OUTPUT_CHANNELS,
        basic_width=MODEL_BASIC_WIDTH,
        depth=MODEL_DEPTH
    ).to(DEVICE)

    criterion = dice_loss_from_logits 
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    
    best_val_dice = -1.0
    
    print("--- Start Training ---")
    
    num_epochs = int(args.epochs)
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        
        pbar_train = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        for images, masks in pbar_train:
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)
            
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, masks)
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            pbar_train.set_postfix(loss=loss.item())
        
        avg_train_loss = train_loss / len(train_loader)

        model.eval()
        val_dice = 0.0
        pbar_val = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]")
        
        with torch.no_grad():
            for images, masks in pbar_val:
                images = images.to(DEVICE)
                masks = masks.to(DEVICE)
                
                logits = model(images)
                
                score = dice_score_from_logits(logits, masks)
                val_dice += score
                pbar_val.set_postfix(dice=score)

        avg_val_dice = val_dice / len(val_loader)
        
        print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {avg_train_loss:.4f} - Val Dice: {avg_val_dice:.4f}")

        if avg_val_dice > best_val_dice:
            best_val_dice = avg_val_dice
            save_path = os.path.join(args.out_dir, "best_model.pth")
            torch.save(model.state_dict(), save_path)
            print(f"Model saved to: {save_path} (Dice: {best_val_dice:.4f})")

    print("--- Training complete ---")
    print(f"Best validation set Dice score: {best_val_dice:.4f}")