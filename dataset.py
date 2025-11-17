import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import cv2
import os

class XRayDataset(Dataset):
   
    IMG_SIZE = 256
    INPUT_CHANNELS = 3

    def __init__(self, df, is_train=True):
        
        self.df = df
        self.is_train = is_train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        img_path = os.path.join('data', row['xrays'])
        image = cv2.imread(img_path, cv2.IMREAD_COLOR)
        
        if image is None:
            print(f"Error: Unable to load image {img_path}")
            return torch.zeros((self.INPUT_CHANNELS, self.IMG_SIZE, self.IMG_SIZE), dtype=torch.float), \
                   torch.zeros((1, self.IMG_SIZE, self.IMG_SIZE), dtype=torch.float)

        image = cv2.resize(image, (self.IMG_SIZE, self.IMG_SIZE))
        image = image / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1).float() 
        
        if 'masks' in row and pd.notna(row['masks']):
            mask_path = os.path.join('data', row['masks'])
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            
            if mask is None:
                print(f"Warning: Unable to load mask {mask_path}, an empty mask will be used")
                mask = np.zeros((self.IMG_SIZE, self.IMG_SIZE), dtype=np.uint8)
            else:
                mask = cv2.resize(mask, (self.IMG_SIZE, self.IMG_SIZE))
                mask = (mask > 0).astype(np.uint8)
            mask = torch.from_numpy(mask).unsqueeze(0).float()
        else:
            mask = torch.zeros((1, self.IMG_SIZE, self.IMG_SIZE), dtype=torch.float)

        return image, mask