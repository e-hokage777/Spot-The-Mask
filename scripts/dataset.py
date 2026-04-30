import os
import pandas as pd
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import pytorch_lightning as pl

class MaskDataset(Dataset):
    def __init__(self, df, img_dir, transforms=None):
        self.df = df
        self.img_dir = img_dir
        self.transforms = transforms

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row['id'])

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transforms:
            image = self.transforms(image=image)["image"]

        label = torch.tensor(row['target'], dtype=torch.float32)
        return image, label


class MaskDataModule(pl.LightningDataModule):
    def __init__(self, csv_path, img_dir, batch_size=32):
        super().__init__()
        self.csv_path = csv_path
        self.img_dir = img_dir
        self.batch_size = batch_size

    def setup(self, stage=None):
        df = pd.read_csv(self.csv_path)

        # simple split (you can replace with stratified KFold later)
        train_df = df.sample(frac=0.8, random_state=42)
        val_df = df.drop(train_df.index)

        train_tfms = A.Compose([
            A.Resize(224, 224),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.2),
            A.ShiftScaleRotate(p=0.2),
            A.Normalize(),
            ToTensorV2()
        ])

        val_tfms = A.Compose([
            A.Resize(224, 224),
            A.Normalize(),
            ToTensorV2()
        ])

        self.train_dataset = MaskDataset(train_df, self.img_dir, train_tfms)
        self.val_dataset = MaskDataset(val_df, self.img_dir, val_tfms)

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=4)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=4)