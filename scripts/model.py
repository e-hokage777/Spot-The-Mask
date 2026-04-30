import torch.nn as nn
import torch
import pytorch_lightning as pl
import timm
from torchmetrics.classification import BinaryAUROC

class MaskModel(pl.LightningModule):
    def __init__(self, lr=1e-4):
        super().__init__()
        self.save_hyperparameters()

        self.model = timm.create_model(
            "resnext101_64x4d",
            pretrained=True,
            num_classes=1
        )

        self.criterion = nn.BCEWithLogitsLoss()
        self.auroc = BinaryAUROC()

    def forward(self, x):
        return self.model(x).squeeze(1)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)

        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)

        probs = torch.sigmoid(logits)
        self.auroc.update(probs, y.int())

        self.log("val_loss", loss, prog_bar=True)

    def on_validation_epoch_end(self):
        auc = self.auroc.compute()
        self.log("val_auc", auc, prog_bar=True)
        self.auroc.reset()

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
        return [optimizer], [scheduler]