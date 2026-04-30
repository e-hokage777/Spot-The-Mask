from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from model import MaskModel
from dataset import MaskDataModule

datamodule = MaskDataModule(
    csv_path="train_labels.csv",
    img_dir="images/",
    batch_size=32
)

model = MaskModel(lr=1e-4)

checkpoint = ModelCheckpoint(
    monitor="val_auc",
    mode="max",
    save_top_k=1
)

trainer = Trainer(
    max_epochs=15,
    accelerator="auto",
    precision=16,
    callbacks=[checkpoint]
)

trainer.fit(model, datamodule)