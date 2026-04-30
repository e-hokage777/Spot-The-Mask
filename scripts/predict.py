import cv2
import torch

def predict(model, img_path, transforms):
    image = cv2.imread(img_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    image = transforms(image=image)["image"].unsqueeze(0).to(model.device)

    with torch.no_grad():
        logits = model(image)
        prob = torch.sigmoid(logits).item()

    return prob