import os
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

# -----------------------------
# CONFIG
# -----------------------------
train_dir = 'trial_data/train'
test_dir = 'trial_data/test'

img_width, img_height = 224, 224
batch_size = 32
epochs = 30

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# -----------------------------
# DATA LOADERS
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((img_width, img_height)),
    transforms.ToTensor()  # automatically scales to [0,1]
])

train_data = datasets.ImageFolder(train_dir, transform=transform)
test_data = datasets.ImageFolder(test_dir, transform=transform)

train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

class_names = train_data.classes
print("Classes:", class_names)

# -----------------------------
# MODEL (PyTorch CNN)
# -----------------------------
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3), nn.ReLU(), nn.MaxPool2d(2),
        )
        # Calculate flatten size: depends on your image size
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 26 * 26, 512), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x

model = CNN().to(device)

criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# -----------------------------
# TRAINING LOOP
# -----------------------------
print("\nStarting Training...\n")

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    
    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.float().unsqueeze(1).to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch {epoch+1}/{epochs} - Loss: {running_loss/len(train_loader):.4f}")

# -----------------------------
# EVALUATION
# -----------------------------
print("\nEvaluating model...\n")
model.eval()

y_true = []
y_pred = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        preds = (outputs.cpu().numpy() >= 0.5).astype(int)

        y_pred.extend(preds.flatten())
        y_true.extend(labels.numpy())

# Accuracy
accuracy = np.mean(np.array(y_pred) == np.array(y_true))
print(f"Test Accuracy: {accuracy * 100:.2f}%")

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)
print("\nConfusion Matrix:")
print(cm)

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.show()

# Classification report
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))

# -----------------------------
# SAVE MODEL
# -----------------------------
torch.save(model.state_dict(), "skin_cancer_classifier_pytorch.pth")
print("\nModel saved as skin_cancer_classifier_pytorch.pth")

# -----------------------------
# PREDICTION UTILITIES
# -----------------------------
def preprocess_single_image(image_path, target_size=(224, 224)):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image at {image_path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, target_size)
    img = img.astype(np.float32) / 255.0

    img = np.transpose(img, (2, 0, 1))  # HWC → CHW
    img = np.expand_dims(img, axis=0)   # batch dimension

    return torch.tensor(img)

def predict_image(model, image_path):
    model.eval()
    img = preprocess_single_image(image_path).to(device)

    with torch.no_grad():
        prob = float(model(img).item())

    label = "Malignant" if prob >= 0.5 else "Benign"
    confidence = prob if prob >= 0.5 else 1 - prob

    print(f"\nPrediction for {image_path}: {label} ({confidence*100:.2f}% confidence)\n")
    return label, confidence

# -----------------------------
# LOAD MODEL + PREDICT
# -----------------------------
model = CNN().to(device)
model.load_state_dict(torch.load("skin_cancer_classifier_pytorch.pth", map_location=device))
model.eval()

predict_image(model, "myskin.jpg")

