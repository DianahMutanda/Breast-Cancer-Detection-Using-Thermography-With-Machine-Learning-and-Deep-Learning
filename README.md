# Breast-Cancer-Detection-Using-Thermography-Through-Machine-Learning-and-Deep-Learning
Breast cancer remains one of the leading causes of cancer related deaths among women globally. Early detection is critical for improving survival rates and saving premature victims from obtaining it.  

# BREAST CANCER DETECTION
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns

# DEVICE CONFIGURATION
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# DATA PREPROCESSING
transform = transforms.Compose([
    transforms.Resize((128, 128)),  # As stated in PPT
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

dataset = datasets.ImageFolder(root="dataset/", transform=transform)
train_loader = DataLoader(dataset, batch_size=32, shuffle=True)

# CNN MODEL (Enhanced Architecture)
class CNN_Model(nn.Module):
    def __init__(self):
        super(CNN_Model, self).__init__()

        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.fc_layers = nn.Sequential(
            nn.Linear(64 * 16 * 16, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 3)  # Normal, Benign, Malignant
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x

model = CNN_Model().to(device)

# TRAINING
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 10

for epoch in range(epochs):
    model.train()
    running_loss = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss:.4f}")

torch.save(model.state_dict(), "cnn_breast_cancer_model.pth")

# FEATURE EXTRACTION FOR SVM & RF
model.eval()
features = []
targets = []

with torch.no_grad():
    for images, labels in train_loader:
        images = images.to(device)
        outputs = model.conv_layers(images)
        outputs = outputs.view(outputs.size(0), -1)

        features.append(outputs.cpu().numpy())
        targets.append(labels.numpy())

X = np.vstack(features)
y = np.hstack(targets)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# SVM MODEL
svm_model = SVC(probability=True)
svm_model.fit(X_train, y_train)
svm_preds = svm_model.predict(X_test)

# RANDOM FOREST MODEL
rf_model = RandomForestClassifier()
rf_model.fit(X_train, y_train)
rf_preds = rf_model.predict(X_test)

# EVALUATION FUNCTION
def evaluate_model(name, y_test, preds, probs=None):
    print(f"\n{name} Performance:")
    print("Accuracy:", accuracy_score(y_test, preds))
    print("Precision:", precision_score(y_test, preds, average='weighted'))
    print("Recall:", recall_score(y_test, preds, average='weighted'))
    print("F1 Score:", f1_score(y_test, preds, average='weighted'))

    cm = confusion_matrix(y_test, preds)
    sns.heatmap(cm, annot=True, fmt='d')
    plt.title(f"{name} Confusion Matrix")
    plt.show()

# RESULTS
evaluate_model("SVM", y_test, svm_preds)
evaluate_model("Random Forest", y_test, rf_preds)
