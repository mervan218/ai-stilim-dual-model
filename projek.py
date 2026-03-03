import os
import torch
import torchvision
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Dataset klasör yolu (düzenle)
DATA_DIR = "datasetk"  # dataset klasörünü buraya koy

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Kullanılan cihaz:", device)

# Veri dönüşümleri
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# Veri yükleme
dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_datasetk, val_datasetk = torch.utils.data.random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_datasetk, batch_size=32, shuffle=True)
val_loader = DataLoader(val_datasetk, batch_size=32)

# Model (ResNet18, son katmanı 13 sınıf için)
model = models.resnet18(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, 12)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Kayıt için listeler
train_acc_list, val_acc_list, loss_list = [], [], []

# Erken durdurma parametreleri
best_val_acc = 0
epochs_no_improve = 0
n_epochs_stop = 3

max_epochs = 20  # Maksimum epoch

for epoch in range(max_epochs):
    model.train()
    correct, total, running_loss = 0, 0, 0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    train_acc = correct / total
    train_acc_list.append(train_acc)
    loss_list.append(running_loss / len(train_loader))

    # Doğrulama
    model.eval()
    correct, total = 0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    val_acc = correct / total
    val_acc_list.append(val_acc)

    print(f"Epoch {epoch+1}: Train Acc={train_acc:.4f}, Val Acc={val_acc:.4f}, Loss={running_loss / len(train_loader):.4f}")

    # Erken durdurma kontrolü
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        epochs_no_improve = 0
        torch.save(model.state_dict(), "best_modelk.pth")  # En iyi modeli kaydet
    else:
        epochs_no_improve += 1
        if epochs_no_improve == n_epochs_stop:
            print(f"Erken durdurma tetiklendi. {n_epochs_stop} epoch boyunca iyileşme yok.")
            break

# Confusion Matrix çizimi
cm = confusion_matrix(all_labels, all_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=dataset.classes)
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.savefig("confusion_matrixk.png")
plt.close()

# Accuracy per class hesapla
class_accuracy = {}
cm_sum = cm.sum(axis=1)
for idx, class_name in enumerate(dataset.classes):
    class_accuracy[class_name] = round(100 * cm[idx, idx] / cm_sum[idx], 2)

# Grafikler

# Accuracy per epoch
plt.figure()
plt.plot(range(1, len(train_acc_list)+1), train_acc_list, label="Train Accuracy")
plt.plot(range(1, len(val_acc_list)+1), val_acc_list, label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Accuracy per Epoch")
plt.legend()
plt.savefig("accuracy_per_epochk.png")
plt.close()

# Loss per epoch
plt.figure()
plt.plot(range(1, len(loss_list)+1), loss_list, label="Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss per Epoch")
plt.legend()
plt.savefig("loss_per_epochk.png")
plt.close()

# Accuracy per class bar chart
plt.figure(figsize=(10, 6))
plt.bar(class_accuracy.keys(), class_accuracy.values())
plt.xticks(rotation=45, ha="right")
plt.ylabel("Accuracy (%)")
plt.title("Accuracy per Class")
plt.tight_layout()
plt.savefig("accuracy_per_classk.png")
plt.close()
import pickle

# Eğitim istatistiklerini kaydet
metrics = {
    "train_acc_list": train_acc_list,
    "val_acc_list": val_acc_list,
    "loss_list": loss_list,
    "class_accuracy": class_accuracy
}

with open("metricsk.pkl", "wb") as f:
    pickle.dump(metrics, f)

print("metrics.pkl başarıyla kaydedildi.")
