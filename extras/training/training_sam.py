import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

class FaceRecognitionModel(nn.Module):
    def __init__(self, num_classes=5749):
        super(FaceRecognitionModel, self).__init__()
        self.backbone = models.mobilenet_v2(pretrained=True)
        self.backbone.classifier[1] = nn.Identity()
        self.embedding_layer = nn.Linear(1280, 1024)
        self.classifier = nn.Linear(1024, num_classes)

    def forward(self, x):
        features = self.backbone(x)
        embeddings = self.embedding_layer(features)
        outputs = self.classifier(embeddings)
        return outputs

transform = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

train_dir = 'F:/face_recognition_project/train/lfw_train'
dataset = datasets.ImageFolder(root=train_dir, transform=transform)

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

batch_size = 8

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

num_classes = len(dataset.classes)
model = FaceRecognitionModel(num_classes=num_classes).to(device)

criterion = nn.CrossEntropyLoss()
base_optimizer = optim.Adam(model.parameters(), lr=1e-4)
scheduler = optim.lr_scheduler.StepLR(base_optimizer, step_size=10, gamma=0.1)

rho = 0.05

train_losses = []
train_accuracies = []
val_accuracies = []

def evaluate_model(model, val_loader):
    model.eval()
    correct_preds = 0
    total_preds = 0

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            correct_preds += torch.sum(preds == labels).item()
            total_preds += labels.size(0)

    accuracy = 100.0 * correct_preds / total_preds if total_preds > 0 else 0.0
    print(f'Validation Accuracy: {accuracy:.2f}%')
    return accuracy

def train_model_sam(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs=20):
    best_val_accuracy = 0.0

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct_preds = 0
        total_preds = 0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()

            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct_preds += torch.sum(preds == labels).item()
            total_preds += labels.size(0)

            grad_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    grad_norm += p.grad.norm() ** 2
            grad_norm = grad_norm.sqrt()
            eps = 1e-12
            scale = rho / (grad_norm + eps)

            with torch.no_grad():
                for p in model.parameters():
                    if p.grad is None:
                        continue
                    e = p.grad * scale
                    p.add_(e)
                    p.sam_e = e

            optimizer.zero_grad()
            outputs_perturbed = model(inputs)
            loss_perturbed = criterion(outputs_perturbed, labels)
            loss_perturbed.backward()

            with torch.no_grad():
                for p in model.parameters():
                    if hasattr(p, "sam_e"):
                        p.sub_(p.sam_e)
                        del p.sam_e
            optimizer.step()

        scheduler.step()

        epoch_loss = running_loss / len(train_loader)
        epoch_accuracy = 100.0 * correct_preds / total_preds if total_preds > 0 else 0.0

        train_losses.append(epoch_loss)
        train_accuracies.append(epoch_accuracy)

        print(f'Epoch [{epoch + 1}/{num_epochs}], '
              f'Loss: {epoch_loss:.4f}, '
              f'Accuracy: {epoch_accuracy:.2f}%')

        val_accuracy = evaluate_model(model, val_loader)
        val_accuracies.append(val_accuracy)

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save(model.state_dict(), 'best_face_recognition_model_sam.pth')
            print("Saved new best SAM model with val acc:", best_val_accuracy)

train_model_sam(model, train_loader, val_loader, criterion, base_optimizer, scheduler, num_epochs=20)

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(range(1, len(train_losses) + 1), train_losses, label='Train Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss (SAM)')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(range(1, len(train_accuracies) + 1), train_accuracies, label='Train Acc')
plt.plot(range(1, len(val_accuracies) + 1), val_accuracies, label='Val Acc')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.title('Train vs Val Accuracy (SAM)')
plt.legend()

plt.tight_layout()
plt.show()
