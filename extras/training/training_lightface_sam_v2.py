import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from tqdm import tqdm
import matplotlib.pyplot as plt

class LowRankHead(nn.Module):
    def __init__(self, in_features=1280, bottleneck=128, out_features=256):
        super(LowRankHead, self).__init__()
        self.fc1 = nn.Linear(in_features, bottleneck, bias=False)
        self.fc2 = nn.Linear(bottleneck, out_features)

    def forward(self, x):
        x = self.fc1(x)
        x = F.relu(x, inplace=True)
        x = self.fc2(x)
        return x


class MarginCosineProduct(nn.Module):
    def __init__(self, in_features, num_classes, s=30.0, m=0.2):
        super().__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.randn(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x, labels=None):
        W = F.normalize(self.weight, p=2, dim=1)
        cosine = F.linear(x, W)

        if labels is None:
            return self.s * cosine

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1.0)

        logits = cosine - one_hot * self.m
        logits = logits * self.s
        return logits

class LightFaceSAM_V2(nn.Module):
    def __init__(self, num_classes, bottleneck=128, emb_dim=256):
        super().__init__()
        self.backbone = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
        self.backbone.classifier[1] = nn.Identity()

        self.embedding_head = LowRankHead(
            in_features=1280,
            bottleneck=bottleneck,
            out_features=emb_dim
        )

        self.margin_fc = MarginCosineProduct(
            in_features=emb_dim,
            num_classes=num_classes,
            s=30.0,
            m=0.2
        )

    def forward(self, x, labels=None):
        features = self.backbone(x)
        emb = self.embedding_head(features)
        emb = F.normalize(emb, p=2, dim=1)

        if labels is None:
            return emb

        logits = self.margin_fc(emb, labels)
        return logits, emb

strong_aug = transforms.Compose([
    transforms.RandomResizedCrop(112, scale=(0.75, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
    transforms.RandomGrayscale(p=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

basic_aug = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

train_dir = "F:/face_recognition_project/train/lfw_train"
base_dataset = datasets.ImageFolder(train_dir, transform=basic_aug)
num_classes = len(base_dataset.classes)

train_size = int(0.85 * len(base_dataset))
val_size = len(base_dataset) - train_size
train_dataset, val_dataset = random_split(base_dataset, [train_size, val_size])

train_dataset.dataset.transform = strong_aug
val_dataset.dataset.transform = basic_aug

batch_size = 8
accum_steps = 4

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

model = LightFaceSAM_V2(num_classes=num_classes, bottleneck=128, emb_dim=256).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)
rho = 0.05

best_ckpt_path = "F:/face_recognition_project/best_lightface_sam_v2.pth"

train_losses = []
train_accs = []
val_accs = []

def evaluate(model):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            logits, _ = model(imgs, labels)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    acc = 100.0 * correct / total
    print(f"Validation Accuracy: {acc:.2f}%")
    return acc

def train_sam(model, epochs=50):
    best_val_acc = 0.0

    for epoch in range(epochs):
        print(f"\n======= EPOCH {epoch+1}/{epochs} =======")

        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        step = 0

        optimizer.zero_grad()
        progress = tqdm(train_loader, ncols=120, desc="Training")

        for imgs, labels in progress:
            imgs, labels = imgs.to(device), labels.to(device)
            step += 1

            logits, _ = model(imgs, labels)
            loss = criterion(logits, labels) / accum_steps
            loss.backward()

            running_loss += loss.item() * accum_steps
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            progress.set_postfix({"loss": f"{loss.item():.4f}"})

            if step % accum_steps == 0:
                with torch.no_grad():
                    grad_norm = torch.norm(
                        torch.stack([
                            p.grad.norm()
                            for p in model.parameters()
                            if p.grad is not None
                        ])
                    )
                    scale = rho / (grad_norm + 1e-12)

                original_params = {}
                for name, p in model.named_parameters():
                    if p.requires_grad and p.grad is not None:
                        original_params[name] = p.data.clone()

                with torch.no_grad():
                    for p in model.parameters():
                        if p.grad is not None:
                            e = p.grad * scale
                            p.add_(e)

                optimizer.zero_grad()
                logits_pert, _ = model(imgs, labels)
                loss_pert = criterion(logits_pert, labels) / accum_steps
                loss_pert.backward()

                with torch.no_grad():
                    for name, p in model.named_parameters():
                        if name in original_params:
                            p.data.copy_(original_params[name])

                optimizer.step()
                optimizer.zero_grad()

        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100.0 * correct / total

        train_losses.append(epoch_loss)
        train_accs.append(epoch_acc)

        print(f"Epoch {epoch+1}: Loss={epoch_loss:.4f}, Train Acc={epoch_acc:.2f}%")

        val_acc = evaluate(model)
        val_accs.append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_ckpt_path)
            print(f"🔥 Saved BEST LightFace-SAM v2 model with Val Acc = {best_val_acc:.2f}%")

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss (LightFace-SAM v2)')
    plt.grid(True)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label='Train Acc')
    plt.plot(val_accs, label='Val Acc')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Train vs Val Accuracy (LightFace-SAM v2)')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig("lightface_sam_v2_training_curves.png", dpi=300)
    plt.show()

if __name__ == "__main__":
    train_sam(model, epochs=50)
