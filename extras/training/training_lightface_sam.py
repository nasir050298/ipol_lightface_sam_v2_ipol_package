import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import torch.nn.functional as F
import matplotlib.pyplot as plt
from tqdm import tqdm

class LowRankHead(nn.Module):
    def __init__(self, in_features=1280, bottleneck=256, out_features=1024):
        super().__init__()
        self.fc1 = nn.Linear(in_features, bottleneck, bias=False)
        self.fc2 = nn.Linear(bottleneck, out_features)

    def forward(self, x):
        x = self.fc1(x)
        x = F.relu(x, inplace=True)
        x = self.fc2(x)
        return x

class MarginCosineProduct(nn.Module):
    def __init__(self, in_features, num_classes, s=30.0, m=0.35):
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
        one_hot.scatter_(1, labels.view(-1, 1), 1)

        logits = cosine - one_hot * self.m
        return logits * self.s

class LightFaceSAM(nn.Module):
    def __init__(self, num_classes, bottleneck=256, emb_dim=1024):
        super().__init__()
        self.backbone = models.mobilenet_v2(pretrained=True)
        self.backbone.classifier[1] = nn.Identity()

        self.embedding_head = LowRankHead(1280, bottleneck, emb_dim)
        self.margin_fc = MarginCosineProduct(emb_dim, num_classes)

    def forward(self, x, labels=None):
        f = self.backbone(x)
        emb = self.embedding_head(f)
        emb = F.normalize(emb, p=2, dim=1)

        if labels is None:
            return emb

        logits = self.margin_fc(emb, labels)
        return logits, emb

strong_aug = transforms.Compose([
    transforms.RandomResizedCrop((112, 112), scale=(0.80, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
    transforms.RandomRotation(6),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

basic_aug = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

train_dir = "F:/face_recognition_project/train/lfw_train"
dataset_clean = datasets.ImageFolder(train_dir, transform=basic_aug)

train_size = int(0.85 * len(dataset_clean))
val_size = len(dataset_clean) - train_size
train_dataset, val_dataset = random_split(dataset_clean, [train_size, val_size])

train_dataset.dataset.transform = strong_aug
val_dataset.dataset.transform = basic_aug

batch_size = 8
accum_steps = 4

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

model = LightFaceSAM(num_classes=len(dataset_clean.classes)).to(device)
criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(model.parameters(), lr=1e-4)
rho = 0.05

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
            preds = logits.argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    acc = 100 * correct / total
    print(f"Validation Accuracy: {acc:.2f}%")
    return acc

def train_sam(model, epochs):
    best_acc = 0

    for epoch in range(epochs):
        print(f"\n======= EPOCH {epoch+1}/{epochs} =======")
        model.train()

        running_loss = 0.0
        correct = 0
        total = 0
        step = 0

        progress = tqdm(train_loader, desc="Training", ncols=120)
        optimizer.zero_grad()

        for imgs, labels in progress:
            imgs, labels = imgs.to(device), labels.to(device)
            step += 1

            logits, _ = model(imgs, labels)
            loss = criterion(logits, labels) / accum_steps
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)

            running_loss += loss.item()

            preds = logits.argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            progress.set_postfix({"Loss": f"{loss.item():.4f}"})

            if step % accum_steps == 0:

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
                    if p.requires_grad:
                        original_params[name] = p.data.clone()

                with torch.no_grad():
                    for p in model.parameters():
                        if p.grad is not None:
                            e = p.grad * scale
                            p.add_(e)

                optimizer.zero_grad()
                logits2, _ = model(imgs, labels)
                loss2 = criterion(logits2, labels) / accum_steps
                loss2.backward()

                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)

                with torch.no_grad():
                    for name, p in model.named_parameters():
                        if p.requires_grad:
                            p.data.copy_(original_params[name])

                optimizer.step()
                optimizer.zero_grad()

        train_loss = running_loss
        train_acc = 100 * correct / total
        train_losses.append(train_loss)
        train_accs.append(train_acc)

        print(f"Epoch {epoch+1}: Loss={train_loss:.4f}, Train Acc={train_acc:.2f}%")

        val_acc = evaluate(model)
        val_accs.append(val_acc)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "best_lightface_sam_model.pth")
            print(f"🔥 Saved BEST model with Val Acc = {best_acc:.2f}%")

train_sam(model, epochs=120)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(train_losses)
plt.title("Training Loss")

plt.subplot(1, 2, 2)
plt.plot(train_accs, label="Train Acc")
plt.plot(val_accs, label="Val Acc")
plt.legend()
plt.title("Accuracy Curves")

plt.savefig("lightface_sam_training_final.png", dpi=300)
plt.show()
