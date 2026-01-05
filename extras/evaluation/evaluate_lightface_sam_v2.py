import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from PIL import Image
import numpy as np
from tqdm import tqdm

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
        self.backbone = mobilenet_v2(weights=None)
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


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

train_dir = "F:/face_recognition_project/train/lfw_train"
base_dataset = datasets.ImageFolder(train_dir)
num_classes = len(base_dataset.classes)
print("Number of classes (must match training):", num_classes)

model = LightFaceSAM_V2(num_classes=num_classes, bottleneck=128, emb_dim=256).to(device)

ckpt_path = "F:/face_recognition_project/best_lightface_sam_v2.pth"
state_dict = torch.load(ckpt_path, map_location=device)
model.load_state_dict(state_dict, strict=True)
model.eval()
print(f"Loaded checkpoint: {ckpt_path}")

transform = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


def load_image(img_path):
    img = Image.open(img_path).convert("RGB")
    return transform(img).unsqueeze(0).to(device)


@torch.no_grad()
def get_embedding(img_path, cache, model):
    if img_path in cache:
        return cache[img_path]
    x = load_image(img_path)
    emb = model(x, labels=None)
    emb = emb.cpu().numpy()[0]
    cache[img_path] = emb
    return emb


def cosine_sim(a, b):
    return float(np.dot(a, b))


def evaluate_pairs(ann_path, img_root, name):
    print(f"\nEvaluating {name}")
    print("Annotation file:", ann_path)
    print("Image root:", img_root)

    if not os.path.isfile(ann_path):
        print(f"!! Annotation file not found: {ann_path}")
        return

    if not os.path.isdir(img_root):
        print(f"!! Image root folder not found: {img_root}")
        return

    pairs = []
    with open(ann_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 3:
                continue
            label_str, p1_rel, p2_rel = parts
            try:
                label = int(label_str)
            except:
                continue

            img1 = os.path.join(img_root, os.path.basename(p1_rel))
            img2 = os.path.join(img_root, os.path.basename(p2_rel))

            if os.path.isfile(img1) and os.path.isfile(img2):
                pairs.append((label, img1, img2))

    print(f"Total valid pairs: {len(pairs)}")
    if len(pairs) == 0:
        print("No valid pairs found. Check paths/ann file.")
        return

    emb_cache = {}
    scores = []
    labels = []

    for label, img1, img2 in tqdm(pairs, desc=f"Pairs {name}", ncols=100):
        e1 = get_embedding(img1, emb_cache, model)
        e2 = get_embedding(img2, emb_cache, model)
        sim = cosine_sim(e1, e2)

        scores.append(sim)
        labels.append(label)

    scores = np.array(scores)
    labels = np.array(labels)

    best_acc = 0.0
    best_th = 0.0

    for th in np.linspace(-1.0, 1.0, 400):
        preds = (scores > th).astype(int)
        acc = (preds == labels).mean()
        if acc > best_acc:
            best_acc = acc
            best_th = th

    print(f"Best accuracy on {name}: {best_acc * 100:.2f}% at threshold {best_th:.4f}")

if __name__ == "__main__":
    aligned_root = "F:/face_recognition_project/test/aligned_test_pack"

    evaluate_pairs(
        ann_path=os.path.join(aligned_root, "agedb_30_ann.txt"),
        img_root=os.path.join(aligned_root, "agedb_30_112x112"),
        name="AgeDB-30"
    )

    evaluate_pairs(
        ann_path=os.path.join(aligned_root, "calfw_ann.txt"),
        img_root=os.path.join(aligned_root, "calfw_112x112"),
        name="CALFW"
    )

    evaluate_pairs(
        ann_path=os.path.join(aligned_root, "cplfw_ann.txt"),
        img_root=os.path.join(aligned_root, "cplfw_112x112"),
        name="CPLFW"
    )

    evaluate_pairs(
        ann_path=os.path.join(aligned_root, "lfw_ann.txt"),
        img_root=os.path.join(aligned_root, "lfw_112x112"),
        name="LFW-112"
    )
