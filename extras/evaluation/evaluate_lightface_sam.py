import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
from tqdm import tqdm
import math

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
    def __init__(self, in_features, num_classes, s=30.0, m=0.15):
        super().__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.randn(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x, labels=None):
        W = F.normalize(self.weight, p=2, dim=1)
        cosine = F.linear(x, W)

        if labels is None:
            return cosine * self.s
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1,1), 1.0)
        logits = cosine - one_hot * self.m
        return logits * self.s


class LightFaceSAM(nn.Module):
    def __init__(self, num_classes=5749, bottleneck=256, emb_dim=1024):
        super().__init__()
        import torchvision.models as models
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


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

model_path = "best_lightface_sam_tqdm.pth"

model = LightFaceSAM(num_classes=5749).to(device)
state = torch.load(model_path, map_location=device)
model.load_state_dict(state, strict=False)
model.eval()

print(f"Loaded checkpoint: {model_path}")


transform = transforms.Compose([
    transforms.Resize((112,112)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])


def load_image(path):
    img = Image.open(path).convert("RGB")
    return transform(img).unsqueeze(0).to(device)


@torch.no_grad()
def get_embedding(path):
    img = load_image(path)
    emb = model(img, labels=None)
    return emb.cpu().numpy()[0]


def cosine_sim(a, b):
    return np.dot(a, b)


def evaluate_pairs(ann_path, root_path, name):
    print(f"\nEvaluating {name} from: {ann_path}")

    pairs = []
    with open(ann_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 3:
                continue
            label = int(parts[0])
            img1 = os.path.join(root_path, parts[1])
            img2 = os.path.join(root_path, parts[2])
            pairs.append((label, img1, img2))

    print(f"Total pairs: {len(pairs)}")

    embeddings = {}
    scores = []
    labels = []

    for label, p1, p2 in tqdm(pairs, desc="Pairs"):
        if p1 not in embeddings:
            embeddings[p1] = get_embedding(p1)
        if p2 not in embeddings:
            embeddings[p2] = get_embedding(p2)

        sim = cosine_sim(embeddings[p1], embeddings[p2])
        scores.append(sim)
        labels.append(label)

    scores = np.array(scores)
    labels = np.array(labels)

    best_acc = 0
    best_th = 0

    for th in np.linspace(-1, 1, 400):
        preds = (scores > th).astype(int)
        acc = (preds == labels).mean()
        if acc > best_acc:
            best_acc = acc
            best_th = th

    print(f"Best accuracy on {name}: {best_acc*100:.2f}% at threshold {best_th:.4f}")


root = "F:/face_recognition_project/test/aligned_test_pack"

evaluate_pairs(
    ann_path=os.path.join(root, "agedb_30_ann.txt"),
    root_path=os.path.join(root, "agedb_30_112x112"),
    name="AgeDB-30"
)

evaluate_pairs(
    ann_path=os.path.join(root, "calfw_ann.txt"),
    root_path=os.path.join(root, "calfw_112x112"),
    name="CALFW"
)

evaluate_pairs(
    ann_path=os.path.join(root, "cplfw_ann.txt"),
    root_path=os.path.join(root, "cplfw_112x112"),
    name="CPLFW"
)

evaluate_pairs(
    ann_path=os.path.join(root, "lfw_ann.txt"),
    root_path=os.path.join(root, "lfw_112x112"),
    name="LFW 112x112"
)
