import os
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import numpy as np
import torch.nn.functional as F


PROJECT_ROOT = r'F:/face_recognition_project'
CHECKPOINT_PATH = os.path.join(PROJECT_ROOT, 'best_face_recognition_model_attention.pth')
ALIGNED_ROOT = os.path.join(PROJECT_ROOT, 'test', 'aligned_test_pack')

DATASETS = {
    "agedb_30": {
        "ann": "agedb_30_ann.txt",
        "subdir": "agedb_30_112x112",
    },
    "calfw": {
        "ann": "calfw_ann.txt",
        "subdir": "calfw_112x112",
    },
    "cplfw": {
        "ann": "cplfw_ann.txt",
        "subdir": "cplfw_112x112",
    },
    "lfw_112": {
        "ann": "lfw_ann.txt",
        "subdir": "lfw_112x112",
    },
}

class SEBlock(nn.Module):
    def __init__(self, channels=1280, reduction=16):
        super(SEBlock, self).__init__()
        hidden = channels // reduction
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x):
        w = self.fc1(x)
        w = F.relu(w, inplace=True)
        w = self.fc2(w)
        w = torch.sigmoid(w)
        return x * w

class FaceRecognitionModelWithAttention(nn.Module):
    def __init__(self, num_classes=5749):
        super(FaceRecognitionModelWithAttention, self).__init__()
        self.backbone = models.mobilenet_v2(weights=None)
        self.backbone.classifier[1] = nn.Identity()

        self.attention = SEBlock(channels=1280, reduction=16)

        self.embedding_layer = nn.Linear(1280, 1024)
        self.classifier = nn.Linear(1024, num_classes)

    def forward(self, x):
        features = self.backbone(x)
        features = self.attention(features)
        embeddings = self.embedding_layer(features)
        return embeddings


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

model = FaceRecognitionModelWithAttention(num_classes=5749).to(device)
state_dict = torch.load(CHECKPOINT_PATH, map_location=device)
model.load_state_dict(state_dict)
model.eval()
print("Loaded checkpoint:", CHECKPOINT_PATH)


transform = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

@torch.no_grad()
def get_embedding(img_path):
    img = Image.open(img_path).convert('RGB')
    x = transform(img).unsqueeze(0).to(device)
    emb = model(x)
    emb = nn.functional.normalize(emb, p=2, dim=1)
    return emb.cpu().squeeze(0).numpy()

def evaluate_pairs(dataset_name, ann_path, img_subdir):
    """
    ann line format (your case):
        label path1 path2
    e.g.:
        1 agedb_30_112x112/0.bmp agedb_30_112x112/1.bmp
    """
    print(f"\nEvaluating {dataset_name} from: {ann_path}")

    if not os.path.isfile(ann_path):
        print("Annotation file not found:", ann_path)
        return None, None

    img_root = os.path.join(ALIGNED_ROOT, img_subdir)
    print(f"Image root: {img_root}")

    sims = []
    labels = []
    emb_cache = {}

    with open(ann_path, 'r') as f:
        lines = f.readlines()

    print("Total lines in ann file:", len(lines))

    valid_pair_count = 0

    for i, line in enumerate(lines):
        parts = line.strip().split()
        if len(parts) < 3:
            continue

        lab = parts[0]
        rel1 = parts[1]
        rel2 = parts[2]

        img1_path = os.path.join(ALIGNED_ROOT, rel1)
        img2_path = os.path.join(ALIGNED_ROOT, rel2)

        if not os.path.isfile(img1_path) or not os.path.isfile(img2_path):
            if i < 5:
                print("Missing pair example:")
                print("  line:", line.strip())
                print("  img1_path:", img1_path, "exists:", os.path.isfile(img1_path))
                print("  img2_path:", img2_path, "exists:", os.path.isfile(img2_path))
            continue

        key1 = os.path.relpath(img1_path, ALIGNED_ROOT)
        key2 = os.path.relpath(img2_path, ALIGNED_ROOT)

        if key1 not in emb_cache:
            emb_cache[key1] = get_embedding(img1_path)
        if key2 not in emb_cache:
            emb_cache[key2] = get_embedding(img2_path)

        e1 = emb_cache[key1]
        e2 = emb_cache[key2]

        sim = np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-8)

        sims.append(sim)
        labels.append(int(lab))
        valid_pair_count += 1

    print("Valid pairs found:", valid_pair_count)

    if valid_pair_count == 0:
        print("No valid pairs found.")
        return None, None

    sims = np.array(sims, dtype=np.float32)
    labels = np.array(labels, dtype=np.int32)

    thresholds = np.linspace(sims.min(), sims.max(), 200)
    best_acc = 0.0
    best_thr = 0.0

    for thr in thresholds:
        preds = (sims >= thr).astype(int)
        acc = (preds == labels).mean()
        if acc > best_acc:
            best_acc = acc
            best_thr = thr

    print(f"Best accuracy on {dataset_name}: {best_acc * 100:.2f}% at threshold {best_thr:.4f}")
    return best_acc, best_thr


if __name__ == "__main__":
    for name, cfg in DATASETS.items():
        ann_path = os.path.join(ALIGNED_ROOT, cfg["ann"])
        evaluate_pairs(name, ann_path, cfg["subdir"])
