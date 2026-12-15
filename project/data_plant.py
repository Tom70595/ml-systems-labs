import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split, Subset

SELECTED_CLASSES = [
    "Tomato___healthy",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Bacterial_spot",
]

def get_plant_dataloaders(
    color_dir="data/plant/plantvillage dataset/color",
    img_size=64,
    batch_size=64,
    num_workers=2,
    max_per_class=1500,
    seed=42,
):
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    full_dataset = datasets.ImageFolder(color_dir, transform=transform)

    # Keep only selected classes
    selected_idx = {full_dataset.class_to_idx[c] for c in SELECTED_CLASSES if c in full_dataset.class_to_idx}
    class_to_new = {old: new for new, old in enumerate(sorted(selected_idx))}

    filtered_indices = []
    counts = {}
    for idx, (_, label) in enumerate(full_dataset.samples):
        if label in selected_idx:
            if counts.get(label, 0) < max_per_class:
                filtered_indices.append(idx)
                counts[label] = counts.get(label, 0) + 1

    # Remap labels to 0..3
    old_classes = sorted(selected_idx)
    class_names = [full_dataset.classes[i] for i in old_classes]

    subset = Subset(full_dataset, filtered_indices)

    # Build target remapper wrapper
    class RemappedSubset(torch.utils.data.Dataset):
        def __init__(self, base, indices, remap):
            self.base = base
            self.indices = indices
            self.remap = remap
        def __len__(self): return len(self.indices)
        def __getitem__(self, i):
            img, label = self.base[self.indices[i]]
            return img, self.remap[label]

    remapped = RemappedSubset(full_dataset, filtered_indices, class_to_new)

    n = len(remapped)
    n_val = int(n * 0.1)
    n_test = int(n * 0.1)
    n_train = n - n_val - n_test

    g = torch.Generator().manual_seed(seed)
    train_ds, val_ds, test_ds = random_split(remapped, [n_train, n_val, n_test], generator=g)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    print(f"Classes ({len(class_names)}): {class_names}")
    print(f"Sizes: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    return train_loader, val_loader, test_loader, class_names
