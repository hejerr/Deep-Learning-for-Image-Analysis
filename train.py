"""Train the model and keep its best version in model.pt.    Run: python train.py"""
import random
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms as T
from torchvision.datasets import ImageFolder

from model import CLASSES, IMAGE_SIZE, build_model, eval_transform, get_head, save_model

# Your settings: change them, and write down what each change gives.
MODEL = "efficientnet_b0"        # mobilenet_v3_small | resnet18 | efficientnet_b0
EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

# Settings that help the model generalize: do well on photos it has never seen, not only on the training ones.
UNFREEZE_LAST = 9           # how many of the last pretrained blocks also learn (0 = only the new head)
BACKBONE_LR_FACTOR = 0.1    # those blocks learn at LEARNING_RATE * this: slowly, so they keep what ImageNet taught them
DROPOUT = 0.2               # in the head, switch off this share of the features at random while training (e.g. 0.3)
HIDDEN = 0                  # size of an extra hidden layer in the head (0 = none)
WEIGHT_DECAY = 0.01         # pulls the weights towards 0: a simpler model overfits less (0.01 = AdamW default)
LABEL_SMOOTHING = 0.1       # e.g. 0.1: the model is taught not to be 100% sure of any training image
AUGMENT = True              # TO_DO 5: random changes to the training images (False = none, to compare)
STRONG_AUGMENT = False      # stronger changes: TrivialAugment (one random strong change per photo) + random erasing
COSINE_LR = True            # the learning rate glides down to 0 over the epochs: big steps first, fine steps at the end
SEED = 0                    # same seed = same model (rule 3); another seed = another, slightly different model
VAL_SHARE = 0            # 0 = FINAL training on all 500 images: no validation, the last epoch is saved

# TO_DO 5: data augmentation. With 100 images per class, this matters.
#   Every epoch, each training photo is shown with new random changes, so the model cannot memorize it.
#   Validation and test images are never changed (eval_transform).
augment_transform = T.Compose([
    T.RandomResizedCrop(IMAGE_SIZE, scale=(0.6, 1.0)),     # random zoom and position: objects are not always centered
    T.RandomHorizontalFlip(),                              # waste can lie in any direction...
    T.RandomVerticalFlip(),
    T.RandomRotation(15),                                  # ...and at any angle
    T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02),   # other lights and places; hue barely
                                                           # moves, because colour helps (brown cardboard, green glass)
    *eval_transform.transforms[-2:],                       # the same ToTensor and Normalize as eval_transform
])
strong_augment_transform = T.Compose([
    T.RandomResizedCrop(IMAGE_SIZE, scale=(0.5, 1.0)),
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),
    T.TrivialAugmentWide(),                                # one random change per photo: contrast, sharpness, shear...
    *eval_transform.transforms[-2:],
    T.RandomErasing(p=0.25),                               # hides a random patch: the model must use the whole object
])
train_transform = (strong_augment_transform if STRONG_AUGMENT else augment_transform) if AUGMENT else eval_transform


def make_loaders(val_share=None, seed=2):
    """Keep 20% of each class for validation: images the model never trains on.
    That is only 100 images: a difference of 2 or 3 points between two trainings may be luck.
    With val_share 0 there is no validation: the second loader is None."""
    val_share = VAL_SHARE if val_share is None else val_share
    train_set = ImageFolder("data/train", transform=train_transform)
    val_set = ImageFolder("data/train", transform=eval_transform)
    assert train_set.classes == CLASSES, "data/train must contain exactly the 5 class folders"
    rng, train_ids, val_ids = random.Random(seed), [], []
    for c in range(len(CLASSES)):
        ids = [i for i, y in enumerate(train_set.targets) if y == c]
        rng.shuffle(ids)
        n = int(len(ids) * val_share)
        val_ids += ids[:n]
        train_ids += ids[n:]
    return (DataLoader(Subset(train_set, train_ids), BATCH_SIZE, shuffle=True),
            DataLoader(Subset(val_set, val_ids), BATCH_SIZE) if val_ids else None)


def train_one_epoch(model, loader, optimizer, loss_fn):
    """One pass over the training images. Return the average loss."""
    model.train()
    total = 0.0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        # TO_DO 3: one training step.
        #   Reset the gradients, compute the outputs and the loss, backpropagate, update the weights.
        optimizer.zero_grad()               # 1. forget the gradients of the previous batch
        outputs = model(images)             # 2. forward pass: raw scores (batch, 5)
        loss = loss_fn(outputs, labels)     # 3. how wrong are we? (cross-entropy)
        loss.backward()                     # 4. backpropagation: gradient of the loss for every trainable weight
        optimizer.step()                    # 5. move each trainable weight a little against its gradient

        total += loss.item() * len(images)
    return total / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader):
    """Return the accuracy on the loader, between 0 and 1."""
    model.eval()
    correct = 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        # TO_DO 4: add to `correct` the number of images whose highest output is the right class.
        predicted = model(images).argmax(dim=1)             # index of the highest score, per image
        correct += (predicted == labels).sum().item()       # True counts as 1, False as 0

    return correct / len(loader.dataset)


def make_optimizer(model):
    """The new head learns at LEARNING_RATE, the unfrozen pretrained blocks at LEARNING_RATE * BACKBONE_LR_FACTOR."""
    head = list(get_head(model, MODEL).parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    groups = [{"params": head, "lr": LEARNING_RATE}]
    if backbone:
        groups.append({"params": backbone, "lr": LEARNING_RATE * BACKBONE_LR_FACTOR})
    return torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)


def main():
    torch.manual_seed(SEED)
    options = {"unfreeze_last": UNFREEZE_LAST, "dropout": DROPOUT, "hidden": HIDDEN}
    train_loader, val_loader = make_loaders()
    model = build_model(MODEL, **options).to(DEVICE)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"{MODEL} on {DEVICE}: {sum(p.numel() for p in trainable):,} parameters to train  {options}")
    optimizer = make_optimizer(model)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS) if COSINE_LR else None
    loss_fn = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    best = -1.0
    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        loss = train_one_epoch(model, train_loader, optimizer, loss_fn)
        if scheduler:
            scheduler.step()
        if val_loader is None:          # final training on all images: nothing to compare, keep the last epoch
            print(f"epoch {epoch}/{EPOCHS}  loss {loss:.3f}  ({time.time() - start:.0f} s)")
            continue
        accuracy = evaluate(model, val_loader)
        kept = ""
        if accuracy > best:
            best, kept = accuracy, "  <- saved"
            save_model(model, MODEL, **options)
        print(f"epoch {epoch}/{EPOCHS}  loss {loss:.3f}  validation accuracy {accuracy:.1%}  ({time.time() - start:.0f} s){kept}")
    if val_loader is None:
        save_model(model, MODEL, **options)
        print("Trained on all images, last epoch saved in model.pt. Now try it: streamlit run app.py")
    else:
        print(f"Best validation accuracy: {best:.1%}. Now try it: streamlit run app.py")
    return model


if __name__ == "__main__":
    main()
