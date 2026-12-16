"""The model: which network, how images enter it, how it is saved."""
import torch
import torchvision
from torch import nn
from torchvision import transforms as T

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic"]       # keep this order
MODELS = ["mobilenet_v3_small", "resnet18", "efficientnet_b0"]      # the only three allowed
IMAGE_SIZE = 224
TTA = False     # test-time augmentation: average the prediction of each photo and of its mirror image
                # (tried with the fine-tuned EfficientNet: 73% instead of 77% on validation, so off)

# What every image goes through before entering the network (validation, test, app).
eval_transform = T.Compose([
    T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def backbone_blocks(model, name):
    """The pretrained blocks of the network, from the first to the last."""
    if name == "resnet18":
        return [model.layer1, model.layer2, model.layer3, model.layer4]
    return list(model.features)         # mobilenet_v3_small: 13 blocks, efficientnet_b0: 9 blocks


def get_head(model, name):
    """The last part of the network: the one that gives the 5 outputs."""
    return model.fc if name == "resnet18" else model.classifier[-1]


def make_head(in_features, hidden=0, dropout=0.0):
    """[Linear -> ReLU] (if hidden > 0) -> [Dropout] (if dropout > 0) -> Linear with 5 outputs."""
    layers = []
    if hidden > 0:
        layers += [nn.Linear(in_features, hidden), nn.ReLU()]
        in_features = hidden
    if dropout > 0:
        layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(in_features, len(CLASSES)))
    return nn.Sequential(*layers)


def build_model(name, pretrained=True, unfreeze_last=0, dropout=0.0, hidden=0):
    """Return the network `name` with 5 outputs, one per class.

    unfreeze_last: how many of the last pretrained blocks also learn (0 = only the new head learns).
    dropout:       share of the features switched off at random during training (0 = no dropout).
    hidden:        size of an extra hidden layer in the head (0 = no extra layer).
    """
    if name not in MODELS:
        raise ValueError(f"Choose one of {MODELS}")
    model = torchvision.models.get_model(name, weights="DEFAULT" if pretrained else None)
    blocks = backbone_blocks(model, name)
    if not 0 <= unfreeze_last <= len(blocks):
        raise ValueError(f"{name} has {len(blocks)} blocks: unfreeze_last must be between 0 and {len(blocks)}")

    # TO_DO 1 b) Freeze everything: the pretrained layers keep what they learned on ImageNet...
    for param in model.parameters():
        param.requires_grad = False
    # ...then let the last `unfreeze_last` blocks learn again (and what sits between them and the head).
    if unfreeze_last > 0:
        to_unfreeze = blocks[-unfreeze_last:] + ([] if name == "resnet18" else [model.classifier])
        for block in to_unfreeze:
            for param in block.parameters():
                param.requires_grad = True

    # TO_DO 1 a) New head, created AFTER freezing, so it always learns.
    head = make_head(get_head(model, name).in_features, hidden, dropout)
    if name == "resnet18":
        model.fc = head
    else:
        model.classifier[-1] = head
    return model


@torch.no_grad()
def predict(model, images):
    """images: list of PIL images. Return a tensor (number of images, 5) of probabilities."""
    model.eval()

    # TO_DO 2: images -> probabilities.
    #   a) Apply eval_transform to each image and stack the results into one batch.
    #   b) Give the batch to the model, then turn its outputs into probabilities that sum to 1 for each image.

    # a) each PIL image -> tensor (3, 224, 224); stacked -> one batch (number of images, 3, 224, 224)
    batch = torch.stack([eval_transform(image) for image in images])
    # b) the model gives raw scores (logits); softmax turns each row into probabilities that sum to 1
    device = next(model.parameters()).device          # same device as the model (CPU in the app)
    batch = batch.to(device)
    probabilities = torch.softmax(model(batch), dim=1)
    if TTA:     # the mirror image is the same object: averaging both predictions makes them steadier
        mirrored = torch.flip(batch, dims=[3])        # dims: (image, colour, height, WIDTH)
        probabilities = (probabilities + torch.softmax(model(mirrored), dim=1)) / 2
    return probabilities.cpu()


def save_model(model, name, path="model.pt", **options):
    """Save the weights AND the build_model options: the app needs them to rebuild the same network."""
    torch.save({"name": name, "options": options, "weights": model.state_dict()}, path)


class Ensemble(nn.Module):
    """Several trained networks that vote: the average of their probabilities.
    Their mistakes are partly different, so together they make fewer: the ensemble generalizes better."""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, x):
        probabilities = torch.stack([torch.softmax(member(x), dim=1) for member in self.members]).mean(dim=0)
        return torch.log(probabilities)     # softmax(log p) = p: predict() and evaluate() work unchanged


def rebuild(saved):
    """One saved network (name, options, weights) -> the network, ready to predict."""
    model = build_model(saved["name"], pretrained=False, **saved.get("options", {}))
    model.load_state_dict(saved["weights"])
    return model.eval()


def save_ensemble(paths, path="model.pt"):
    """Put several model files made by train.py into one file. Run: python ensemble.py"""
    members = [torch.load(p, map_location="cpu") for p in paths]
    torch.save({"members": members}, path)


def load_model(path="model.pt"):
    saved = torch.load(path, map_location="cpu")
    if "members" in saved:
        return Ensemble([rebuild(member) for member in saved["members"]]).eval()
    return rebuild(saved)
