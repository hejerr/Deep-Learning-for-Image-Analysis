"""Combine several models trained with train.py into one model.pt that averages their predictions.

    1. Train each member with train.py (change its settings), and rename each model.pt, for example:
         mv model.pt member_efficientnet.pt
    2. Run:  python ensemble.py member_efficientnet.pt member_resnet.pt
       -> model.pt now holds all the members. The app and the Submit page use it as one model.
"""
import sys

from model import load_model, save_ensemble

if __name__ == "__main__":
    paths = sys.argv[1:]
    if len(paths) < 2:
        sys.exit("Give at least two model files: python ensemble.py a.pt b.pt")
    save_ensemble(paths, "model.pt")
    model = load_model("model.pt")
    print(f"model.pt: an ensemble of {len(model.members)} models ({', '.join(paths)})")
