"""Your app.    Run: streamlit run app.py"""
import hmac
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import api
from model import CLASSES, Ensemble, load_model, predict

MODEL_FILE = Path("model.pt")
TEST_FOLDER = Path("data/test")
TEAM = "Hejer Ben Amri"
NOT_SURE_BELOW = 0.5        # below this probability the app says "not sure" instead of pretending
TRAINING_SIZE = 256         # training photos are 256 x 256 squares

# Which bin, for each material (common French sorting rules: check your town's own rules).
BINS = {
    "cardboard": ("📦", "Yellow bin (recycling)", "#e6b800", "Flatten boxes; greasy pizza boxes go in the general waste."),
    "glass": ("🍾", "Glass container (green bin)", "#2e7d32", "Bottles and jars only, without caps. No mirrors, no dishes."),
    "metal": ("🥫", "Yellow bin (recycling)", "#e6b800", "Cans, tins and aerosols: empty them, no need to wash."),
    "paper": ("📰", "Yellow bin (recycling)", "#e6b800", "Newspapers, envelopes, office paper. Keep it dry."),
    "plastic": ("🧴", "Yellow bin (recycling)", "#e6b800", "Bottles, pots and packaging: empty, caps can stay on."),
}

st.set_page_config(page_title="Smart Bin", page_icon="♻️")


@st.cache_resource(show_spinner="Loading the model")
def get_model(changed_at):          # reloaded only when model.pt changes
    return load_model(MODEL_FILE)


def like_training_photo(image):
    """Phone photos are often 4:3: crop the centre square and resize it to 256 x 256, like the training photos.
    Without this, the network would see the object squashed."""
    return ImageOps.fit(image, (TRAINING_SIZE, TRAINING_SIZE))


def show_bin(material, probability):
    icon, bin_name, colour, tip = BINS[material]
    st.markdown(
        f"<div style='border-left: 8px solid {colour}; padding: 0.6em 1em; border-radius: 6px; "
        f"background: rgba(128,128,128,0.08)'><h3 style='margin:0'>{icon} {material.capitalize()} "
        f"<small>({probability:.0%} sure)</small></h3><b>→ {bin_name}</b><br>{tip}</div>",
        unsafe_allow_html=True)


def try_page(model):
    # TO_DO 6: which bin, honest "not sure", photos prepared like the training photos.
    st.header("Which bin?")
    st.caption("Take a photo of one object, close up, on a plain background.")
    source = st.radio("Photo", ["Upload", "Camera"], horizontal=True)
    if source == "Upload":
        file = st.file_uploader("Choose a photo", type=["jpg", "jpeg", "png"])
    else:
        file = st.camera_input("Take a photo")
    if file is None:
        return
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")        # phone photos: put them upright
    image = like_training_photo(image)
    probabilities = predict(model, [image])[0].tolist()
    ranked = sorted(range(len(CLASSES)), key=lambda i: probabilities[i], reverse=True)
    best, second = ranked[0], ranked[1]
    left, right = st.columns([2, 3])
    left.image(image, caption="What the model sees")
    with right:
        if probabilities[best] >= NOT_SURE_BELOW:
            show_bin(CLASSES[best], probabilities[best])
        else:
            st.warning(f"Not sure: **{CLASSES[best]}** ({probabilities[best]:.0%}) or "
                       f"**{CLASSES[second]}** ({probabilities[second]:.0%})? Try a closer photo, in good light.")
            if BINS[CLASSES[best]][1] == BINS[CLASSES[second]][1]:
                st.info(f"Good news: both go in the same place: {BINS[CLASSES[best]][1]}.")
        chart = pd.Series(probabilities, index=CLASSES).sort_values()
        st.bar_chart(chart, horizontal=True)


EXPERIMENTS = [     # what we changed | validation accuracy (100 photos) | leaderboard | what we think
    ("MobileNet-v3-small, only a new last layer learns, 5 epochs", "65%", "62.8%", "First baseline."),
    ("+ data augmentation, 15 epochs", "64%", "", "A frozen network cannot use it: no gain."),
    ("15 epochs, no augmentation", "69%", "", "Longer training helps a little; still limited."),
    ("MobileNet, last 4 blocks also learn", "65%", "", "Overfitting: training loss 0.24, validation stuck."),
    ("EfficientNet-B0, frozen", "67% (76% in 5-fold CV)", "", "Best ImageNet features of the 3 models."),
    ("EfficientNet-B0, all layers fine-tuned + augmentation, label smoothing, dropout, cosine LR",
     "77%", "73.0%", "Big jump: the features adapt to waste photos."),
    ("Same, only the last 3 blocks fine-tuned", "75%", "", "Close: fine-tuning everything is a bit better."),
    ("Mirror-image test-time augmentation", "73%", "", "Did not help: switched off."),
    ("Same settings, trained on all 500 photos (no validation left)", "-", "76.4%",
     "+3.4 points: 25% more training photos help."),
]

IDEAS = """
- **Pick the backbone with a less noisy test.** 100 validation photos move by about ±4 points by luck.
  We extracted the frozen features of all 500 photos for each allowed network and scored them with
  5-fold cross-validation: EfficientNet-B0 76%, MobileNet 70%, ResNet-18 68%. So we kept EfficientNet-B0.
- **Fine-tune everything, but slowly.** The new last layer learns at 1e-3, the pretrained layers 10 times
  slower (1e-4): they adapt to waste photos without forgetting what ImageNet taught them.
- **Fight overfitting (400 photos, 4 million weights):** random crops, flips, rotations and light changes;
  label smoothing 0.1 (never 100% sure); dropout 0.2; weight decay.
- **Cosine learning rate:** big steps first, finer and finer steps at the end.
- **Final training on all 500 photos**, once the settings were chosen on the 400/100 split: 25% more data.
- **Ensemble:** several networks vote by averaging their probabilities; their mistakes are partly different.
- **In the app:** phone photos are cropped to a centred square like the training photos (no squashed
  objects); the app says "not sure" below 50% and shows the two candidates; it tells you which bin.
"""


def describe(model):
    if isinstance(model, Ensemble):
        names = ", ".join(type(member).__name__ for member in model.members)
        return f"an ensemble of {len(model.members)} networks ({names})"
    return f"one {type(model).__name__} network"


def about_page(model):
    st.header("How we built it")
    # TO_DO 7: who we are, which model, what we tried and what it changed.
    st.write(f"**Team:** {TEAM}")
    st.write("Smart Bin looks at a photo of waste and tells which of 5 materials it is made of "
             "(cardboard, glass, metal, paper, plastic) and which bin it goes in. "
             "It was trained on only 100 photos per material, by transfer learning from ImageNet.")
    if model is not None:
        st.write(f"**Model in use:** {describe(model)}.")
    st.subheader("Our ideas")
    st.markdown(IDEAS)
    st.subheader("What we tried")
    st.dataframe(pd.DataFrame(EXPERIMENTS, columns=["What we changed", "Validation", "Leaderboard",
                                                    "What we think"]), hide_index=True)
    st.caption("Validation = 100 photos kept apart from training, so a difference of 2-4 points can be luck.")


# ------------------------------------------------------------------ submission page: complete, nothing to change
def predict_test_set(model):
    files = sorted(TEST_FOLDER.glob("*.jpg"))
    names, bar = [], st.progress(0.0, "Looking at the test images")
    for i in range(0, len(files), 32):
        images = [Image.open(f).convert("RGB") for f in files[i:i + 32]]
        names += [CLASSES[k] for k in predict(model, images).argmax(dim=1).tolist()]
        bar.progress(len(names) / len(files), f"{len(names)} of {len(files)} images")
    bar.empty()
    return pd.DataFrame({"id": [f.stem for f in files], "prediction": names})


def show_error(e):
    st.error("\n\n".join([str(e), *[f"- {d}" for d in e.details]]))


def submit_page(model, version):
    st.header("Send our predictions")
    pin = api.get_secret("APP_PIN")
    if not pin:
        st.warning("Choose an APP_PIN in your .env file (or in the Secrets box online): it keeps visitors off this page.")
        return
    if not st.session_state.get("unlocked"):
        with st.form("pin"):
            typed = st.text_input("Team PIN", type="password")
            if st.form_submit_button("Enter"):
                if hmac.compare_digest(typed.encode(), pin.encode()):
                    st.session_state.unlocked = True
                    st.rerun()
                time.sleep(1)
                st.error("Wrong PIN.")
        return

    if st.button("Check our token"):
        try:
            team = api.check_team()
            st.success(f"Hello {team['team']}. Submissions are {'open' if team['phase'] == 'open' else 'closed'}, "
                       f"{team['attempts_left']} attempts left.")
        except api.ApiError as e:
            show_error(e)

    if model is None:
        return
    if st.button("1. Predict the test images"):
        st.session_state.table, st.session_state.table_version = predict_test_set(model), version
    table = st.session_state.get("table")
    if table is None:
        return
    if st.session_state.table_version != version:
        st.warning("Your model has changed: predict the test images again.")
        return
    csv_text = table.to_csv(index=False)
    st.write("Images per class:", table["prediction"].value_counts().reindex(CLASSES, fill_value=0).to_frame("images").T)
    st.download_button("Download the CSV", csv_text, "submission.csv", "text/csv")

    already_sent = st.session_state.get("sent") == csv_text
    if st.button("2. Send to the leaderboard (uses 1 attempt)", type="primary", disabled=already_sent):
        try:
            with st.spinner("Sending"):
                st.session_state.result = api.submit(csv_text)
            st.session_state.sent = csv_text
            st.rerun()
        except api.ApiError as e:
            show_error(e)
    if already_sent:
        r = st.session_state.result
        st.success(r["message"])
        for column, name, value in zip(st.columns(4), ["Score", "Best score", "Rank", "Attempts left"],
                                       [f"{r['score']:.1%}", f"{r['best_score']:.1%}", r["rank"], r["attempts_left"]]):
            column.metric(name, value)


# ------------------------------------------------------------------ the app
st.title("Smart Bin")
model, version = None, None
if MODEL_FILE.exists():
    version = MODEL_FILE.stat().st_mtime
    model = get_model(version)
else:
    st.info("No model yet. Complete the TO_DOs, then run: python train.py")

try_tab, about_tab, submit_tab = st.tabs(["Try it", "About", "Submit"])
with try_tab:
    if model is not None:
        try_page(model)
with about_tab:
    about_page(model)
with submit_tab:
    submit_page(model, version)
