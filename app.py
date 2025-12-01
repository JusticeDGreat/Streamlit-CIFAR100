# app.py
import streamlit as st
from PIL import Image
import io
import torch
import torchvision.transforms as T
import torchvision.models as models
import torch.nn.functional as F

st.set_page_config(page_title="CIFAR-100 Classifier", layout="centered")
st.title("CIFAR-100 Image Classifier")

@st.cache_resource
def load_model(model_path="model_weights.pth", device="cpu"):
    # Example: load a ResNet-50 trained for CIFAR-100
    model = models.resnet50(num_classes=100)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model

# Put your model filename here (or a URL-handling function)
MODEL_PATH = "model_weights.pth"

st.write("Upload an image and the model will predict which CIFAR-100 class it is.")

uploaded = st.file_uploader("Choose an image...", type=["jpg","jpeg","png"])
if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)
    # Preprocess for CIFAR-like model: resize and normalize
    transform = T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
       T.RandomResizedCrop(224),
        T.RandomHorizontalFlip(),
      T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        T.RandomRotation(degrees=15),
            T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229,0.224,0.225])
    ])
    x = transform(image).unsqueeze(0)

    model = load_model(MODEL_PATH)
    with st.spinner("Predicting..."):
        with torch.no_grad():
            logits = model(x)
            probs = F.softmax(logits, dim=1).squeeze(0)
            top_prob, top_idx = probs.topk(1)

    # CIFAR-100 label names (short list example). For full, load your mapping.
    classList = ['apple', 'aquarium_fish', 'baby', 'bear', 'beaver', 'bed', 'bee',
      'beetle', 'bicycle', 'bottle', 'bowl', 'boy', 'bridge', 'bus', 'butterfly',
 'camel', 'can', 'castle', 'caterpillar', 'cattle', 'chair', 'chimpanzee', 'clock', 
 'cloud', 'cockroach', 'couch', 'crab', 'crocodile', 'cup', 'dinosaur', 'dolphin', 
 'elephant', 'flatfish', 'forest', 'fox', 'girl', 'hamster', 'house', 
 'kangaroo', 'keyboard', 'lamp', 'lawn_mower', 'leopard', 'lion', 'lizard', 'lobster',
   'man', 'maple_tree', 'motorcycle', 'mountain', 'mouse', 'mushroom', 'oak_tree', 
   'orange', 'orchid', 'otter', 'palm_tree', 'pear', 'pickup_truck', 'pine_tree', 
   'plain', 'plate', 'poppy', 'porcupine', 'possum', 'rabbit', 'raccoon', 'ray',
     'road', 'rocket', 'rose', 'sea', 'seal', 'shark', 'shrew', 'skunk', 'skyscraper',
'snail', 'snake', 'spider', 'squirrel', 'streetcar', 'sunflower', 'sweet_pepper', 
'table', 'tank', 'telephone', 'television', 'tiger', 'tractor', 'train', 'trout', 
'tulip', 'turtle', 'wardrobe', 'whale', 'willow_tree', 'wolf', 'woman', 'worm']

    cifar100_labels = [f"{i}" for i in (classList)]  # REPLACE with real names if you have them

    st.markdown("### Top predictions")
    for p, idx in zip(top_prob.tolist(), top_idx.tolist()):
        st.write(f"{cifar100_labels[idx]} — {p:.3f}")
