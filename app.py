from pathlib import Path
import streamlit as st
import torch
from torchvision import transforms
from PIL import Image
from model import CNN
from train import MEAN, STD

OUT=Path(__file__).resolve().parent/'outputs'
CLASSES=['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']
st.title('CNN Image Classifier')
if not (OUT/'cnn_model.pt').exists():
    st.warning('Train the model first: python train.py'); st.stop()
@st.cache_resource
def load_model():
    model=CNN(); model.load_state_dict(torch.load(OUT/'cnn_model.pt',map_location='cpu',weights_only=True)); return model.eval()
file=st.file_uploader('Upload an image',type=['png','jpg','jpeg'])
if file:
    img=Image.open(file).convert('RGB'); st.image(img,width=300)
    x=transforms.Compose([transforms.Resize((32,32)),transforms.ToTensor(),transforms.Normalize(MEAN,STD)])(img).unsqueeze(0)
    with torch.inference_mode(): probs=load_model()(x).softmax(1)[0]
    i=int(probs.argmax()); st.success(f'Prediction: {CLASSES[i]} ({probs[i]:.1%})'); st.bar_chart({c:float(p) for c,p in zip(CLASSES,probs)})
for name in ['loss.png','accuracy.png','confusion_matrix.png']:
    if (OUT/name).exists(): st.image(str(OUT/name))
if (OUT/'classification_report.txt').exists(): st.code((OUT/'classification_report.txt').read_text())
