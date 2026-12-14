# CNN Image Classification — CIFAR-10

A PyTorch CNN trained from scratch on CIFAR-10 (10 classes). Three convolution/ReLU/max-pooling blocks, batch normalization, dropout and AdamW. Random crop, flip and rotation are applied only to training images. A seeded split uses 45,000 training and 5,000 validation images; the official 10,000 test images are held out. Early stopping monitors validation loss with patience 5 and never stops before epoch 10. Best validation weights are restored before test evaluation.

## Windows / VS Code setup
Extract the ZIP, open the inner CNN_Image_Classification folder in VS Code, and open a PowerShell terminal.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
```

Internet is required for installation and first dataset download. Python 3.13 is supported by recent compatible PyTorch releases; Python 3.12 is an alternative. Training defaults to 25 epochs with early stopping; use `train.py --epochs 10` for a shorter run. CPU training may take a long time; CUDA is selected automatically if available.

After training:
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Outputs
The outputs folder is generated during training: cnn_model.pt, classification_report.txt (precision, recall, F1 and accuracy), confusion_matrix.png, loss.png and accuracy.png. No pretrained weights or fabricated results are included. The classifier only predicts CIFAR-10 classes; arbitrary uploaded images may be out of distribution.

## Dataset
https://www.cs.toronto.edu/~kriz/cifar.html
