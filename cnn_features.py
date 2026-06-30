"""
cnn_features.py
---------------
Uses a frozen, pre-trained MobileNetV3-Small to extract a 576-dimensional 
feature vector from an image. 

CRITICAL FIX: We apply a native-resolution CenterCrop. Default ImageNet 
transforms downscale the image to 256x256, which acts as a low-pass filter 
and destroys the fine subpixel/moiré patterns we are trying to detect.
"""

import torch
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from torchvision import transforms
from PIL import Image
import numpy as np

class CNNFeatureExtractor:
    def __init__(self):
        self.device = torch.device("cpu")
        
        self.weights = MobileNet_V3_Small_Weights.DEFAULT
        self.model = mobilenet_v3_small(weights=self.weights).to(self.device)
        self.model.classifier = torch.nn.Identity()
        self.model.eval()
        
        # THE FIX: Native resolution crop. NO resizing!
        self.preprocess = transforms.Compose([
            transforms.CenterCrop(224), # Grabs 224x224 raw pixels from the center
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                 std=[0.229, 0.224, 0.225]),
        ])

    def extract(self, image_path: str) -> np.ndarray:
        img = Image.open(image_path).convert("RGB")
        batch = self.preprocess(img).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            features = self.model(batch)
            
        return features.squeeze().numpy()

_extractor = None

def extract_cnn_features(image_path: str) -> np.ndarray:
    global _extractor
    if _extractor is None:
        _extractor = CNNFeatureExtractor()
    return _extractor.extract(image_path)