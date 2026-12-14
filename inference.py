from pathlib import Path
import numpy as np
import torch
from PIL import Image
from models import UNet, ResidualUNet
from functools import lru_cache

MODELS = {'U-Net · BCE': (UNet,'best_unet_bce.pth'), 'U-Net · BCE + Dice': (UNet,'best_unet_bce_dice.pth'), 'Residual U-Net · BCE': (ResidualUNet,'best_resunet_bce.pth'), 'Residual U-Net · BCE + Dice': (ResidualUNet,'best_resunet_bce_dice.pth')}
WEIGHTS = Path(__file__).parent / 'weights'
@lru_cache(maxsize=4)
def load_model(name):
    cls, filename = MODELS[name]
    model = cls()
    model.load_state_dict(torch.load(WEIGHTS / filename, map_location='cpu', weights_only=True))
    return model.eval()

def predict(image, name):
    arr = np.asarray(image.convert('RGB').resize((256,256), Image.Resampling.BILINEAR), dtype=np.float32)/255
    x = torch.from_numpy(arr).permute(2,0,1).unsqueeze(0)
    with torch.inference_mode():
        return torch.sigmoid(load_model(name)(x))[0,0].numpy()

def render(image, prob, threshold, opacity):
    mask = Image.fromarray((prob > threshold).astype('uint8')*255).resize(image.size, Image.Resampling.NEAREST)
    arr = np.array(image.convert('RGB')); selected = np.asarray(mask)>0
    arr[selected] = (arr[selected]*(1-opacity)+np.array([94,234,190])*opacity).astype('uint8')
    return mask, Image.fromarray(arr)
