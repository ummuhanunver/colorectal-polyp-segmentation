import numpy as np
from PIL import Image

def evaluate(mask, reference):
    if mask.size != reference.size:
        raise ValueError('Reference mask must have the same dimensions as the original image.')
    p = np.asarray(mask.convert('L')) > 127
    r = np.asarray(reference.convert('L')) > 127
    tp = int(np.sum(p & r)); fp = int(np.sum(p & ~r)); fn = int(np.sum(~p & r))
    dice = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.0
    iou = tp/(tp+fp+fn) if tp+fp+fn else 1.0
    error = np.zeros((*p.shape,3), dtype=np.uint8)
    error[p & r] = [94,234,190]
    error[p & ~r] = [255,110,110]
    error[~p & r] = [100,160,255]
    return dice, iou, Image.fromarray(error)

def wipe(original, overlay, percent):
    out = original.copy(); x = round(out.width*percent/100)
    out.paste(overlay.crop((0,0,x,out.height)),(0,0))
    return out


def failure_metrics(mask, reference):
    from PIL import ImageFilter
    p=np.asarray(mask.convert('L'))>127
    r=np.asarray(reference.convert('L'))>127
    binary=Image.fromarray(r.astype('uint8')*255)
    band=(np.asarray(binary.filter(ImageFilter.MaxFilter(7)))>0) & ~(np.asarray(binary.filter(ImageFilter.MinFilter(7)))>0)
    return {'coverage':float(r.mean()),'boundary_error':float((p!=r)[band].mean()) if band.any() else None}
