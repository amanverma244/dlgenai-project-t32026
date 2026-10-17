import numpy as np
import pandas as pd

def rle_decode(mask_rle: str, shape: tuple, index_offset: int = 1) -> np.ndarray:
    """
    Decodes column-major RLE string to a 2D binary mask.
    shape: (height, width)
    """
    if pd.isna(mask_rle) or mask_rle == '':
        return np.zeros(shape, dtype=np.uint8)
    
    s = mask_rle.split()
    starts, lengths = [np.asarray(x, dtype=int) for x in (s[0:][::2], s[1:][::2])]
    starts -= index_offset
    ends = starts + lengths
    
    img = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    for lo, hi in zip(starts, ends):
        img[lo:hi] = 1
        
    
    return img.reshape((shape[1], shape[0])).T

def rle_encode(mask: np.ndarray, index_offset: int = 1) -> str:
    """
    Encodes 2D binary mask to column-major RLE string.
    mask: (height, width)
    """
    pixels = mask.T.flatten()
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + index_offset
    runs[1::2] -= runs[::2]
    return ' '.join(str(x) for x in runs)