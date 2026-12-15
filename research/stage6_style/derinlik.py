import numpy as np
from PIL import Image
def read_depth(stem):
    """3 bit-duzlemli derinlik (0,25 m adim, 9 bit) -> metre; arka plan (hic geometri yok) 128."""
    q = np.zeros((600, 960), 'i4')
    for b in (0, 3, 6):
        a = np.asarray(Image.open(f'{stem}_depth{b}.png').convert('RGB'))
        for c in range(3): q |= (a[..., c] > 127).astype('i4') << (b + c)
    return q * .25 + .125
