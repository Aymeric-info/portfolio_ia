import numpy as np

def compute_integral_image(image: np.ndarray):
    return np.cumsum(np.cumsum(image, axis=0), axis=1)

def compute_rectangle_sum(integral_image: np.ndarray, x: int, y: int, w: int, h: int):
    D = integral_image[..., y + h - 1, x + w - 1]
    
    A = integral_image[..., y - 1, x - 1] if (y > 0 and x > 0) else 0
    B = integral_image[..., y - 1, x + w - 1] if y > 0 else 0
    C = integral_image[..., y + h - 1, x - 1] if x > 0 else 0
    
    return D + A - B - C