from utils import compute_rectangle_sum

class HaarFeature:
    def __init__(self, feature_type: str, x: int, y: int, width: int, height: int):
        # feature_type: 'two_rect_hor' (horizontal), 'three_rect_vect' (vertical)
        self.feature_type = feature_type
        self.x = x
        self.y = y
        self.width = width
        self.height = height

    def compute_value(self, integral_image, window_offset_x, window_offset_y):
        global_x = self.x + window_offset_x
        global_y = self.y + window_offset_y

        if self.feature_type == "two_rect_hor":
            # Motif: | Blanc (gauche) | Noir (droite) |
            w_half = self.width // 2
            
            somme_blanche = compute_rectangle_sum(integral_image, global_x, global_y, w_half, self.height)

            somme_noire = compute_rectangle_sum(integral_image, global_x + w_half, global_y, w_half, self.height)
            
            return somme_blanche - somme_noire

        elif self.feature_type == "three_rect_vect":
            # Motif (vertical): 
            # - Blanc (haut)
            # - Noir (milieu)
            # - Blanc (bas)
            h_third = self.height // 3
            
            somme_blanc_haut = compute_rectangle_sum(integral_image, global_x, global_y, self.width, h_third)
            somme_noir_milieu = compute_rectangle_sum(integral_image, global_x, global_y + h_third, self.width, h_third)
            somme_blanc_bas = compute_rectangle_sum(integral_image, global_x, global_y + 2 * h_third, self.width, h_third)
            
            return (somme_blanc_haut + somme_blanc_bas) - somme_noir_milieu
            
        else:
            raise ValueError(f"Type de caractéristique inconnu: {self.feature_type}")