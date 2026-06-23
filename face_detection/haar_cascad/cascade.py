from utils import compute_integral_image
import cv2

class CascadeDetector:
    def __init__(self):
        self.stages = []    # adaboost stages (growing Haar features)
        self.window_shape = (24, 24)
        
    def add_stage(self, stage):
        self.stages.append(stage)
    
    def detect_faces(self, frame, scale_factor=1.2, step_size=2):
        faces_detected = []
        
        current_frame = frame 
        
        h, w = current_frame.shape
        scale = 1.0

        while h >= self.window_shape[0] and w >= self.window_shape[1]:
            
            integral_img = compute_integral_image(current_frame)
            
            for y in range(0, h - self.window_shape[0] + 1, step_size):
                for x in range(0, w - self.window_shape[1] + 1, step_size):
                    verif = True
                    for adaboost_stage in self.stages:
                        is_face = adaboost_stage.predict(integral_img, x, y)
                        if not is_face:
                            verif = False
                            break

                    if verif:
                        faces_detected.append((
                            int(x * scale),
                            int(y * scale),
                            int(self.window_shape[0] * scale),
                            int(self.window_shape[1] * scale)
                        ))
            
            h = int(h / scale_factor)
            w = int(w / scale_factor)
            scale *= scale_factor

            current_frame = cv2.resize(current_frame, (w, h), interpolation=cv2.INTER_AREA)
        
        # proposed by AI to clean faces_detected
        faces_detected_nettoyees, weights = cv2.groupRectangles(
            rectList=list(faces_detected), 
            groupThreshold=1, 
            eps=0.2
        )

        return [tuple(box) for box in faces_detected_nettoyees]