import numpy as np

class AdaBoostStage:
    def __init__(self, iterations):
        self.iterations = iterations    # number of classifier
        self.classifiers = []
        self.stage_threshold = 0 
        
    def train(self, weak_classifiers:list, integral_images, labels):

        n = integral_images.shape[0]
        weights = np.ones((n))/n

        for wc in weak_classifiers:
            wc.compute_feature_values(integral_images)
        
        for t in range(self.iterations):
            best_error = float('inf')
            best_classifier = None
            best_predictions = None

            for wc in weak_classifiers:
                error, predictions = wc.train(labels, weights)
                if error < best_error:
                    best_error = error
                    best_classifier = wc
                    best_predictions = predictions

            alpha = 0.5 * np.log((1 - best_error) / (best_error + 1e-10))
            best_classifier.alpha = alpha

            weights = weights * np.exp(-alpha * labels * best_predictions)
            weights = weights / np.sum(weights)

            self.classifiers.append(best_classifier)

        self.stage_threshold = 0.5 * sum(c.alpha for c in self.classifiers)
        
    def predict(self, integral_image, offset_x, offset_y):
        score = 0
        for wc in self.classifiers:
            val = wc.feature.compute_value(integral_image, offset_x, offset_y)
            score += wc.alpha * wc.predict(val)
            
        return score >= self.stage_threshold