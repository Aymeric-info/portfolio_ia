import numpy as np

class WeakClassifier:
    def __init__(self, feature):
        self.feature = feature
        self.feature_values = None
        self.polarity = 1
        self.threshold = 0
        self.alpha = 0
    
    def compute_feature_values(self, integral_images):
        self.feature_values = self.feature.compute_value(integral_images, 0, 0)

    def train(self, labels, weights):
        index = np.argsort(self.feature_values)
        sorted_values = self.feature_values[index]
        sorted_labels = labels[index]
        sorted_weights = weights[index]

        # instead of calculating from scratch the error for each threshold in feature_values,
        # we use "cumulative sum" arrays
        is_face = sorted_labels==1
        isnot_face = sorted_labels==-1

        T_plus = np.sum(sorted_weights*is_face)    # sum of the weights among the faces
        T_minus = 1-T_plus

        S_plus = np.cumsum(sorted_weights*is_face)
        S_minus = np.cumsum(sorted_weights*isnot_face)

        error_positive_polarity = S_minus + T_plus - S_plus     # "not faces under the threshold (error)" + "faces above the threshold (error)"
        error_negative_polarity = S_plus + T_minus - S_minus

        error = np.minimum(error_positive_polarity, error_negative_polarity)

        error_index = np.argmin(error)
        self.threshold = sorted_values[error_index]
        
        # we find which polarity we used
        if error_positive_polarity[error_index]<error_negative_polarity[error_index]:
            self.polarity = 1
        else:
            self.polarity = -1

        predictions = np.ones(sorted_values.shape[0])
        predictions[self.feature_values>self.threshold] = -1
        predictions *= self.polarity

        return error[error_index], predictions   #for adaboost algorithm


    def predict(self, feature_value):
        if self.polarity*feature_value<self.polarity*self.threshold:
            return 1
        else:
            return -1