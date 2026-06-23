import numpy as np
from scipy.ndimage import maximum_filter    # replace values by their max neighbour (easy to code)


def get_constellation(spectrogram:np.ndarray, freq_neighborhood, time_neighborhood, margin):
    local_max_spec = maximum_filter(spectrogram, size=(freq_neighborhood, time_neighborhood))
    is_local_max = (local_max_spec==spectrogram)

    threshold = np.mean(spectrogram) + margin      # here we 1st keep a dynamic threshold (not adaptative)
    is_above_threshold = (spectrogram>threshold)

    freq_ind, time_ind = np.where(is_local_max & is_above_threshold)
    return sorted(zip(time_ind, freq_ind))  # (time, freq) pairs, sorted by time

