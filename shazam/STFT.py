import numpy as np
from librosa import load

def sampling(audio_path:str, f_s:int):
    return load(path=audio_path, sr=f_s, mono=True)


def get_spectrogram(signal_and_f:tuple):
    signal, f_s = signal_and_f

    # we define the parameters
    N_tot = signal.shape[0]
    N = int(0.02*f_s)     # we want windows of 20ms
    H = 3*N//4
    M = N_tot // H      # number of chunks

    x = np.zeros((M, N))    # x_m[n]
    X = np.zeros((M, N//2+1), dtype=np.complex128)    # X_m[k] (DFT of x_m)
    w = np.hamming(N)

    for m in range(M):
        if m*H+N> N_tot:
            break

        x[m] = signal[m*H:m*H+N]*w
        X[m] = np.fft.rfft(x[m])
    
    gain = np.abs(X.T)**2
    return gain


"""
## TEST
audio_path = "data/OLD_LOVE(133BPM-Bm).wav"
signal_and_f = sampling(audio_path=audio_path, f_s=8000)
# print(signal_and_f[0])
X = get_amplitude(signal_and_f)
print(X[:10,:10])
"""