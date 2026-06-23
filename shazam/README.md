# Remaking the Shazam Algorithm

Here, we'll describe each step of the algorithm, from audio sampling to song recognition.

## 1. Applying STFT on a short audio sample

We start with a sampled signal $x[n]$ at a sampling rate of $f_s \approx 8$ kHz. Our goal is to generate a spectrogram:
*   **Y-axis:** frequency (specifically, frequency bins $k \in [0, N]$)
*   **X-axis:** time (specifically, chunks $m$)
*   **Intensity:** amplitude

**STFT** (*Short-Time Fourier Transform*): We divide the sample into chunks of length $N$ at times $mH, \quad m \in [0, M-1]$. We use a hop size like $H = 3N/4$ to ensure chunks overlap, which prevents us from missing transitions between them. Instead of applying a rectangular cut, we apply a smoothing function to avoid spectral leakage, getting $x_m[n] = x[n] \cdot w[n-mH]$ where $w$ is typically a *Hamming* :

![Alt text](https://www.f-legrand.fr/scidoc/figures/numerique/tfd/fenetrage/fig8.png)

Then, we apply the **Discrete Fourier Transform (DFT)**: $X_m[k] = \sum_{n=0}^{N-1} x_m[n] e^{-j\frac{2\pi}{N}kn}$ and compute the power spectrogram $P[k, m] = |X_m[k]|^2$ (resulting in a $K \times M$ matrix). Keep in mind that the bin index $k$ corresponds to the actual frequency $f_k = \frac{k}{N} f_s$.

## 2. Constellation map

The next step is to keep only the local maxima, drastically reducing memory usage and computational cost. A great way to implement this is to generate a new matrix where each pixel takes the maximum value of its $5 \times 5$ (e.g.) neighborhood, and then compare it with the original spectrogram.

To avoid picking up background noise as local maxima, we introduce an adaptive threshold. We calculate the average energy over a broader neighborhood and only keep peaks that stand strictly above this average (we also add a safety margin). 

## 3. Hashing and database matching

Now we need to create unique **fingerprints**. 

We iterate through our constellation map. Each point acts as an **anchor point** $(t_1, f_1)$. For each anchor, we define a "target zone" slightly ahead in time. We then form pairs by linking the anchor to every point $(t_2, f_2)$ located inside this target zone.

For each pair, we generate a hash :
*   **Hash Key:** `[f1, f2, Δt]` (where $\Delta t = t_2 - t_1$). 
*   **Payload:** `[Song_ID, t1]`

By storing the time difference $\Delta t$ instead of absolute time, our hash becomes **entirely invariant** to the moment the user started recording.

When a user records a 10-second sample, the app generates thousands of these hashes and sends them to the server. The database quickly returns all the matching payloads. To filter out false positives (hash collisions from other songs), we calculate the time offset for each match:

$$\text{Offset} = t_{\text{database}} - t_{\text{sample}}$$

If the sample truly belongs to a specific song, a massive majority of the hashes will share the exact same offset !

## Usage

Place `.wav` files in the `data/` folder, then run:

```bash
python main.py
```

The script indexes all songs, extracts a clip from the first one, and prints the recognition result.