# Face Detection & Recognition

Two complementary projects: a classical computer-vision pipeline for face **detection** (Viola-Jones / Haar cascade), and a deep-learning pipeline for face **recognition** (metric learning with triplet loss).

---

## 1. `haar_cascad/` — Viola-Jones face detection

Reimplementation of the Viola-Jones algorithm (2001) from scratch, without OpenCV's built-in cascade classifier.

### Pipeline

```
Image
  │
  ▼
Integral image          (utils.py)
  │   O(1) rectangle sums
  ▼
Haar features           (features.py)
  │   two_rect_hor  : left/right contrast
  │   three_rect_vect : top/mid/bottom contrast
  ▼
Weak classifiers        (weak_classifier.py)
  │   one threshold per feature, polarity ∈ {±1}
  ▼
AdaBoost stages         (adaboost.py)
  │   iteratively selects best weak classifier,
  │   reweights misclassified samples
  ▼
Cascade detector        (cascade.py)
    sliding window + multi-scale scan,
    cv2.groupRectangles to merge overlapping boxes
```

### Key ideas

**Integral image** — `II[y, x] = Σ pixels above and to the left`. Any rectangle sum reduces to 4 lookups regardless of rectangle size.

**Weak classifier** — For each Haar feature $f$:

$$h(x) = \begin{cases} 1 & \text{if } p\,f(x) < p\,\theta \\ -1 & \text{otherwise} \end{cases}$$

Threshold $\theta$ and polarity $p$ are found by scanning all sorted feature values and minimising weighted error $\epsilon = \sum_{i:\, h(x_i)\neq y_i} w_i$.

**AdaBoost** — At round $t$, pick the weak classifier with lowest $\epsilon_t$, assign importance $\alpha_t = \frac{1}{2}\ln\!\frac{1-\epsilon_t}{\epsilon_t}$, update sample weights:

$$w_i^{(t+1)} = w_i^{(t)} \cdot \exp\!\left(-\alpha_t\, y_i\, h_t(x_i)\right)$$

A stage passes a window if $\sum_t \alpha_t h_t(x) \geq 0.5 \sum_t \alpha_t$.

**Cascade** — Early stages are cheap and reject most windows immediately; later stages are more discriminative. Multi-scale detection resizes the image by `scale_factor` at each iteration.

### Files

| File | Role |
|------|------|
| `utils.py` | `compute_integral_image`, `compute_rectangle_sum` (batch-aware via `...`) |
| `features.py` | `HaarFeature` — evaluates one filter on the integral image |
| `weak_classifier.py` | `WeakClassifier` — train (find optimal θ, p) and predict |
| `adaboost.py` | `AdaBoostStage` — train a stage, predict with combined score |
| `cascade.py` | `CascadeDetector` — sliding-window multi-scale search |
| `main.py` | *(empty — entry point to wire training + detection)* |

---

## 2. `face_recognition/` — Metric learning

A FaceNet-style model that maps face images to a compact embedding space where same-person faces cluster together.

### Architecture (`model.py`)

```
Input (3, H, W)
  │
  ├─ Conv(3→64)   + BN + ReLU
  ├─ Conv(64→128) + BN + ReLU
  ├─ Conv(128→256)+ BN + ReLU
  └─ Conv(256→512)+ BN + ReLU
  │
  AdaptiveAvgPool → (512, 1, 1)
  Flatten → 512
  Linear(512 → 128)
  L2 normalize
  │
Output: 128-dim unit-norm embedding
```

### Training (`training.py`)

Triplet loss: given an anchor $a$, a positive (same person) $p$, and a negative (different person) $n$:

$$\mathcal{L} = \max\!\left(0,\; \|f(a)-f(p)\|^2 - \|f(a)-f(n)\|^2 + \text{margin}\right)$$

The dataloader must yield `(anchor, positive, negative)` triplets — see `load_data.py` *(to be implemented)*.

### Files

| File | Role |
|------|------|
| `model.py` | CNN embedding network |
| `training.py` | Training loop with `TripletMarginLoss` |
| `load_data.py` | *(empty — triplet dataset loader to implement)* |

### Dependencies

```
torch>=2.0
opencv-python>=4.5
numpy>=1.21
```
