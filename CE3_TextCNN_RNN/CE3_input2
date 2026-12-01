"""
LAB PROGRAM - PART B:
Pure-NumPy RNN & Backpropagation Through Time (BPTT)
- Exact Forward & BPTT Backward Pass in NumPy
- Numerical Gradient Verification (Centered Finite Differences)
- Spoken Digit Classification (0-9) using MFCC Sequences
- Hidden-State Evolution Heatmap & 2D PCA Trajectory Visualization
"""

import matplotlib.pyplot as plt
import numpy as np

np.random.seed(42)


# =====================================================================
# 1. PURE-NUMPY ELMAN RNN WITH EXACT BPTT
# =====================================================================
class NumpyRNN:
    """
    Many-to-One Recurrent Neural Network implemented purely in NumPy:
      h_t = tanh(x_t @ W_xh + h_{t-1} @ W_hh + b_h)
      logits = h_T @ W_hy + b_y
    """

    def __init__(self, input_dim, hidden_dim, output_dim, seed=42):
        rng = np.random.default_rng(seed)
        # Xavier / Glorot initialization
        self.W_xh = rng.normal(0, np.sqrt(1.0 / input_dim), (input_dim, hidden_dim))
        self.W_hh = rng.normal(0, np.sqrt(1.0 / hidden_dim), (hidden_dim, hidden_dim))
        self.b_h = np.zeros((1, hidden_dim))

        self.W_hy = rng.normal(0, np.sqrt(1.0 / hidden_dim), (hidden_dim, output_dim))
        self.b_y = np.zeros((1, output_dim))

        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

    @staticmethod
    def softmax(logits):
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    def forward(self, X):
        """
        X: shape (B, T, D)
        Returns: probs (B, C), cache for BPTT
        """
        B, T, _ = X.shape
        h_states = np.zeros((B, T + 1, self.hidden_dim))  # h[:, 0, :] = 0 initial state

        for t in range(T):
            pre_act = X[:, t, :] @ self.W_xh + h_states[:, t, :] @ self.W_hh + self.b_h
            h_states[:, t + 1, :] = np.tanh(pre_act)

        final_h = h_states[:, T, :]
        logits = final_h @ self.W_hy + self.b_y
        probs = self.softmax(logits)

        cache = (X, h_states, probs)
        return probs, cache

    def compute_loss_and_grads(self, X, y_true, clip_val=5.0):
        """
        Computes Cross-Entropy Loss and exact BPTT gradients.
        y_true: integer class labels of shape (B,)
        """
        B, T, _ = X.shape
        probs, (_, h_states, _) = self.forward(X)

        # Cross-entropy loss
        correct_log_probs = -np.log(np.clip(probs[np.arange(B), y_true], 1e-12, 1.0))
        loss = np.mean(correct_log_probs)

        # Gradient of loss w.r.t. logits: (probs - one_hot) / B
        dlogits = probs.copy()
        dlogits[np.arange(B), y_true] -= 1.0
        dlogits /= B

        # Output layer gradients
        final_h = h_states[:, T, :]
        dW_hy = final_h.T @ dlogits
        db_y = np.sum(dlogits, axis=0, keepdims=True)

        # Backpropagation Through Time (t = T-1 down to 0)
        dW_xh = np.zeros_like(self.W_xh)
        dW_hh = np.zeros_like(self.W_hh)
        db_h = np.zeros_like(self.b_h)

        dh_next = dlogits @ self.W_hy.T  # Gradient flowing into h_T

        for t in reversed(range(T)):
            h_curr = h_states[:, t + 1, :]
            h_prev = h_states[:, t, :]

            # Derivative of tanh: (1 - h_curr^2)
            dtanh = dh_next * (1.0 - h_curr ** 2)

            dW_xh += X[:, t, :].T @ dtanh
            dW_hh += h_prev.T @ dtanh
            db_h += np.sum(dtanh, axis=0, keepdims=True)

            # Propagate gradient to previous time step
            dh_next = dtanh @ self.W_hh.T

        grads = {
            "W_xh": dW_xh,
            "W_hh": dW_hh,
            "b_h": db_h,
            "W_hy": dW_hy,
            "b_y": db_y,
        }

        # Gradient clipping to prevent exploding gradients
        if clip_val is not None:
            for k in grads:
                np.clip(grads[k], -clip_val, clip_val, out=grads[k])

        return loss, grads

    def step(self, grads, lr=0.01):
        self.W_xh -= lr * grads["W_xh"]
        self.W_hh -= lr * grads["W_hh"]
        self.b_h -= lr * grads["b_h"]
        self.W_hy -= lr * grads["W_hy"]
        self.b_y -= lr * grads["b_y"]


# =====================================================================
# 2. NUMERICAL GRADIENT CHECKING (FINITE DIFFERENCES)
# =====================================================================
print("\n--- [1/4] Verifying Analytical BPTT Gradients Numerically ---")


def verify_gradients():
    rnn = NumpyRNN(input_dim=4, hidden_dim=5, output_dim=3, seed=7)
    X_test = np.random.randn(3, 6, 4)
    y_test = np.array([0, 2, 1])

    _, analytical_grads = rnn.compute_loss_and_grads(X_test, y_test, clip_val=None)
    eps = 1e-5

    for param_name in ["W_xh", "W_hh", "b_h", "W_hy", "b_y"]:
        param = getattr(rnn, param_name)
        num_grad = np.zeros_like(param)

        it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            orig_val = param[idx]

            param[idx] = orig_val + eps
            loss_plus, _ = rnn.compute_loss_and_grads(X_test, y_test, clip_val=None)

            param[idx] = orig_val - eps
            loss_minus, _ = rnn.compute_loss_and_grads(X_test, y_test, clip_val=None)

            param[idx] = orig_val
            num_grad[idx] = (loss_plus - loss_minus) / (2 * eps)
            it.iternext()

        ana_grad = analytical_grads[param_name]
        rel_error = np.linalg.norm(num_grad - ana_grad) / (
            np.linalg.norm(num_grad) + np.linalg.norm(ana_grad) + 1e-12
        )
        status = "PASS" if rel_error < 1e-7 else "FAIL"
        print(f"Parameter {param_name:<5} | Relative Error: {rel_error:.3e} [{status}]")


verify_gradients()


# =====================================================================
# 3. PREPARING MFCC SEQUENCES FOR SPOKEN DIGITS (0 - 9)
# =====================================================================
print("\n--- [2/4] Preparing Spoken Digit MFCC Sequences ---")


def extract_mfcc_numpy(signal, sr=8000, n_mfcc=13, n_fft=256, hop_length=128):
    """Pure-NumPy MFCC extractor (Pre-emphasis -> STFT -> Mel Filterbank -> DCT)."""
    # Pre-emphasis
    emphasized = np.append(signal[0], signal[1:] - 0.97 * signal[:-1])

    # Framing & Hamming window
    num_frames = 1 + (len(emphasized) - n_fft) // hop_length
    if num_frames <= 0:
        emphasized = np.pad(emphasized, (0, n_fft - len(emphasized) + hop_length))
        num_frames = 2

    frames = np.lib.stride_tricks.as_strided(
        emphasized,
        shape=(num_frames, n_fft),
        strides=(emphasized.strides[0] * hop_length, emphasized.strides[0]),
    ).copy()
    frames *= np.hamming(n_fft)

    # Power spectrum
    mag_frames = np.absolute(np.fft.rfft(frames, n=n_fft))
    pow_frames = (1.0 / n_fft) * (mag_frames ** 2)

    # Mel filterbank (26 filters)
    n_filt = 26
    low_mel, high_mel = 0, 2595 * np.log10(1 + (sr / 2) / 700)
    mel_points = np.linspace(low_mel, high_mel, n_filt + 2)
    hz_points = 700 * (10 ** (mel_points / 2595) - 1)
    bins = np.floor((n_fft + 1) * hz_points / sr).astype(int)

    fbank = np.zeros((n_filt, n_fft // 2 + 1))
    for m in range(1, n_filt + 1):
        f_m_minus, f_m, f_m_plus = bins[m - 1], bins[m], bins[m + 1]
        for k in range(f_m_minus, f_m):
            fbank[m - 1, k] = (k - f_m_minus) / max(f_m - f_m_minus, 1)
        for k in range(f_m, f_m_plus):
            fbank[m - 1, k] = (f_m_plus - k) / max(f_m_plus - f_m, 1)

    filter_banks = np.dot(pow_frames, fbank.T)
    filter_banks = np.where(filter_banks == 0, np.finfo(float).eps, filter_banks)
    log_fbank = np.log(filter_banks)

    # Type-II Discrete Cosine Transform (DCT)
    n = np.arange(n_filt)
    k = np.arange(n_mfcc)[:, None]
    dct_basis = np.cos(np.pi * k * (2 * n + 1) / (2 * n_filt)) * np.sqrt(2.0 / n_filt)
    mfcc = log_fbank @ dct_basis.T
    return mfcc


def load_spoken_digit_mfccs(seq_len=25, n_mfcc=13):
    try:
        from datasets import load_dataset
        ds = load_dataset("mteb/free-spoken-digit-dataset", split="train")
        ds = ds.shuffle(seed=42).select(range(800))

        X_list, y_list = [], []
        for item in ds:
            wav = np.asarray(item["audio"]["array"], dtype=np.float32)
            sr = item["audio"]["sampling_rate"]
            mfcc = extract_mfcc_numpy(wav, sr=sr, n_mfcc=n_mfcc)

            # Pad or truncate to fixed sequence length T=25
            if len(mfcc) < seq_len:
                pad = np.zeros((seq_len - len(mfcc), n_mfcc))
                mfcc = np.vstack([mfcc, pad])
            else:
                mfcc = mfcc[:seq_len]

            X_list.append(mfcc)
            y_list.append(item["label"])

        X = np.array(X_list, dtype=np.float32)
        y = np.array(y_list, dtype=np.int64)
        print(f"Loaded Free Spoken Digit Dataset MFCCs: X={X.shape}, y={y.shape}")
        return X, y

    except Exception as e:
        print(f"Using synthetic spoken-digit MFCC trajectories ({e})")
        rng = np.random.default_rng(42)
        N = 800
        X = np.zeros((N, seq_len, n_mfcc), dtype=np.float32)
        y = rng.integers(0, 10, size=N)
        t_axis = np.linspace(0, 2 * np.pi, seq_len)

        for i in range(N):
            digit = y[i]
            for c in range(n_mfcc):
                freq = 1.0 + 0.3 * digit + 0.1 * c
                phase = 0.5 * digit + rng.normal(0, 0.2)
                X[i, :, c] = np.sin(freq * t_axis + phase) + rng.normal(0, 0.25, seq_len)
        return X, y


X_all, y_all = load_spoken_digit_mfccs(seq_len=25, n_mfcc=13)

# Feature-wise standardization across train split
split_idx = int(0.8 * len(X_all))
X_train, y_train = X_all[:split_idx], y_all[:split_idx]
X_test, y_test = X_all[split_idx:], y_all[split_idx:]

mean = X_train.mean(axis=(0, 1), keepdims=True)
std = X_train.std(axis=(0, 1), keepdims=True) + 1e-8
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std


# =====================================================================
# 4. TRAIN NUMPY RNN ON SPOKEN DIGITS
# =====================================================================
print("\n--- [3/4] Training NumPy RNN via BPTT ---")
rnn_model = NumpyRNN(input_dim=13, hidden_dim=48, output_dim=10, seed=42)

EPOCHS = 45
BATCH_SIZE = 32
LR = 0.02

train_losses, test_accs = [], []

for epoch in range(1, EPOCHS + 1):
    perm = np.random.permutation(len(X_train))
    X_shuf, y_shuf = X_train[perm], y_train[perm]

    epoch_loss = 0.0
    num_batches = len(X_train) // BATCH_SIZE

    for b in range(num_batches):
        xb = X_shuf[b * BATCH_SIZE : (b + 1) * BATCH_SIZE]
        yb = y_shuf[b * BATCH_SIZE : (b + 1) * BATCH_SIZE]

        loss, grads = rnn_model.compute_loss_and_grads(xb, yb, clip_val=5.0)
        rnn_model.step(grads, lr=LR)
        epoch_loss += loss

    epoch_loss /= num_batches
    train_losses.append(epoch_loss)

    # Evaluate test accuracy
    test_probs, _ = rnn_model.forward(X_test)
    test_preds = np.argmax(test_probs, axis=1)
    acc = np.mean(test_preds == y_test)
    test_accs.append(acc)

    if epoch % 5 == 0 or epoch == 1:
        print(f"Epoch {epoch:02d}/{EPOCHS} | Train Loss: {epoch_loss:.4f} | Test Acc: {acc:.2%}")


# =====================================================================
# 5. VISUALIZE HIDDEN-STATE EVOLUTION & LEARNING CURVES
# =====================================================================
print("\n--- [4/4] Visualizing Hidden-State Evolution ---")
probs, (_, h_states, _) = rnn_model.forward(X_test[:30])
# h_states shape: (30, T+1, hidden_dim)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

# Plot 1: Loss & Accuracy Curves
ax1 = axes[0]
ax1.plot(train_losses, color="#1f77b4", label="Train Loss")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Cross-Entropy Loss", color="#1f77b4")
ax1_twin = ax1.twinx()
ax1_twin.plot(test_accs, color="#2ca02c", linestyle="--", label="Test Accuracy")
ax1_twin.set_ylabel("Test Accuracy", color="#2ca02c")
ax1.set_title("BPTT Training Convergence")
ax1.grid(True, alpha=0.3)

# Plot 2: Hidden-State Temporal Activation Heatmap for a Single Utterance
sample_h = h_states[0, 1:, :].T  # (hidden_dim, T)
im = axes[1].imshow(sample_h, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
axes[1].set_title(f"Hidden State Evolution (Digit '{y_test[0]}')")
axes[1].set_xlabel("Time Step (MFCC Frame t)")
axes[1].set_ylabel("Hidden Unit Index")
plt.colorbar(im, ax=axes[1], fraction=0.046)

# Plot 3: 2D SVD/PCA Trajectory of Hidden States Across Time for 4 Digits
H_flat = h_states[:15, 1:, :].reshape(-1, rnn_model.hidden_dim)
H_centered = H_flat - H_flat.mean(axis=0)
_, _, Vt = np.linalg.svd(H_centered, full_matrices=False)
proj_matrix = Vt[:2].T  # Top 2 principal directions

for idx in range(4):
    traj = (h_states[idx, 1:, :] - H_flat.mean(axis=0)) @ proj_matrix
    axes[2].plot(traj[:, 0], traj[:, 1], marker="o", markersize=3, label=f"Digit {y_test[idx]}")
    axes[2].scatter(traj[-1, 0], traj[-1, 1], s=70, edgecolor="black", zorder=5)  # Final state h_T

axes[2].set_title("Hidden-State State-Space Trajectories (PCA)")
axes[2].set_xlabel("PC 1")
axes[2].set_ylabel("PC 2")
axes[2].legend(fontsize=8)
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
