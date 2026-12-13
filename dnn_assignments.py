# py file 01. T-20 Match Outcome Predictor
import copy
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

SEED = 42
FEATURE_COLS = [
    "cpu_util_pct",
    "p99_latency_ms",
    "error_rate_pct",
    "queue_depth",
    "gc_pause_ms",
    "deploy_churn_idx",
]


def set_seed(seed: int = SEED) -> torch.device:
    """Set NumPy/PyTorch seeds and return execution device."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    return device


def load_and_split_data(
    csv_path: str = "cloud_sla_breaches.csv",
    test_size: float = 0.24,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Load telemetry CSV, perform stratified 76/24 split, and fit StandardScaler
    strictly on X_train_raw before transforming both splits to float32.
    """
    csv_file = Path(csv_path)
    if not csv_file.is_file():
        candidates = [
            Path(__file__).resolve().parent / csv_file.name,
            Path(__file__).resolve().parents[3] / "Day10" / "Problem_Assignments" / "O02_SLA" / csv_file.name,
        ]
        csv_file = next((candidate for candidate in candidates if candidate.is_file()), csv_file)

    df = pd.read_csv(csv_file)
    X = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y = df["sla_breached"].to_numpy(dtype=np.float32)

    # TODO 1: Stratified 76/24 split (test_size=test_size, stratify=y, random_state=seed)
    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=seed,
    )

    # TODO 2: Fit StandardScaler on X_train_raw only; transform both splits to float32
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_val = scaler.transform(X_val_raw).astype(np.float32)

    return X_train, X_val, y_train.astype(np.float32), y_val.astype(np.float32), scaler


def augment_train_data(
    X_arr: np.ndarray,
    y_arr: np.ndarray,
    copies: int = 3,
    noise_std: float = 0.10,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (X_aug, y_aug) with original rows plus `copies` Gaussian-jittered copies."""
    # TODO 3: Generate Gaussian noise copies with local RNG(seed), vstack X_arr, tile y_arr
    rng = np.random.default_rng(seed)
    augmented_splits = [X_arr]
    for _ in range(copies):
        noise = rng.normal(loc=0.0, scale=noise_std, size=X_arr.shape)
        augmented_splits.append(X_arr + noise)

    X_aug = np.vstack(augmented_splits).astype(np.float32)
    y_aug = np.tile(y_arr, copies + 1).astype(np.float32)
    return X_aug, y_aug


def build_dataloaders(
    X_train_aug: np.ndarray,
    y_train_aug: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    batch_size: int = 16,
) -> tuple[DataLoader, DataLoader]:
    """Wrap augmented training split and untouched validation split in DataLoaders."""
    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_train_aug.astype(np.float32)),
            torch.from_numpy(y_train_aug.astype(np.float32)).unsqueeze(1),
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_val.astype(np.float32)),
            torch.from_numpy(y_val.astype(np.float32)).unsqueeze(1),
        ),
        batch_size=len(X_val),
        shuffle=False,
    )
    return train_loader, val_loader


class SlaBreachNet(nn.Module):
    """Binary classifier (6 -> 24 -> 12 -> 1) returning raw logits."""

    def __init__(self, in_features: int = 6):
        super().__init__()
        # TODO 4: Linear(in_features,24) -> ReLU -> Dropout(0.25) -> Linear(24,12) -> Tanh -> Dropout(0.15) -> Linear(12,1)
        self.net = nn.Sequential(
            nn.Linear(in_features, 24),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(24, 12),
            nn.Tanh(),
            nn.Dropout(0.15),
            nn.Linear(12, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def compute_weight_frobenius_norm(model: nn.Module) -> float:
    """Sum Frobenius norms of all weight tensors in model.named_parameters()."""
    # TODO 7: Compute total Frobenius norm across weight parameters
    total = 0.0
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "weight" in name:
                total += torch.linalg.vector_norm(parameter.detach()).item()
    return total


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 300,
    patience: int = 25,
    lr: float = 0.004,
    weight_decay: float = 1e-2,
) -> tuple[nn.Module, dict[str, list[float]], float]:
    """Train with BCEWithLogitsLoss, Adam (weight_decay), Frobenius logging, and early stopping."""
    criterion = nn.BCEWithLogitsLoss()
    # TODO 5: Adam optimizer with lr=lr and L2 weight_decay=weight_decay
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_loss = float("inf")
    best_state = None
    stale = 0
    history = {"train_loss": [], "val_loss": [], "frob_norm": []}

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            # TODO 6: zero_grad, forward, BCE loss, backward, step; accumulate weighted loss
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * xb.size(0)

        train_loss = train_loss_sum / len(train_loader.dataset)
        model.eval()
        with torch.no_grad():
            vx, vy = next(iter(val_loader))
            val_loss = criterion(model(vx.to(device)), vy.to(device)).item()

        frob = compute_weight_frobenius_norm(model)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["frob_norm"].append(frob)

        # TODO 8: Early stopping — copy best weights on improvement (> 1e-4), else increment `stale` and break at `patience`
        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"Best val loss: {best_loss:.4f}")
    return model, history, best_loss


def evaluate_and_infer(
    model: nn.Module,
    scaler: StandardScaler,
    X_val: np.ndarray,
    y_val: np.ndarray,
    history: dict[str, list[float]],
    device: torch.device,
    unseen_window: list[float],
    thresholds: tuple[float, ...] = (0.3, 0.5, 0.7),
) -> None:
    """Plot curves, compute validation ROC-AUC and threshold accuracies, plot CM, score unseen window."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history["train_loss"], label="Train")
    ax1.plot(history["val_loss"], label="Val")
    ax1.set_title("BCE Loss vs Epoch")
    ax1.legend()
    ax2.plot(history["frob_norm"], label="Frobenius Norm")
    ax2.set_title("Weight Frobenius Norm")
    ax2.legend()
    plt.tight_layout()
    plt.savefig("training_curves.png")
    plt.show()

    model.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(model(torch.from_numpy(X_val).to(device))).cpu().numpy().ravel()

    print(f"ROC-AUC: {roc_auc_score(y_val, val_probs):.4f}")

    # TODO 9: Print accuracy for thresholds [0.3, 0.5, 0.7] and plot confusion matrix at 0.5
    for threshold in thresholds:
        val_predictions = (val_probs >= threshold).astype(np.int32)
        accuracy = accuracy_score(y_val, val_predictions)
        print(f"Threshold {threshold:.1f} - Accuracy: {accuracy:.4f}")

    cm_predictions = (val_probs >= 0.5).astype(np.int32)
    cm = confusion_matrix(y_val, cm_predictions)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix (Threshold 0.5)")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    plt.show()

    # TODO 10: Scale unseen_window using scaler, run sigmoid inference, and print breach probability
    unseen = np.asarray(unseen_window, dtype=np.float32).reshape(1, -1)
    unseen_scaled = scaler.transform(unseen).astype(np.float32)
    with torch.no_grad():
        unseen_prob = torch.sigmoid(
            model(torch.from_numpy(unseen_scaled).to(device))
        ).cpu().item()
    print(f"Unseen window breach probability: {unseen_prob:.4f}")


def main() -> None:
    device = set_seed(SEED)
    X_train, X_val, y_train, y_val, scaler = load_and_split_data("cloud_sla_breaches.csv")
    X_train_aug, y_train_aug = augment_train_data(X_train, y_train, copies=3, noise_std=0.10, seed=SEED)
    train_loader, val_loader = build_dataloaders(X_train_aug, y_train_aug, X_val, y_val, batch_size=16)

    model = SlaBreachNet(in_features=len(FEATURE_COLS)).to(device)
    model, history, _ = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=300,
        patience=25,
        lr=0.004,
        weight_decay=1e-2,
    )

    unseen_window = [78.0, 460.0, 2.8, 64.0, 130.0, 0.6]
    evaluate_and_infer(
        model=model,
        scaler=scaler,
        X_val=X_val,
        y_val=y_val,
        history=history,
        device=device,
        unseen_window=unseen_window,
        thresholds=(0.3, 0.5, 0.7),
    )


if __name__ == "__main__":
    main()

#=================================================================================================================
# 01. T-20 Match Outcome Predictor

import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, roc_auc_score

# Reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on device: {device}")

df = pd.read_csv("t20_match_outcomes.csv")
print(f"Dataset shape: {df.shape}")
display(df.head())

X = df.drop(columns=["match_won"]).values.astype(np.float32)
y = df["match_won"].values.astype(np.float32)

# TODO (Done ✅) 1: Split X and y into 75% train and 25% validation sets (use stratify=y, random_state=SEED)
X_train_raw, X_val_raw, y_train, y_val = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=SEED
)

# TODO (Done ✅) 2: Initialize StandardScaler, fit_transform X_train_raw, and transform X_val_raw
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
X_val = scaler.transform(X_val_raw).astype(np.float32)

def augment_tabular_data(X_data, y_data, copies=4, noise_std=0.12):
    """
    Generates 'copies' noisy versions of X_data and concatenates them with the original data.
    Because X_data is already standardized (mean=0, std=1), noise_std=0.12 adds ~12% jitter.
    """
    # TODO (done ✅) 3: Implement Gaussian noise augmentation on X_data and tile y_data accordingly.
    # Return X_aug (float32) and y_aug (float32)
    rng = np.random.default_rng(SEED)
    X_list = [X_data] # X_data consumed as a list element
    y_list = [y_data] 
    for _ in range(copies):
        noise = rng.normal(loc=0.0, scale=noise_std, size=X_data.shape).astype(np.float32)
        X_list.append(X_data + noise)
        y_list.append(y_data)

    return np.vstack(X_list), np.concatenate(y_list)
    
    

X_train_aug, y_train_aug = augment_tabular_data(X_train, y_train, copies=4, noise_std=0.12)
print(f"Original Train Size: {len(X_train)} | Augmented Train Size: {len(X_train_aug)}")

train_dataset = TensorDataset(torch.tensor(X_train_aug), torch.tensor(y_train_aug).unsqueeze(1))
val_dataset = TensorDataset(torch.tensor(X_val), torch.tensor(y_val).unsqueeze(1))

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=len(val_dataset), shuffle=False)

class T20OutcomeNet(nn.Module):
    def __init__(self, input_dim=6):
        super().__init__()
        # TODO (done ✅) 4: Define the sequential network layers with ReLU, Tanh, and Dropout
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Dropout(p = 0.3),
            nn.Linear(32, 16),
            nn.Tanh(),
            nn.Dropout(0.2),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.net(x)

model = T20OutcomeNet(input_dim=6).to(device)
print(model)

# TODO (done ✅) 5: Define criterion and Adam optimizer with L2 weight_decay=1e-2
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-2)

EPOCHS = 300
PATIENCE = 25

best_val_loss = float("inf")
best_weights = None
epochs_no_improve = 0

history = {"train_loss": [], "val_loss": [], "frobenius_norm": []}

for epoch in range(1, EPOCHS + 1):
    # --- Training Phase ---
    model.train()
    running_train_loss = 0.0
    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        
        # TODO 6 (done ✅): Complete forward pass, loss calculation, backward pass, and optimizer step
        optimizer.zero_grad()
        logits = model(batch_X)
        loss = criterion(logits, batch_y) # BCE is used through criterion for binary classification, which returns the binary cross-entropy loss per batch
        # and loss variable is of type 
        # (type(loss) is a  <class 'torch.Tensor'>
        # methods  of the loss tensor include .item() to get the scalar value, .backward() to compute gradients, etc.
        loss.backward()
        optimizer.step()
        running_train_loss += loss.item() * batch_X.size(0)

    avg_train_loss = running_train_loss / len(train_loader.dataset)


    # --- Validation Phase ---
    model.eval()
    with torch.no_grad():
        for val_X, val_y in val_loader:
            val_X, val_y = val_X.to(device), val_y.to(device)
            val_logits = model(val_X)
            avg_val_loss = criterion(val_logits, val_y).item()

    # Compute total Frobenius norm of weight matrices (Sessions 7-8)
    frob_norm = sum(torch.norm(p, p="fro").item() for name, p in model.named_parameters() if "weight" in name)

    history["train_loss"].append(avg_train_loss)
    history["val_loss"].append(avg_val_loss)
    history["frobenius_norm"].append(frob_norm)

    # TODO 7 (done ✅): Implement Early Stopping check (save best_weights if avg_val_loss improves, else increment counter and break at PATIENCE)
    if avg_val_loss < best_val_loss - 1e-4:
        best_val_loss = avg_val_loss
        best_weights = copy.deepcopy(model.state_dict())
        epochs_no_improve = 0
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= PATIENCE:
            print(f"Early stopping at epoch {epoch}")
            break

# Restore best weights
if best_weights is not None:
    model.load_state_dict(best_weights)
print(f"Training finished at epoch {epoch} | Best Validation Loss: {best_val_loss:.4f}")

# Plot Loss & Frobenius Norm curves
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].plot(history["train_loss"], label="Train Loss (Augmented)")
axes[0].plot(history["val_loss"], label="Validation Loss")
axes[0].set_title("Binary Cross-Entropy Loss vs. Epochs")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()

axes[1].plot(history["frobenius_norm"], color="purple")
axes[1].set_title("Total Weight Frobenius Norm (L2 Regularization)")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Frobenius Norm")
plt.tight_layout()
plt.show()

# TODO 8(Done ✅): Compute validation probabilities using torch.sigmoid(model(X_val_tensor))
model.eval()
with torch.no_grad():
    val_tensor = torch.tensor(X_val).to(device)
    val_probs = torch.sigmoid(model(val_tensor)).cpu().numpy().ravel()
    # ravel of numpy array flattens it to 1D, useful for thresholding and evaluation

print(f"Validation ROC-AUC Score: {roc_auc_score(y_val, val_probs):.4f}\n")

# TODO 9(Done ✅): Evaluate accuracy at thresholds [0.3, 0.5, 0.7] and print Confusion Matrix for threshold = 0.5
for thresh in [0.3, 0.5, 0.7]:
    preds = (val_probs >= thresh).astype(int)
    acc = accuracy_score(y_val, preds)
    print(f"Threshold = {thresh:.1f} | Validation Accuracy = {acc:.2%}")


# Confusion Matrix for threshold = 0.5
final_preds = (val_probs >= 0.5).astype(int)
cm = confusion_matrix(y_val, final_preds)


plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Loss (0)", "Win (1)"], yticklabels=["Loss (0)", "Win (1)"])
plt.title("Confusion Matrix (Threshold = 0.5)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Unseen Match Inference
# Scenario: 57 powerplay runs, 1 wicket, 8.4 death economy, 43.5% dot balls, 2.3 boundary rate, 0.35 dew factor
unseen_match = np.array([[57.0, 1.0, 8.4, 43.5, 2.3, 0.35]], dtype=np.float32)
unseen_scaled = scaler.transform(unseen_match)

with torch.no_grad():
    win_prob = torch.sigmoid(model(torch.tensor(unseen_scaled).to(device))).item()

print(f"Unseen Match Win Probability: {win_prob:.2%} -> Prediction: {'WIN' if win_prob >= 0.5 else 'LOSS'}")

#=================================================================================================================

# Capstone Lab 2 (Sessions 1–9) — Microservice SLA Breach Prediction:

import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

df = pd.read_csv("cloud_sla_breaches.csv")
X = df.drop(columns=["sla_breached"]).to_numpy(dtype=np.float32)
y = df["sla_breached"].to_numpy(dtype=np.float32)

# Stratified 76/24 split (38 train, 12 validation)
X_train_raw, X_val_raw, y_train, y_val = train_test_split(
    X, y, test_size=0.24, stratify=y, random_state=SEED
)

# Fit StandardScaler on X_train_raw only; transform both splits to float32
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
X_val = scaler.transform(X_val_raw).astype(np.float32)

def augment_train_data(X_arr, y_arr, copies=3, noise_std=0.10, seed=SEED):
    rng = np.random.default_rng(seed)
    X_list = [X_arr]
    y_list = [y_arr]
    for _ in range(copies):
        noise = rng.normal(loc=0.0, scale=noise_std, size=X_arr.shape).astype(np.float32)
        X_list.append(X_arr + noise)
        y_list.append(y_arr)
    return np.vstack(X_list), np.concatenate(y_list)

X_train_aug, y_train_aug = augment_train_data(X_train, y_train)
print(f"Original Train: {len(X_train)} | Augmented Train: {len(X_train_aug)} | Val: {len(X_val)}")

train_loader = DataLoader(
    TensorDataset(torch.from_numpy(X_train_aug), torch.from_numpy(y_train_aug).unsqueeze(1)),
    batch_size=16,
    shuffle=True,
)
val_loader = DataLoader(
    TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val).unsqueeze(1)),
    batch_size=len(X_val),
    shuffle=False,
)

class SlaBreachNet(nn.Module):
    def __init__(self, in_features=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 24),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(24, 12),
            nn.Tanh(),
            nn.Dropout(0.15),
            nn.Linear(12, 1),
        )

    def forward(self, x):
        return self.net(x)

model = SlaBreachNet(in_features=X.shape[1]).to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.004, weight_decay=1e-2)

epochs, patience = 300, 25
best_loss = float("inf")
best_state = None
stale = 0
history = {"train_loss": [], "val_loss": [], "frob_norm": []}

for epoch in range(1, epochs + 1):
    model.train()
    train_loss_sum = 0.0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        train_loss_sum += loss.item() * xb.size(0)

    train_loss = train_loss_sum / len(train_loader.dataset)
    model.eval()
    with torch.no_grad():
        vx, vy = next(iter(val_loader))
        val_loss = criterion(model(vx.to(device)), vy.to(device)).item()

    frob = sum(
        torch.norm(param, p="fro").item()
        for name, param in model.named_parameters()
        if "weight" in name
    )

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["frob_norm"].append(frob)

    if val_loss < best_loss - 1e-4:
        best_loss = val_loss
        best_state = copy.deepcopy(model.state_dict())
        stale = 0
    else:
        stale += 1
        if stale >= patience:
            print(f"Early stopping triggered at epoch {epoch}")
            break

if best_state is not None:
    model.load_state_dict(best_state)
print(f"Best val loss: {best_loss:.4f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(history["train_loss"], label="Train")
ax1.plot(history["val_loss"], label="Val")
ax1.set_title("BCE Loss vs Epoch")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.legend()

ax2.plot(history["frob_norm"], color="purple", label="Frobenius Norm")
ax2.set_title("Weight Frobenius Norm")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Frobenius Norm")
ax2.legend()
plt.tight_layout()
plt.show()

model.eval()
with torch.no_grad():
    val_probs = torch.sigmoid(model(torch.from_numpy(X_val).to(device))).cpu().numpy().ravel()

print(f"ROC-AUC: {roc_auc_score(y_val, val_probs):.4f}")
for thresh in [0.3, 0.5, 0.7]:
    preds = (val_probs >= thresh).astype(int)
    print(f"Threshold {thresh:.1f} -> Accuracy: {accuracy_score(y_val, preds):.2%}")

cm = confusion_matrix(y_val, (val_probs >= 0.5).astype(int))
plt.figure(figsize=(4.5, 3.8))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Healthy (0)", "Breach (1)"],
    yticklabels=["Healthy (0)", "Breach (1)"],
)
plt.title("Confusion Matrix (Threshold = 0.5)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

unseen_window = np.array([[78.0, 460.0, 2.8, 64.0, 130.0, 0.6]], dtype=np.float32)
unseen_scaled = scaler.transform(unseen_window).astype(np.float32)
with torch.no_grad():
    breach_prob = torch.sigmoid(model(torch.from_numpy(unseen_scaled).to(device))).item()
print(f"Unseen Window Breach Probability: {breach_prob:.2%} -> {'BREACH' if breach_prob >= 0.5 else 'HEALTHY'}")

#=================================================================================================================

# Lab 03 (Sessions 1–9): Grid Voltage Sag Classification

import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

df = pd.read_csv("grid_sag_events.csv")
X = df.drop(columns=["sag_event"]).to_numpy(dtype=np.float32)
y = df["sag_event"].to_numpy(dtype=np.float32)

X_tr_raw, X_va_raw, y_train, y_val = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=SEED
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_tr_raw).astype(np.float32)
X_val = scaler.transform(X_va_raw).astype(np.float32)

def jitter_fold(X_arr, y_arr, replicas=4, sigma=0.09, seed=SEED):
    rng = np.random.default_rng(seed)
    xs, ys = [X_arr], [y_arr]
    for _ in range(replicas):
        xs.append(X_arr + rng.normal(0.0, sigma, size=X_arr.shape).astype(np.float32))
        ys.append(y_arr)
    return np.vstack(xs), np.concatenate(ys)

X_tr, y_tr = jitter_fold(X_train, y_train)
tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr).unsqueeze(1)), batch_size=12, shuffle=True)
va_loader = DataLoader(TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val).unsqueeze(1)), batch_size=len(X_val), shuffle=False)

class GridSagNet(nn.Module):
    def __init__(self, d_in=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 36),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(36, 18),
            nn.Tanh(),
            nn.Dropout(0.20),
            nn.Linear(18, 1),
        )

    def forward(self, x):
        return self.net(x)

model = GridSagNet(X.shape[1]).to(device)
loss_fn = nn.BCEWithLogitsLoss()
opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=2e-2)

max_epochs, patience, min_delta = 350, 30, 1e-4
best_val, best_sd, wait = float("inf"), None, 0
hist = {"tr": [], "va": [], "frob": []}

for ep in range(1, max_epochs + 1):
    model.train()
    tr_sum = 0.0
    for xb, yb in tr_loader:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        tr_sum += loss.item() * xb.size(0)
    tr_loss = tr_sum / len(tr_loader.dataset)

    model.eval()
    with torch.no_grad():
        vx, vy = next(iter(va_loader))
        va_loss = loss_fn(model(vx.to(device)), vy.to(device)).item()

    frob = sum(torch.norm(p, p="fro").item() for n, p in model.named_parameters() if "weight" in n)
    hist["tr"].append(tr_loss)
    hist["va"].append(va_loss)
    hist["frob"].append(frob)

    if va_loss < best_val - min_delta:
        best_val = va_loss
        best_sd = copy.deepcopy(model.state_dict())
        wait = 0
    else:
        wait += 1
        if wait >= patience:
            print(f"stopped at epoch {ep}")
            break

if best_sd is not None:
    model.load_state_dict(best_sd)
print(f"best_val={best_val:.4f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(hist["tr"], label="train")
ax1.plot(hist["va"], label="val")
ax1.set_title("BCE Loss")
ax1.legend()
ax2.plot(hist["frob"], color="teal", label="frob")
ax2.set_title("Weight Frobenius Norm")
ax2.legend()
plt.tight_layout()
plt.show()

model.eval()
with torch.no_grad():
    probs = torch.sigmoid(model(torch.from_numpy(X_val).to(device))).cpu().numpy().ravel()

print(f"ROC-AUC: {roc_auc_score(y_val, probs):.4f}")
for t in [0.25, 0.5, 0.75]:
    print(f"thr={t:.2f} acc={accuracy_score(y_val, (probs >= t).astype(int)):.2%}")

cm = confusion_matrix(y_val, (probs >= 0.5).astype(int))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["0", "1"], yticklabels=["0", "1"])
plt.title("Confusion Matrix (thr=0.5)")
plt.xlabel("Pred")
plt.ylabel("True")
plt.tight_layout()
plt.show()

probe = scaler.transform(np.array([[0.91, 6.2, 3.8, 142.0, 0.86, 79.0]], dtype=np.float32)).astype(np.float32)
with torch.no_grad():
    p_sag = torch.sigmoid(model(torch.from_numpy(probe).to(device))).item()
print(f"probe p(sag)={p_sag:.2%} -> {int(p_sag >= 0.5)}")

#=================================================================================================================

# Lab 04 : Lithium-Ion Cell Thermal Runaway Risk

import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

df = pd.read_csv("battery_pack_events.csv")
X = df.drop(columns=["thermal_alert"]).to_numpy(dtype=np.float32)
y = df["thermal_alert"].to_numpy(dtype=np.float32)

X_tr_raw, X_va_raw, y_train, y_val = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=SEED
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_tr_raw).astype(np.float32)
X_val = scaler.transform(X_va_raw).astype(np.float32)

def augment_pack_fold(X_arr, y_arr, replicas=4, sigma=0.11, seed=SEED):
    rng = np.random.default_rng(seed)
    xs, ys = [X_arr], [y_arr]
    for _ in range(replicas):
        xs.append(X_arr + rng.normal(0.0, sigma, size=X_arr.shape).astype(np.float32))
        ys.append(y_arr)
    return np.vstack(xs), np.concatenate(ys)

X_tr, y_tr = augment_pack_fold(X_train, y_train)
tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr).unsqueeze(1)), batch_size=14, shuffle=True)
va_loader = DataLoader(TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val).unsqueeze(1)), batch_size=len(X_val), shuffle=False)

class BatteryRiskNet(nn.Module):
    def __init__(self, d_in=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 32),
            nn.Tanh(),
            nn.Dropout(0.30),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.net(x)

model = BatteryRiskNet(X.shape[1]).to(device)
loss_fn = nn.BCEWithLogitsLoss()
opt = torch.optim.Adam(model.parameters(), lr=2.5e-3, weight_decay=1.5e-2)

max_epochs, patience, min_delta = 350, 28, 1e-4
best_val, best_sd, wait = float("inf"), None, 0
hist = {"tr": [], "va": [], "frob": []}

for ep in range(1, max_epochs + 1):
    model.train()
    tr_sum = 0.0
    for xb, yb in tr_loader:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        tr_sum += loss.item() * xb.size(0)
    tr_loss = tr_sum / len(tr_loader.dataset)

    model.eval()
    with torch.no_grad():
        vx, vy = next(iter(va_loader))
        va_loss = loss_fn(model(vx.to(device)), vy.to(device)).item()

    frob = sum(torch.norm(p, p="fro").item() for n, p in model.named_parameters() if "weight" in n)
    hist["tr"].append(tr_loss)
    hist["va"].append(va_loss)
    hist["frob"].append(frob)

    if va_loss < best_val - min_delta:
        best_val = va_loss
        best_sd = copy.deepcopy(model.state_dict())
        wait = 0
    else:
        wait += 1
        if wait >= patience:
            print(f"stopped at epoch {ep}")
            break

if best_sd is not None:
    model.load_state_dict(best_sd)
print(f"best_val={best_val:.4f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(hist["tr"], label="train")
ax1.plot(hist["va"], label="val")
ax1.set_title("BCE Loss")
ax1.legend()
ax2.plot(hist["frob"], color="darkorange", label="frob")
ax2.set_title("Weight Frobenius Norm")
ax2.legend()
plt.tight_layout()
plt.show()

model.eval()
with torch.no_grad():
    probs = torch.sigmoid(model(torch.from_numpy(X_val).to(device))).cpu().numpy().ravel()

print(f"ROC-AUC: {roc_auc_score(y_val, probs):.4f}")
for t in [0.3, 0.5, 0.7]:
    print(f"thr={t:.1f} acc={accuracy_score(y_val, (probs >= t).astype(int)):.2%}")

cm = confusion_matrix(y_val, (probs >= 0.5).astype(int))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["0", "1"], yticklabels=["0", "1"])
plt.title("Confusion Matrix (thr=0.5)")
plt.xlabel("Pred")
plt.ylabel("True")
plt.tight_layout()
plt.show()

probe = scaler.transform(np.array([[4.24, 14.5, 38.0, 1.4, 88.0, 2.1]], dtype=np.float32)).astype(np.float32)
with torch.no_grad():
    p_alert = torch.sigmoid(model(torch.from_numpy(probe).to(device))).item()
print(f"probe p(alert)={p_alert:.2%} -> {int(p_alert >= 0.5)}")

#=================================================================================================================

'''
Convolutional Neural Network (CNN): 
- It is a class of deep neural networks commonly used for analyzing visual data. 
-  It automatically learns hierarchical feature representations from raw pixel data, making it highly effective for tasks like image classification, object detection, and segmentation.


Few keywords to know:
R-CNN : Region-based Convolutional Neural Network, used for object detection tasks.
ResNet50 : Residual Network with 50 layers, used for image classification tasks.
FPN : Feature Pyramid Network, used for multi-scale feature extraction in object detection tasks.
YOLO : You Only Look Once, a real-time object detection system.
'''

from pathlib import Path
import torch
from PIL import Image, ImageDraw
from torchvision.models.detection import(
    FasterRCNN_ResNet50_FPN_V2_Weights, 
    fasterrcnn_resnet50_fpn_v2 
)

# FasterRCNN_ResNet50_FPN_V2_Weights : Pre-trained weights for Faster R-CNN with ResNet50 and FPN
# fasterrcnn_resnet50_fpn_v2 : Faster R-CNN model with ResNet50 and FPN architecture

# step 1 : local checkpoint
CKPT_PATH = Path("detector_weights.pth") # pth : PyTorch model checkpoint file containing the trained weights
device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # Use GPU if available, otherwise use CPU
print(f"Using device: {device}")

# step 2 : Load Faster R-CNN and Cache/restore local weights
weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT # COCO_V1 pre-trained weights for Faster R-CNN with ResNet50 and FPN
# COCO : Common Objects in Context, a large-scale dataset for object detection, segmentation, and captioning tasks.
model = fasterrcnn_resnet50_fpn_v2(weights=weights).to(device) # Load Faster R-CNN model with pre-trained weights
if CKPT_PATH.exists():
    # restore local checkpoint if available
    model.load_state_dict(torch.load(CKPT_PATH, map_location=device)) # Load local checkpoint if available
else:
    # persist pre-trained weights to local checkpoint
    torch.save(model.state_dict(), CKPT_PATH)

# step 3 : Set model to evaluation mode
model.eval() # Set the model to evaluation mode for inference
preprocess = weights.transforms() # Preprocessing transformations for the input image
Categories = weights.meta["categories"] # List of object categories in the COCO dataset


# step 4 : Define a function to perform object detection on an uploaded image
def detect_image(image_path:str,
                 out_path:str="detected.png", score_thresh:float=0.6):
    # open the image and convert it to 3-channel RGB format
    img = Image.open(image_path).convert("RGB") # Open the image and convert it to RGB format

    # PIL : Python Imaging Library, used for opening and manipulating images
    # convert PIL image to normalized tensor using the preprocessing transformations
    x = preprocess(img).to(device) # Move the preprocessed image tensor to the appropriate device (CPU or GPU)

    # Disable gradient tracking to save memory and speed up inference
    with torch.no_grad():
        # Perform object detection on the input image
        pred = model([x])[0] # Get predictions for the input image

    # Draw bounding boxes and labels on the image for detected objects above the score threshold
    draw = ImageDraw.Draw(img)
    hits = [] # Initialize a list to store detected object information

    # iterate over detected objects and draw bounding boxes and labels for those above the score threshold
    for box, label_id, score in zip(pred["boxes"], pred["labels"], pred["scores"]):
        s = float(score.item())
        if s < score_thresh:
            continue
        x1,y1,x2,y2 =[ float(v) for v in box.tolist()] # returns the coordinates of the bounding box as floats
        name = Categories[int(label_id.item())] # Get the category name for the detected object
        hits.append(
            (
                name,
                round(s, 3),
                [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            )
        )

        # Draw bounding box and label directly onto the image copy
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
        draw.text((x1, max(0.0, y1 - 14)), f"{name} {s:.2f}", fill="red")

    # Save annotated image to disk and return structured detections
    img.save(out_path)
    return hits

if __name__ == "__main__":
    # detection = detect_image("simple.jpg")
    detection = detect_image("image.png")
    print(detection)