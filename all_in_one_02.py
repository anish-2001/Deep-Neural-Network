"""First question"""
import argparse
import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
FEATURE_COLS = [
    "powerplay_runs",
    "powerplay_wickets",
    "death_over_economy",
    "dot_ball_pct",
    "boundary_rate",
    "dew_factor",
]
DEFAULT_CSV = Path(__file__).resolve().parent / "t20_match_outcomes.csv"


def set_seed(seed: int = SEED) -> torch.device:
    """Set NumPy/PyTorch seeds and return execution device."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}")
    return device


def load_and_split_data(
    csv_path: str | Path = DEFAULT_CSV,
    test_size: float = 0.25,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Load T20 match CSV, perform stratified 75/25 split, and fit StandardScaler
    strictly on X_train_raw before transforming both splits to float32.
    """
    df = pd.read_csv(csv_path)
    print(f"Dataset shape: {df.shape}")
    print(df.head())

    X = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y = df["match_won"].to_numpy(dtype=np.float32)

    # TODO 1 (Done): Stratified 75/25 split (test_size=test_size, stratify=y, random_state=seed)
    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )

    # TODO 2 (Done): Fit StandardScaler on X_train_raw only; transform both splits to float32
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_val = scaler.transform(X_val_raw).astype(np.float32)

    return X_train, X_val, y_train, y_val, scaler


def augment_tabular_data(
    X_data: np.ndarray,
    y_data: np.ndarray,
    copies: int = 4,
    noise_std: float = 0.12,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (X_aug, y_aug) with original rows plus `copies` Gaussian-jittered copies."""
    # TODO 3 (Done): Generate Gaussian noise copies with local RNG(seed), vstack X_data, tile y_data
    rng = np.random.default_rng(seed)
    X_list = [X_data]
    y_list = [y_data]
    for _ in range(copies):
        noise = rng.normal(loc=0.0, scale=noise_std, size=X_data.shape).astype(np.float32)
        X_list.append(X_data + noise)
        y_list.append(y_data)
    return np.vstack(X_list), np.concatenate(y_list)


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


class T20OutcomeNet(nn.Module):
    """Binary classifier (6 -> 32 -> 16 -> 1) returning raw logits."""

    def __init__(self, input_dim: int = 6):
        super().__init__()
        # TODO 4 (Done): Linear(input_dim,32) -> ReLU -> Dropout(0.30) -> Linear(32,16) -> Tanh -> Dropout(0.20) -> Linear(16,1)
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Dropout(p=0.30),
            nn.Linear(32, 16),
            nn.Tanh(),
            nn.Dropout(p=0.20),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def compute_weight_frobenius_norm(model: nn.Module) -> float:
    """Sum Frobenius norms of all weight tensors in model.named_parameters()."""
    # TODO 7 (Done): Compute total Frobenius norm across weight parameters
    return sum(
        torch.norm(param, p="fro").item()
        for name, param in model.named_parameters()
        if "weight" in name
    )


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 300,
    patience: int = 25,
    lr: float = 0.005,
    weight_decay: float = 1e-2,
) -> tuple[nn.Module, dict[str, list[float]], float]:
    """Train with BCEWithLogitsLoss, Adam (weight_decay), Frobenius logging, and early stopping."""
    criterion = nn.BCEWithLogitsLoss()
    # TODO 5 (Done): Adam optimizer with lr=lr and L2 weight_decay=weight_decay
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_loss = float("inf")
    best_weights = None
    epochs_no_improve = 0
    history = {"train_loss": [], "val_loss": [], "frobenius_norm": []}
    last_epoch = 0

    for epoch in range(1, epochs + 1):
        last_epoch = epoch
        model.train()
        running_train_loss = 0.0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            # TODO 6 (Done): zero_grad, forward, BCE loss, backward, step; accumulate weighted loss
            optimizer.zero_grad()
            logits = model(batch_X)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            running_train_loss += loss.item() * batch_X.size(0)

        avg_train_loss = running_train_loss / len(train_loader.dataset)

        model.eval()
        with torch.no_grad():
            val_X, val_y = next(iter(val_loader))
            avg_val_loss = criterion(model(val_X.to(device)), val_y.to(device)).item()

        frob_norm = compute_weight_frobenius_norm(model)
        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["frobenius_norm"].append(frob_norm)

        # TODO 8 (Done): Early stopping — copy best weights on improvement (> 1e-4), else increment counter and break at `patience`
        if avg_val_loss < best_val_loss - 1e-4:
            best_val_loss = avg_val_loss
            best_weights = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    if best_weights is not None:
        model.load_state_dict(best_weights)
    print(f"Training finished at epoch {last_epoch} | Best Validation Loss: {best_val_loss:.4f}")
    return model, history, best_val_loss


def evaluate_and_infer(
    model: nn.Module,
    scaler: StandardScaler,
    X_val: np.ndarray,
    y_val: np.ndarray,
    history: dict[str, list[float]],
    device: torch.device,
    unseen_match: list[float],
    thresholds: tuple[float, ...] = (0.3, 0.5, 0.7),
    show_plots: bool = True,
) -> None:
    """Plot curves, compute validation ROC-AUC and threshold accuracies, plot CM, score unseen match."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].plot(history["train_loss"], label="Train Loss (Augmented)")
    axes[0].plot(history["val_loss"], label="Validation Loss")
    axes[0].set_title("Binary Cross-Entropy Loss vs. Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(history["frobenius_norm"], color="purple", label="Frobenius Norm")
    axes[1].set_title("Total Weight Frobenius Norm (L2 Regularization)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Frobenius Norm")
    axes[1].legend()
    plt.tight_layout()
    if show_plots:
        plt.show()
    else:
        plt.close(fig)

    model.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(model(torch.from_numpy(X_val).to(device))).cpu().numpy().ravel()

    print(f"Validation ROC-AUC Score: {roc_auc_score(y_val, val_probs):.4f}\n")

    # TODO 9 (Done): Print accuracy for thresholds [0.3, 0.5, 0.7], classification report, and plot confusion matrix at 0.5
    for thresh in thresholds:
        preds = (val_probs >= thresh).astype(int)
        print(f"Threshold = {thresh:.1f} | Validation Accuracy = {accuracy_score(y_val, preds):.2%}")

    final_preds = (val_probs >= 0.5).astype(int)
    print("\nClassification Report (Threshold = 0.5):")
    print(classification_report(y_val, final_preds, target_names=["Loss (0)", "Win (1)"]))

    cm = confusion_matrix(y_val, final_preds)
    fig_cm = plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Loss (0)", "Win (1)"],
        yticklabels=["Loss (0)", "Win (1)"],
    )
    plt.title("Confusion Matrix (Threshold = 0.5)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    if show_plots:
        plt.show()
    else:
        plt.close(fig_cm)

    # TODO 10 (Done): Scale unseen_match using scaler, run sigmoid inference, and print win probability
    unseen_arr = np.array([unseen_match], dtype=np.float32)
    unseen_scaled = scaler.transform(unseen_arr).astype(np.float32)
    with torch.no_grad():
        win_prob = torch.sigmoid(model(torch.from_numpy(unseen_scaled).to(device))).item()
    print(f"Unseen Match Win Probability: {win_prob:.2%} -> Prediction: {'WIN' if win_prob >= 0.5 else 'LOSS'}")


def main(show_plots: bool = True) -> None:
    device = set_seed(SEED)
    X_train, X_val, y_train, y_val, scaler = load_and_split_data(DEFAULT_CSV)
    X_train_aug, y_train_aug = augment_tabular_data(X_train, y_train, copies=4, noise_std=0.12, seed=SEED)
    print(f"Original Train Size: {len(X_train)} | Augmented Train Size: {len(X_train_aug)}")

    train_loader, val_loader = build_dataloaders(X_train_aug, y_train_aug, X_val, y_val, batch_size=16)

    model = T20OutcomeNet(input_dim=len(FEATURE_COLS)).to(device)
    print(model)
    model, history, _ = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=300,
        patience=25,
        lr=0.005,
        weight_decay=1e-2,
    )

    unseen_match = [57.0, 1.0, 8.4, 43.5, 2.3, 0.35]
    evaluate_and_infer(
        model=model,
        scaler=scaler,
        X_val=X_val,
        y_val=y_val,
        history=history,
        device=device,
        unseen_match=unseen_match,
        thresholds=(0.3, 0.5, 0.7),
        show_plots=show_plots,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="T20 Match Outcome Predictor (PyTorch)")
    parser.add_argument("--no-show", action="store_true", help="Skip blocking matplotlib plt.show() windows.")
    args = parser.parse_args()
    main(show_plots=not args.no_show)

####################################################################################################################################################################################################################################################################################################################
####################################################################################################################################################################################################################################################################################################################
####################################################################################################################################################################################################################################################################################################################
####################################################################################################################################################################################################################################################################################################################
####################################################################################################################################################################################################################################################################################################################


"""Second Question"""
import argparse
import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
FEATURE_COLS = [
    "cpu_util_pct",
    "p99_latency_ms",
    "error_rate_pct",
    "queue_depth",
    "gc_pause_ms",
    "deploy_churn_idx",
]
DEFAULT_CSV = Path(__file__).resolve().parent / "cloud_sla_breaches.csv"


def set_seed(seed: int = SEED) -> torch.device:
    """Set NumPy/PyTorch seeds and return execution device."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    return device


def load_and_split_data(
    csv_path: str | Path = DEFAULT_CSV,
    test_size: float = 0.24,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Load telemetry CSV, perform stratified 76/24 split, and fit StandardScaler
    strictly on X_train_raw before transforming both splits to float32.
    """
    df = pd.read_csv(csv_path)
    X = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y = df["sla_breached"].to_numpy(dtype=np.float32)

    # TODO 1 (Done): Stratified 76/24 split (test_size=test_size, stratify=y, random_state=seed)
    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )

    # TODO 2 (Done): Fit StandardScaler on X_train_raw only; transform both splits to float32
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_val = scaler.transform(X_val_raw).astype(np.float32)

    return X_train, X_val, y_train, y_val, scaler


def augment_train_data(
    X_arr: np.ndarray,
    y_arr: np.ndarray,
    copies: int = 3,
    noise_std: float = 0.10,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (X_aug, y_aug) with original rows plus `copies` Gaussian-jittered copies."""
    # TODO 3 (Done): Generate Gaussian noise copies with local RNG(seed), vstack X_arr, tile y_arr
    rng = np.random.default_rng(seed)
    X_list = [X_arr]
    y_list = [y_arr]
    for _ in range(copies):
        noise = rng.normal(loc=0.0, scale=noise_std, size=X_arr.shape).astype(np.float32)
        X_list.append(X_arr + noise)
        y_list.append(y_arr)
    return np.vstack(X_list), np.concatenate(y_list)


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
        # TODO 4 (Done): Linear(in_features,24) -> ReLU -> Dropout(0.25) -> Linear(24,12) -> Tanh -> Dropout(0.15) -> Linear(12,1)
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
    # TODO 7 (Done): Compute total Frobenius norm across weight parameters
    return sum(
        torch.norm(param, p="fro").item()
        for name, param in model.named_parameters()
        if "weight" in name
    )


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
    # TODO 5 (Done): Adam optimizer with lr=lr and L2 weight_decay=weight_decay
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
            # TODO 6 (Done): zero_grad, forward, BCE loss, backward, step; accumulate weighted loss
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

        # TODO 8 (Done): Early stopping — copy best weights on improvement (> 1e-4), else increment `stale` and break at `patience`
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
    show_plots: bool = True,
) -> None:
    """Plot curves, compute validation ROC-AUC and threshold accuracies, plot CM, score unseen window."""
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
    if show_plots:
        plt.show()
    else:
        plt.close(fig)

    model.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(model(torch.from_numpy(X_val).to(device))).cpu().numpy().ravel()

    print(f"ROC-AUC: {roc_auc_score(y_val, val_probs):.4f}")

    # TODO 9 (Done): Print accuracy for thresholds [0.3, 0.5, 0.7] and plot confusion matrix at 0.5
    for thresh in thresholds:
        preds = (val_probs >= thresh).astype(int)
        print(f"Threshold {thresh:.1f} -> Accuracy: {accuracy_score(y_val, preds):.2%}")

    cm = confusion_matrix(y_val, (val_probs >= 0.5).astype(int))
    fig_cm = plt.figure(figsize=(4.5, 3.8))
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
    if show_plots:
        plt.show()
    else:
        plt.close(fig_cm)

    # TODO 10 (Done): Scale unseen_window using scaler, run sigmoid inference, and print breach probability
    unseen_arr = np.array([unseen_window], dtype=np.float32)
    unseen_scaled = scaler.transform(unseen_arr).astype(np.float32)
    with torch.no_grad():
        breach_prob = torch.sigmoid(model(torch.from_numpy(unseen_scaled).to(device))).item()
    print(f"Unseen Window Breach Probability: {breach_prob:.2%} -> {'BREACH' if breach_prob >= 0.5 else 'HEALTHY'}")


def main(show_plots: bool = True) -> None:
    device = set_seed(SEED)
    X_train, X_val, y_train, y_val, scaler = load_and_split_data(DEFAULT_CSV)
    X_train_aug, y_train_aug = augment_train_data(X_train, y_train, copies=3, noise_std=0.10, seed=SEED)
    print(f"Original Train: {len(X_train)} | Augmented Train: {len(X_train_aug)} | Val: {len(X_val)}")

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
        show_plots=show_plots,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Microservice SLA Breach Predictor (PyTorch)")
    parser.add_argument("--no-show", action="store_true", help="Skip blocking matplotlib plt.show() windows.")
    args = parser.parse_args()
    main(show_plots=not args.no_show)


####################################################################################################################################################################################################################################################################################################################
####################################################################################################################################################################################################################################################################################################################
####################################################################################################################################################################################################################################################################################################################
####################################################################################################################################################################################################################################################################################################################
####################################################################################################################################################################################################################################################################################################################


"""Fourth Question: The battery one"""
import argparse
import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
FEATURE_COLS = [
    "cell_v_max",
    "temp_delta_c",
    "ir_mohm",
    "c_rate_chg",
    "soc_pct",
    "cool_flow_lpm",
]
DEFAULT_CSV = Path(__file__).resolve().parent / "battery_pack_events.csv"


def set_seed(seed: int = SEED) -> torch.device:
    """Set NumPy/PyTorch seeds and return execution device."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    return device


def load_and_split_data(
    csv_path: str | Path = DEFAULT_CSV,
    test_size: float = 0.25,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Load battery pack CSV, perform stratified 75/25 split, and fit StandardScaler
    strictly on X_tr_raw before transforming both splits to float32.
    """
    df = pd.read_csv(csv_path)
    X = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y = df["thermal_alert"].to_numpy(dtype=np.float32)

    # TODO 1 (Done): Stratified 75/25 split (test_size=test_size, stratify=y, random_state=seed)
    X_tr_raw, X_va_raw, y_train, y_val = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )

    # TODO 2 (Done): Fit StandardScaler on X_tr_raw only; transform both splits to float32
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_tr_raw).astype(np.float32)
    X_val = scaler.transform(X_va_raw).astype(np.float32)

    return X_train, X_val, y_train, y_val, scaler


def augment_pack_fold(
    X_arr: np.ndarray,
    y_arr: np.ndarray,
    replicas: int = 4,
    sigma: float = 0.11,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (X_aug, y_aug) with original rows plus `replicas` Gaussian-jittered copies."""
    # TODO 3 (Done): Generate Gaussian noise copies with local RNG(seed), vstack X_arr, tile y_arr
    rng = np.random.default_rng(seed)
    xs, ys = [X_arr], [y_arr]
    for _ in range(replicas):
        xs.append(X_arr + rng.normal(0.0, sigma, size=X_arr.shape).astype(np.float32))
        ys.append(y_arr)
    return np.vstack(xs), np.concatenate(ys)


def build_dataloaders(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    batch_size: int = 14,
) -> tuple[DataLoader, DataLoader]:
    """Wrap augmented training split and untouched validation split in DataLoaders."""
    tr_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_tr.astype(np.float32)),
            torch.from_numpy(y_tr.astype(np.float32)).unsqueeze(1),
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    va_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_val.astype(np.float32)),
            torch.from_numpy(y_val.astype(np.float32)).unsqueeze(1),
        ),
        batch_size=len(X_val),
        shuffle=False,
    )
    return tr_loader, va_loader


class BatteryRiskNet(nn.Module):
    """Binary classifier (6 -> 32 -> 16 -> 1) returning raw logits."""

    def __init__(self, d_in: int = 6):
        super().__init__()
        # TODO 4 (Done): Linear(d_in,32) -> Tanh -> Dropout(0.30) -> Linear(32,16) -> ReLU -> Dropout(0.20) -> Linear(16,1)
        self.net = nn.Sequential(
            nn.Linear(d_in, 32),
            nn.Tanh(),
            nn.Dropout(0.30),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def compute_weight_frobenius_norm(model: nn.Module) -> float:
    """Sum Frobenius norms of all weight tensors in model.named_parameters()."""
    # TODO 7 (Done): Compute total Frobenius norm across weight parameters
    return sum(
        torch.norm(p, p="fro").item()
        for n, p in model.named_parameters()
        if "weight" in n
    )


def train_model(
    model: nn.Module,
    tr_loader: DataLoader,
    va_loader: DataLoader,
    device: torch.device,
    max_epochs: int = 350,
    patience: int = 28,
    min_delta: float = 1e-4,
    lr: float = 2.5e-3,
    weight_decay: float = 1.5e-2,
) -> tuple[nn.Module, dict[str, list[float]], float]:
    """Train with BCEWithLogitsLoss, Adam (weight_decay), Frobenius logging, and early stopping."""
    loss_fn = nn.BCEWithLogitsLoss()
    # TODO 5 (Done): Adam optimizer with lr=lr and L2 weight_decay=weight_decay
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val, best_sd, wait = float("inf"), None, 0
    hist = {"tr": [], "va": [], "frob": []}

    for ep in range(1, max_epochs + 1):
        model.train()
        tr_sum = 0.0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            # TODO 6 (Done): zero_grad, forward, BCE loss, backward, step; accumulate weighted loss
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

        frob = compute_weight_frobenius_norm(model)
        hist["tr"].append(tr_loss)
        hist["va"].append(va_loss)
        hist["frob"].append(frob)

        # TODO 8 (Done): Early stopping — copy best state_dict on improvement (> min_delta), else increment `wait` and break at `patience`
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
    return model, hist, best_val


def evaluate_and_infer(
    model: nn.Module,
    scaler: StandardScaler,
    X_val: np.ndarray,
    y_val: np.ndarray,
    hist: dict[str, list[float]],
    device: torch.device,
    probe_raw: list[float],
    thresholds: tuple[float, ...] = (0.3, 0.5, 0.7),
    show_plots: bool = True,
) -> None:
    """Plot curves, compute validation ROC-AUC and threshold accuracies, plot CM, score unseen probe."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(hist["tr"], label="train")
    ax1.plot(hist["va"], label="val")
    ax1.set_title("BCE Loss")
    ax1.legend()
    ax2.plot(hist["frob"], color="darkorange", label="frob")
    ax2.set_title("Weight Frobenius Norm")
    ax2.legend()
    plt.tight_layout()
    if show_plots:
        plt.show()
    else:
        plt.close(fig)

    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.from_numpy(X_val).to(device))).cpu().numpy().ravel()

    print(f"ROC-AUC: {roc_auc_score(y_val, probs):.4f}")

    # TODO 9 (Done): Print accuracy for thresholds [0.3, 0.5, 0.7] and plot confusion matrix at 0.5
    for t in thresholds:
        print(f"thr={t:.1f} acc={accuracy_score(y_val, (probs >= t).astype(int)):.2%}")

    cm = confusion_matrix(y_val, (probs >= 0.5).astype(int))
    fig_cm = plt.figure(figsize=(4.5, 3.8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["0", "1"], yticklabels=["0", "1"])
    plt.title("Confusion Matrix (thr=0.5)")
    plt.xlabel("Pred")
    plt.ylabel("True")
    plt.tight_layout()
    if show_plots:
        plt.show()
    else:
        plt.close(fig_cm)

    # TODO 10 (Done): Scale probe_raw using scaler, run sigmoid inference, and print thermal alert probability
    probe = scaler.transform(np.array([probe_raw], dtype=np.float32)).astype(np.float32)
    with torch.no_grad():
        p_alert = torch.sigmoid(model(torch.from_numpy(probe).to(device))).item()
    print(f"probe p(alert)={p_alert:.2%} -> {int(p_alert >= 0.5)}")


def main(show_plots: bool = True) -> None:
    device = set_seed(SEED)
    X_train, X_val, y_train, y_val, scaler = load_and_split_data(DEFAULT_CSV)
    X_tr, y_tr = augment_pack_fold(X_train, y_train, replicas=4, sigma=0.11, seed=SEED)
    tr_loader, va_loader = build_dataloaders(X_tr, y_tr, X_val, y_val, batch_size=14)

    model = BatteryRiskNet(d_in=len(FEATURE_COLS)).to(device)
    model, hist, _ = train_model(
        model=model,
        tr_loader=tr_loader,
        va_loader=va_loader,
        device=device,
        max_epochs=350,
        patience=28,
        min_delta=1e-4,
        lr=2.5e-3,
        weight_decay=1.5e-2,
    )

    probe_raw = [4.24, 14.5, 38.0, 1.4, 88.0, 2.1]
    evaluate_and_infer(
        model=model,
        scaler=scaler,
        X_val=X_val,
        y_val=y_val,
        hist=hist,
        device=device,
        probe_raw=probe_raw,
        thresholds=(0.3, 0.5, 0.7),
        show_plots=show_plots,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Thermal Cell Risk Predictor (PyTorch)")
    parser.add_argument("--no-show", action="store_true", help="Skip blocking matplotlib plt.show() windows.")
    args = parser.parse_args()
    main(show_plots=not args.no_show)


####################################################################################################################################################################################################################################################################################################################
####################################################################################################################################################################################################################################################################################################################
####################################################################################################################################################################################################################################################################################################################
####################################################################################################################################################################################################################################################################################################################
####################################################################################################################################################################################################################################################################################################################


"""Third Question: Grid/ Voltage one"""
import argparse
import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
FEATURE_COLS = [
    "v_rms_pu",
    "thd_pct",
    "harm_5_pct",
    "load_mw",
    "pf_lag",
    "xfmr_temp_c",
]
DEFAULT_CSV = Path(__file__).resolve().parent / "grid_sag_events.csv"


def set_seed(seed: int = SEED) -> torch.device:
    """Set NumPy/PyTorch seeds and return execution device."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    return device


def load_and_split_data(
    csv_path: str | Path = DEFAULT_CSV,
    test_size: float = 0.25,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Load grid sag CSV, perform stratified 75/25 split, and fit StandardScaler
    strictly on X_tr_raw before transforming both splits to float32.
    """
    df = pd.read_csv(csv_path)
    X = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y = df["sag_event"].to_numpy(dtype=np.float32)

    # TODO 1 (Done): Stratified 75/25 split (test_size=test_size, stratify=y, random_state=seed)
    X_tr_raw, X_va_raw, y_train, y_val = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )

    # TODO 2 (Done): Fit StandardScaler on X_tr_raw only; transform both splits to float32
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_tr_raw).astype(np.float32)
    X_val = scaler.transform(X_va_raw).astype(np.float32)

    return X_train, X_val, y_train, y_val, scaler


def jitter_fold(
    X_arr: np.ndarray,
    y_arr: np.ndarray,
    replicas: int = 4,
    sigma: float = 0.09,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (X_aug, y_aug) with original rows plus `replicas` Gaussian-jittered copies."""
    # TODO 3 (Done): Generate Gaussian noise copies with local RNG(seed), vstack X_arr, tile y_arr
    rng = np.random.default_rng(seed)
    xs, ys = [X_arr], [y_arr]
    for _ in range(replicas):
        xs.append(X_arr + rng.normal(0.0, sigma, size=X_arr.shape).astype(np.float32))
        ys.append(y_arr)
    return np.vstack(xs), np.concatenate(ys)


def build_dataloaders(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    batch_size: int = 12,
) -> tuple[DataLoader, DataLoader]:
    """Wrap augmented training split and untouched validation split in DataLoaders."""
    tr_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_tr.astype(np.float32)),
            torch.from_numpy(y_tr.astype(np.float32)).unsqueeze(1),
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    va_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_val.astype(np.float32)),
            torch.from_numpy(y_val.astype(np.float32)).unsqueeze(1),
        ),
        batch_size=len(X_val),
        shuffle=False,
    )
    return tr_loader, va_loader


class GridSagNet(nn.Module):
    """Binary classifier (6 -> 36 -> 18 -> 1) returning raw logits."""

    def __init__(self, d_in: int = 6):
        super().__init__()
        # TODO 4 (Done): Linear(d_in,36) -> ReLU -> Dropout(0.35) -> Linear(36,18) -> Tanh -> Dropout(0.20) -> Linear(18,1)
        self.net = nn.Sequential(
            nn.Linear(d_in, 36),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(36, 18),
            nn.Tanh(),
            nn.Dropout(0.20),
            nn.Linear(18, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def compute_weight_frobenius_norm(model: nn.Module) -> float:
    """Sum Frobenius norms of all weight tensors in model.named_parameters()."""
    # TODO 7 (Done): Compute total Frobenius norm across weight parameters
    return sum(
        torch.norm(p, p="fro").item()
        for n, p in model.named_parameters()
        if "weight" in n
    )


def train_model(
    model: nn.Module,
    tr_loader: DataLoader,
    va_loader: DataLoader,
    device: torch.device,
    max_epochs: int = 350,
    patience: int = 30,
    min_delta: float = 1e-4,
    lr: float = 3e-3,
    weight_decay: float = 2e-2,
) -> tuple[nn.Module, dict[str, list[float]], float]:
    """Train with BCEWithLogitsLoss, Adam (weight_decay), Frobenius logging, and early stopping."""
    loss_fn = nn.BCEWithLogitsLoss()
    # TODO 5 (Done): Adam optimizer with lr=lr and L2 weight_decay=weight_decay
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val, best_sd, wait = float("inf"), None, 0
    hist = {"tr": [], "va": [], "frob": []}

    for ep in range(1, max_epochs + 1):
        model.train()
        tr_sum = 0.0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            # TODO 6 (Done): zero_grad, forward, BCE loss, backward, step; accumulate weighted loss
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

        frob = compute_weight_frobenius_norm(model)
        hist["tr"].append(tr_loss)
        hist["va"].append(va_loss)
        hist["frob"].append(frob)

        # TODO 8 (Done): Early stopping — copy best state_dict on improvement (> min_delta), else increment `wait` and break at `patience`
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
    return model, hist, best_val


def evaluate_and_infer(
    model: nn.Module,
    scaler: StandardScaler,
    X_val: np.ndarray,
    y_val: np.ndarray,
    hist: dict[str, list[float]],
    device: torch.device,
    probe_raw: list[float],
    thresholds: tuple[float, ...] = (0.25, 0.5, 0.75),
    show_plots: bool = True,
) -> None:
    """Plot curves, compute validation ROC-AUC and threshold accuracies, plot CM, score unseen probe."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(hist["tr"], label="train")
    ax1.plot(hist["va"], label="val")
    ax1.set_title("BCE Loss")
    ax1.legend()
    ax2.plot(hist["frob"], color="teal", label="frob")
    ax2.set_title("Weight Frobenius Norm")
    ax2.legend()
    plt.tight_layout()
    if show_plots:
        plt.show()
    else:
        plt.close(fig)

    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.from_numpy(X_val).to(device))).cpu().numpy().ravel()

    print(f"ROC-AUC: {roc_auc_score(y_val, probs):.4f}")

    # TODO 9 (Done): Print accuracy for thresholds [0.25, 0.5, 0.75] and plot confusion matrix at 0.5
    for t in thresholds:
        print(f"thr={t:.2f} acc={accuracy_score(y_val, (probs >= t).astype(int)):.2%}")

    cm = confusion_matrix(y_val, (probs >= 0.5).astype(int))
    fig_cm = plt.figure(figsize=(4.5, 3.8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["0", "1"], yticklabels=["0", "1"])
    plt.title("Confusion Matrix (thr=0.5)")
    plt.xlabel("Pred")
    plt.ylabel("True")
    plt.tight_layout()
    if show_plots:
        plt.show()
    else:
        plt.close(fig_cm)

    # TODO 10 (Done): Scale probe_raw using scaler, run sigmoid inference, and print sag probability
    probe = scaler.transform(np.array([probe_raw], dtype=np.float32)).astype(np.float32)
    with torch.no_grad():
        p_sag = torch.sigmoid(model(torch.from_numpy(probe).to(device))).item()
    print(f"probe p(sag)={p_sag:.2%} -> {int(p_sag >= 0.5)}")


def main(show_plots: bool = True) -> None:
    device = set_seed(SEED)
    X_train, X_val, y_train, y_val, scaler = load_and_split_data(DEFAULT_CSV)
    X_tr, y_tr = jitter_fold(X_train, y_train, replicas=4, sigma=0.09, seed=SEED)
    tr_loader, va_loader = build_dataloaders(X_tr, y_tr, X_val, y_val, batch_size=12)

    model = GridSagNet(d_in=len(FEATURE_COLS)).to(device)
    model, hist, _ = train_model(
        model=model,
        tr_loader=tr_loader,
        va_loader=va_loader,
        device=device,
        max_epochs=350,
        patience=30,
        min_delta=1e-4,
        lr=3e-3,
        weight_decay=2e-2,
    )

    probe_raw = [0.91, 6.2, 3.8, 142.0, 0.86, 79.0]
    evaluate_and_infer(
        model=model,
        scaler=scaler,
        X_val=X_val,
        y_val=y_val,
        hist=hist,
        device=device,
        probe_raw=probe_raw,
        thresholds=(0.25, 0.5, 0.75),
        show_plots=show_plots,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Grid Voltage Sag Classifier (PyTorch)")
    parser.add_argument("--no-show", action="store_true", help="Skip blocking matplotlib plt.show() windows.")
    args = parser.parse_args()
    main(show_plots=not args.no_show)


####################################################################################################################################################################################################################################################################################################################
####################################################################################################################################################################################################################################################################################################################
####################################################################################################################################################################################################################################################################################################################
####################################################################################################################################################################################################################################################################################################################
####################################################################################################################################################################################################################################################################################################################


"""Fifth Question: The image/ CNN one"""
from PIL import Image, ImageDraw

img = Image.new("RGB", (640, 480), color=(235, 238, 242))
draw = ImageDraw.Draw(img)

# Simulated "table" surface and two distinct blocks for a quick I/O check
draw.rectangle([40, 320, 600, 440], fill=(160, 120, 85), outline=(90, 60, 35), width=4)
draw.rectangle([110, 190, 290, 320], fill=(70, 130, 180), outline=(30, 60, 100), width=4)
draw.ellipse([370, 220, 490, 320], fill=(220, 90, 70), outline=(120, 30, 20), width=4)

img.save("simple.jpg", quality=92)
print("Saved simple.jpg")

#####################################################################################################################################################################################################################################################################################################################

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

####################################################################################################################################################################################################################################################################################################################
####################################################################################################################################################################################################################################################################################################################
####################################################################################################################################################################################################################################################################################################################
####################################################################################################################################################################################################################################################################################################################
####################################################################################################################################################################################################################################################################################################################

'''
Model Saving & Loading Pipeline (Joblib + PyTorch):
- Joblib  : Best for scikit-learn estimators, preprocessing pipelines, and classical ML models.
- PyTorch : Best for neural networks; saves `state_dict` (weights) + optional training metadata
            (optimizer state, epoch, loss) to a `.pth` / `.pt` checkpoint file.
'''

from pathlib import Path
import joblib
import torch


# ---------------------------------------------------------------------------
# 1. Joblib Pipeline (Scikit-Learn / Classical ML)
# ---------------------------------------------------------------------------
def save_joblib_model(model, path: str = "model.joblib", compress: int = 3) -> Path:
    """Save a scikit-learn model or Pipeline to disk using joblib."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_path, compress=compress)
    print(f"Saved joblib model to {out_path}")
    return out_path


def load_joblib_model(path: str = "model.joblib"):
    """Load a scikit-learn model or Pipeline from a joblib file."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Joblib model not found: {in_path}")
    return joblib.load(in_path)


def joblib_model_pipeline(
    model,
    X_train,
    y_train,
    X_test=None,
    save_path: str = "model.joblib",
):
    """General pipeline: fit model -> save with joblib -> reload -> predict."""
    model.fit(X_train, y_train)
    save_joblib_model(model, path=save_path)
    loaded_model = load_joblib_model(path=save_path)
    preds = loaded_model.predict(X_test) if X_test is not None else None
    return loaded_model, preds


# ---------------------------------------------------------------------------
# 2. PyTorch Pipeline (Deep Learning Checkpoints)
# ---------------------------------------------------------------------------
def save_pytorch_model(
    model: torch.nn.Module,
    path: str = "model.pth",
    optimizer: torch.optim.Optimizer = None,
    epoch: int = None,
    loss: float = None,
) -> Path:
    """Save a PyTorch model's state_dict (and optional training state) to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "epoch": epoch,
        "loss": loss,
    }
    torch.save(checkpoint, out_path)
    print(f"Saved PyTorch checkpoint to {out_path}")
    return out_path


def load_pytorch_model(
    model: torch.nn.Module,
    path: str = "model.pth",
    optimizer: torch.optim.Optimizer = None,
    device: torch.device = None,
):
    """Load a PyTorch checkpoint into an initialized model (and optional optimizer)."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"PyTorch checkpoint not found: {in_path}")
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(in_path, map_location=device, weights_only=True)
    # Support both full checkpoint dicts and raw state_dict files
    state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.to(device)

    if optimizer is not None and isinstance(checkpoint, dict) and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    model.eval()
    return model, checkpoint


def pytorch_model_pipeline(
    model: torch.nn.Module,
    sample_input: torch.Tensor,
    save_path: str = "model.pth",
    optimizer: torch.optim.Optimizer = None,
    epoch: int = None,
    loss: float = None,
):
    """General pipeline: save PyTorch checkpoint -> reload -> run inference."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_pytorch_model(model, path=save_path, optimizer=optimizer, epoch=epoch, loss=loss)
    loaded_model, checkpoint = load_pytorch_model(model, path=save_path, optimizer=optimizer, device=device)

    with torch.no_grad():
        output = loaded_model(sample_input.to(device))
    return loaded_model, checkpoint, output


# Example usage:
# --- Joblib ---
# from sklearn.pipeline import make_pipeline
# from sklearn.preprocessing import StandardScaler
# from sklearn.linear_model import LogisticRegression
# pipe = make_pipeline(StandardScaler(), LogisticRegression())
# loaded_pipe, preds = joblib_model_pipeline(pipe, X_train, y_train, X_test, save_path="clf.joblib")
#
# --- PyTorch ---
# net = torch.nn.Sequential(torch.nn.Linear(10, 32), torch.nn.ReLU(), torch.nn.Linear(32, 2))
# x_sample = torch.randn(1, 10)
# loaded_net, ckpt, out = pytorch_model_pipeline(net, x_sample, save_path="net.pth", epoch=10, loss=0.05)
