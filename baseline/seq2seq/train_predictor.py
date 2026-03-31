import argparse
import random
from pathlib import Path
from typing import Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset
# --------------------------------------------------------------------------------------
# Data preparation
# --------------------------------------------------------------------------------------
class DetectionSequenceBuilder:
    def __init__(
        self,
        data_dir: Path,
        sequence_length: int,
        prediction_horizon: int,
        min_sequence_length: int | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        self.total_length = sequence_length + prediction_horizon
        self.min_sequence_length = min_sequence_length or self.total_length
        self.feature_scaler = StandardScaler()
        self.target_scaler = StandardScaler()
    def build(self) -> Dict[str, np.ndarray]:
        csv_files = sorted(self.data_dir.glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(
                f"No CSV files were found in {self.data_dir}. "
                "Expected YOLO detection exports in this directory."
            )
        raw_sequences: List[np.ndarray] = []
        raw_targets: List[np.ndarray] = []
        decoder_inits: List[np.ndarray] = []
        total_segments = 0
        for csv_file in csv_files:
            df = pd.read_csv(csv_file)
            if "detected" not in df.columns:
                continue
            detections = df[df["detected"] == 1].copy()
            detections.sort_values("frame", inplace=True)
            segments = self._split_segments(detections)
            total_segments += len(segments)
            for segment in segments:
                if len(segment) < self.min_sequence_length:
                    continue
                coords = segment[["cx", "cy"]].to_numpy(dtype=np.float32)
                velocities = np.vstack(
                    [np.zeros((1, 2), dtype=np.float32), np.diff(coords, axis=0)]
                )
                features = np.concatenate([coords, velocities], axis=1)
                for start in range(0, len(segment) - self.total_length + 1):
                    input_slice = features[start : start + self.sequence_length]
                    target_slice = coords[
                        start + self.sequence_length : start + self.total_length
                    ]
                    decoder_init = coords[start + self.sequence_length - 1]
                    raw_sequences.append(input_slice)
                    raw_targets.append(target_slice)
                    decoder_inits.append(decoder_init)
        if not raw_sequences:
            raise ValueError(
                "No valid sequences were created. "
                "Check that CSVs contain enough consecutive frames with detected == 1."
            )
        sequences = np.stack(raw_sequences).astype(np.float32)
        targets = np.stack(raw_targets).astype(np.float32)
        decoder_arr = np.stack(decoder_inits).astype(np.float32)
        self._fit_and_transform(sequences, targets, decoder_arr)
        print(
            f"Prepared {len(sequences)} training samples "
            f"from {len(csv_files)} CSVs ({total_segments} contiguous segments)."
        )
        return {
            "sequences": sequences,
            "decoder_inits": decoder_arr,
            "targets": targets,
            "feature_scaler": self.feature_scaler,
            "target_scaler": self.target_scaler,
        }
    def _split_segments(self, detections: pd.DataFrame) -> List[pd.DataFrame]:
        if detections.empty:
            return []
        # Whenever frame difference != 1 we start a new segment.
        segment_ids = (detections["frame"].diff().fillna(1) != 1).cumsum()
        return [segment for _, segment in detections.groupby(segment_ids)]
    def _fit_and_transform(
        self,
        sequences: np.ndarray,
        targets: np.ndarray,
        decoder_arr: np.ndarray,
    ) -> None:
        feature_dim = sequences.shape[-1]
        seq_flat = sequences.reshape(-1, feature_dim)
        tgt_flat = targets.reshape(-1, 2)
        self.feature_scaler.fit(seq_flat)
        self.target_scaler.fit(tgt_flat)
        sequences[:] = (
            self.feature_scaler.transform(seq_flat).reshape(sequences.shape)
        )
        targets[:] = self.target_scaler.transform(tgt_flat).reshape(targets.shape)
        decoder_arr[:] = self.target_scaler.transform(decoder_arr)
class BallSequenceDataset(Dataset):
    """Simple wrapper so the DataLoader can return (encoder, decoder_init, targets)."""
    def __init__(
        self,
        sequences: np.ndarray,
        decoder_inits: np.ndarray,
        targets: np.ndarray,
    ) -> None:
        self.sequences = torch.from_numpy(sequences).float()
        self.decoder_inits = torch.from_numpy(decoder_inits).float()
        self.targets = torch.from_numpy(targets).float()
    def __len__(self) -> int:
        return len(self.sequences)
    def __getitem__(self, idx: int):
        return (
            self.sequences[idx],
            self.decoder_inits[idx],
            self.targets[idx],
        )
# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------
class BallSeq2Seq(nn.Module):
    """Encoder-decoder LSTM that predicts future (cx, cy) positions."""
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        prediction_horizon: int,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.prediction_horizon = prediction_horizon
        self.encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.decoder = nn.LSTM(
            input_size=2,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )
    def forward(
        self,
        encoder_inputs: torch.Tensor,
        decoder_init: torch.Tensor,
        target_sequence: torch.Tensor | None = None,
        teacher_forcing_ratio: float = 0.0,
    ) -> torch.Tensor:
        batch = encoder_inputs.size(0)
        _, (hidden, cell) = self.encoder(encoder_inputs)
        decoder_input = decoder_init.unsqueeze(1)  # (B, 1, 2)
        outputs: List[torch.Tensor] = []
        for step in range(self.prediction_horizon):
            decoder_out, (hidden, cell) = self.decoder(decoder_input, (hidden, cell))
            prediction = self.head(decoder_out[:, -1, :])
            outputs.append(prediction)
            if (
                self.training
                and target_sequence is not None
                and random.random() < teacher_forcing_ratio
            ):
                decoder_input = target_sequence[:, step, :].unsqueeze(1)
            else:
                decoder_input = prediction.unsqueeze(1)
        return torch.stack(outputs, dim=1)
# --------------------------------------------------------------------------------------
# Training utilities
# --------------------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
def train_one_epoch(
    model: BallSeq2Seq,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    teacher_forcing_ratio: float,
) -> float:
    model.train()
    total_loss = 0.0
    for sequences, decoder_inits, targets in loader:
        sequences = sequences.to(device)
        decoder_inits = decoder_inits.to(device)
        targets = targets.to(device)
        optimizer.zero_grad()
        predictions = model(
            sequences,
            decoder_inits,
            target_sequence=targets,
            teacher_forcing_ratio=teacher_forcing_ratio,
        )
        loss = criterion(predictions, targets)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / max(len(loader), 1)
def evaluate(
    model: BallSeq2Seq,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    preds: List[np.ndarray] = []
    targets_all: List[np.ndarray] = []
    with torch.no_grad():
        for sequences, decoder_inits, targets in loader:
            sequences = sequences.to(device)
            decoder_inits = decoder_inits.to(device)
            targets = targets.to(device)
            predictions = model(sequences, decoder_inits)
            loss = criterion(predictions, targets)
            total_loss += loss.item()
            preds.append(predictions.cpu().numpy())
            targets_all.append(targets.cpu().numpy())
    if preds:
        preds_arr = np.concatenate(preds, axis=0)
        targets_arr = np.concatenate(targets_all, axis=0)
    else:
        preds_arr = np.zeros((0, model.prediction_horizon, 2), dtype=np.float32)
        targets_arr = np.zeros_like(preds_arr)
    avg_loss = total_loss / max(len(loader), 1)
    return avg_loss, preds_arr, targets_arr
def make_loader(
    sequences: np.ndarray,
    decoder_inits: np.ndarray,
    targets: np.ndarray,
    indices: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader | None:
    if len(indices) == 0:
        return None
    dataset = BallSequenceDataset(
        sequences[indices], decoder_inits[indices], targets[indices]
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)
def compute_metrics(
    predictions: np.ndarray,
    targets: np.ndarray,
) -> Dict[str, float]:
    delta = predictions - targets
    mae = np.mean(np.abs(delta))
    rmse = np.sqrt(np.mean(delta**2))
    per_step_mae = np.mean(np.abs(delta), axis=(0, 2))
    metrics = {"mae": float(mae), "rmse": float(rmse)}
    for i, step_mae in enumerate(per_step_mae, start=1):
        metrics[f"mae_t+{i}"] = float(step_mae)
    return metrics
# --------------------------------------------------------------------------------------
# Main training entry point
# --------------------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a seq2seq model to predict future ball positions."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("results"),
        help="Directory containing YOLO CSV exports.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts"),
        help="Where to store the trained model and scalers.",
    )
    parser.add_argument("--sequence-length", type=int, default=8)
    parser.add_argument("--prediction-horizon", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--teacher-forcing", type=float, default=0.35)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--test-split", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Training device (cuda or cpu).",
    )
    return parser.parse_args()
def split_indices(
    num_samples: int, val_split: float, test_split: float, seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = np.arange(num_samples)
    temp_fraction = val_split + test_split
    if temp_fraction <= 0.0:
        return indices, np.array([], dtype=int), np.array([], dtype=int)
    train_idx, temp_idx = train_test_split(
        indices, test_size=temp_fraction, random_state=seed, shuffle=True
    )
    if val_split <= 0.0:
        return train_idx, np.array([], dtype=int), temp_idx
    if test_split <= 0.0:
        return train_idx, temp_idx, np.array([], dtype=int)
    test_size = test_split / temp_fraction
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=test_size, random_state=seed, shuffle=True
    )
    return train_idx, val_idx, test_idx
def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    builder = DetectionSequenceBuilder(
        data_dir=args.data_dir,
        sequence_length=args.sequence_length,
        prediction_horizon=args.prediction_horizon,
    )
    build_result = builder.build()
    sequences = build_result["sequences"]
    decoder_inits = build_result["decoder_inits"]
    targets = build_result["targets"]
    feature_scaler = build_result["feature_scaler"]
    target_scaler = build_result["target_scaler"]
    num_samples = len(sequences)
    print(f"Total usable samples: {num_samples}")
    if num_samples < 10:
        raise RuntimeError("Not enough samples to train. Try lowering sequence lengths.")
    train_idx, val_idx, test_idx = split_indices(
        num_samples=num_samples,
        val_split=args.val_split,
        test_split=args.test_split,
        seed=args.seed,
    )
    train_loader = make_loader(
        sequences, decoder_inits, targets, train_idx, args.batch_size, shuffle=True
    )
    if train_loader is None:
        raise RuntimeError("Training split is empty. Adjust split ratios.")
    val_loader = make_loader(
        sequences, decoder_inits, targets, val_idx, args.batch_size, shuffle=False
    )
    test_loader = make_loader(
        sequences, decoder_inits, targets, test_idx, args.batch_size, shuffle=False
    )
    device = torch.device(args.device)
    model = BallSeq2Seq(
        input_dim=sequences.shape[-1],
        hidden_dim=args.hidden_size,
        prediction_horizon=args.prediction_horizon,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    criterion = nn.MSELoss()
    best_val_loss = float("inf")
    best_state = None
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            teacher_forcing_ratio=args.teacher_forcing,
        )
        log = f"[Epoch {epoch:03d}] train_loss={train_loss:.6f}"
        if val_loader is not None:
            val_loss, _, _ = evaluate(model, val_loader, criterion, device)
            log += f" | val_loss={val_loss:.6f}"
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "val_loss": val_loss,
                }
        else:
            if train_loss < best_val_loss:
                best_val_loss = train_loss
                best_state = {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "val_loss": train_loss,
                }
        print(log)
    if best_state is not None:
        model.load_state_dict(best_state["model_state"])
        print(
            f"Loaded best model from epoch {best_state['epoch']} "
            f"(val_loss={best_state['val_loss']:.6f})."
        )
    if test_loader is not None:
        test_loss, preds_norm, targets_norm = evaluate(
            model, test_loader, criterion, device
        )
        print(f"Test loss (normalized space): {test_loss:.6f}")
        preds_denorm = target_scaler.inverse_transform(
            preds_norm.reshape(-1, 2)
        ).reshape(preds_norm.shape)
        targets_denorm = target_scaler.inverse_transform(
            targets_norm.reshape(-1, 2)
        ).reshape(targets_norm.shape)
        metrics = compute_metrics(preds_denorm, targets_denorm)
        print("Test metrics (pixels):")
        for key, value in metrics.items():
            print(f"  {key}: {value:.4f}")
    else:
        preds_denorm = targets_denorm = np.zeros(
            (0, args.prediction_horizon, 2), dtype=np.float32
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "ball_seq2seq.pth"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "input_dim": sequences.shape[-1],
                "hidden_dim": args.hidden_size,
                "prediction_horizon": args.prediction_horizon,
                "num_layers": args.num_layers,
                "dropout": args.dropout,
            },
        },
        model_path,
    )
    scaler_path = args.output_dir / "ball_scalers.pkl"
    joblib.dump(
        {"feature_scaler": feature_scaler, "target_scaler": target_scaler},
        scaler_path,
    )
    print(f"Saved model to {model_path.resolve()}")
    print(f"Saved scalers to {scaler_path.resolve()}")
if __name__ == "__main__":
    main()
