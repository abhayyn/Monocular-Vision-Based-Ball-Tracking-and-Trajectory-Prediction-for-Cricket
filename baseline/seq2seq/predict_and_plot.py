from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from train_predictor import BallSeq2Seq


def load_positions(csv_path: Path) -> np.ndarray:
    df = pd.read_csv(csv_path)
    if "detected" not in df.columns:
        raise ValueError(f"'detected' column missing from {csv_path}")

    detections = df[df["detected"] == 1].copy()
    if detections.empty:
        raise ValueError(f"No detected == 1 rows in {csv_path}")

    detections.sort_values("frame", inplace=True)
    positions = detections[["cx", "cy"]].to_numpy(dtype=np.float32)
    return positions


def compute_velocity(values: np.ndarray) -> np.ndarray:
    if len(values) == 0:
        return values
    diffs = np.diff(values, axis=0)
    return np.vstack([np.zeros((1, values.shape[1]), dtype=np.float32), diffs])


def build_features(positions: np.ndarray) -> np.ndarray:
    """Return [cx, cy, vx, vy] for each frame."""
    velocities = compute_velocity(positions)
    return np.concatenate([positions, velocities], axis=1)


class BallTrajectoryForecaster:
    def __init__(
        self,
        model_path: Path,
        scaler_path: Path,
        sequence_length: int,
        device: torch.device,
    ) -> None:
        ckpt = torch.load(model_path, map_location=device)
        config = ckpt["config"]
        self.prediction_horizon = config["prediction_horizon"]
        self.model = BallSeq2Seq(
            input_dim=config["input_dim"],
            hidden_dim=config["hidden_dim"],
            prediction_horizon=self.prediction_horizon,
            num_layers=config["num_layers"],
            dropout=config["dropout"],
        ).to(device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        scalers = joblib.load(scaler_path)
        self.feature_scaler = scalers["feature_scaler"]
        self.target_scaler = scalers["target_scaler"]
        self.sequence_length = sequence_length
        self.device = device

    def predict(self, history_positions: np.ndarray, steps: int) -> np.ndarray:
        if len(history_positions) < self.sequence_length:
            raise ValueError(
                f"Need at least {self.sequence_length} history points, "
                f"got {len(history_positions)}."
            )

        history = history_positions.astype(np.float32).copy()
        predictions: List[np.ndarray] = []

        while len(predictions) < steps:
            window_positions = history[-self.sequence_length :]
            features = build_features(window_positions)
            features_norm = self.feature_scaler.transform(features)

            decoder_pos_norm = self.target_scaler.transform(
                window_positions[[-1]]
            )[0]
            decoder_pos_tensor = torch.from_numpy(decoder_pos_norm).unsqueeze(0)
            decoder_pos_tensor = decoder_pos_tensor.to(self.device, dtype=torch.float32)

            encoder_tensor = torch.from_numpy(features_norm).unsqueeze(0)
            encoder_tensor = encoder_tensor.to(self.device, dtype=torch.float32)

            with torch.no_grad():
                pred_pos_norm = self.model(encoder_tensor, decoder_pos_tensor)
            pred_pos = self.target_scaler.inverse_transform(
                pred_pos_norm.squeeze(0).cpu().numpy()
            )

            for position in pred_pos:
                history = np.vstack([history, position.astype(np.float32)])
                predictions.append(position)
                if len(predictions) == steps:
                    break

        return np.vstack(predictions)


def plot_predictions(
    context: np.ndarray,
    actual_future: np.ndarray,
    predicted_future: np.ndarray,
    output_path: Path,
) -> None:
    plt.figure(figsize=(8, 8))
    plt.plot(
        context[:, 0],
        context[:, 1],
        label=f"Context ({len(context)} frames)",
        color="C0",
        alpha=0.6,
    )
    plt.scatter(context[-1, 0], context[-1, 1], color="C0", s=80, marker="o")

    plt.plot(
        actual_future[:, 0],
        actual_future[:, 1],
        label="Actual future",
        color="C2",
        marker="o",
    )
    plt.plot(
        predicted_future[:, 0],
        predicted_future[:, 1],
        label="Predicted future",
        color="C3",
        marker="x",
    )

    if len(predicted_future) > 0:
        plt.scatter(
            predicted_future[0, 0],
            predicted_future[0, 1],
            color="C3",
            s=80,
            marker="x",
            label="First prediction",
        )

    plt.title("Ball trajectory forecast")
    plt.xlabel("cx (pixels)")
    plt.ylabel("cy (pixels)")
    plt.gca().invert_yaxis()
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict future ball positions.")
    parser.add_argument("--csv", type=Path, required=True, help="CSV file to analyze.")
    parser.add_argument(
        "--model", type=Path, default=Path("artifacts/ball_seq2seq.pth")
    )
    parser.add_argument(
        "--scalers", type=Path, default=Path("artifacts/ball_scalers.pkl")
    )
    parser.add_argument("--initial-length", type=int, default=60)
    parser.add_argument("--predict-steps", type=int, default=21)
    parser.add_argument("--sequence-length", type=int, default=8)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/trajectory_forecast.png"),
        help="File where the plot will be saved.",
    )
    args = parser.parse_args()

    positions = load_positions(args.csv)
    if len(positions) < args.initial_length + args.predict_steps:
        raise ValueError(
            f"File has only {len(positions)} detections after filtering. "
            f"Need at least {args.initial_length + args.predict_steps}."
        )

    context = positions[: args.initial_length]
    actual_future = positions[
        args.initial_length : args.initial_length + args.predict_steps
    ]

    forecaster = BallTrajectoryForecaster(
        model_path=args.model,
        scaler_path=args.scalers,
        sequence_length=args.sequence_length,
        device=torch.device(args.device),
    )
    predictions = forecaster.predict(context, args.predict_steps)

    mae = np.mean(np.abs(predictions - actual_future))
    rmse = np.sqrt(np.mean((predictions - actual_future) ** 2))
    print(f"MAE over {args.predict_steps} steps: {mae:.4f} pixels")
    print(f"RMSE over {args.predict_steps} steps: {rmse:.4f} pixels")

    first_step_error = np.linalg.norm(predictions[0] - actual_future[0])
    print(f"First-step Euclidean error: {first_step_error:.4f} pixels")

    plot_predictions(context, actual_future, predictions, args.output)
    print(f"Saved plot to {args.output.resolve()}")


if __name__ == "__main__":
    main()
