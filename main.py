from __future__ import annotations
import argparse
import numpy as np
import torch

from iot_energy.data import load_csv
from iot_energy.train_eval import preprocess_pipeline, cross_validate, train_one
from iot_energy.threshold import dynamic_threshold, sleep_decision


def parse_args():
    p = argparse.ArgumentParser(description="IoT Energy LSTM Pipeline")
    p.add_argument("--data", type=str, required=True, help="Path to CSV data file")
    p.add_argument("--seq-len", type=int, default=30, help="Sequence length k")
    p.add_argument("--epochs", type=int, default=10, help="Training epochs per fold")
    p.add_argument("--moving-average", type=int, default=5, help="Moving average window (0/1 disables)")
    p.add_argument("--winsor-pct", type=float, default=0.05, help="Winsorization percentile per tail [0,0.5]")
    p.add_argument("--hidden", type=int, default=64, help="LSTM hidden size")
    p.add_argument("--layers", type=int, default=1, help="LSTM layers")
    p.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    p.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")

    # Load data
    X, y, feat_names = load_csv(args.data, target_col="energy", ignore_cols=["timestamp"])

    # Preprocess: normalization and noise filtering; build sequences
    prep = preprocess_pipeline(
        X, y,
        seq_len=args.seq_len,
        moving_average_window=max(1, args.moving_average),
        winsor_pct=args.winsor_pct,
    )

    X_seq, y_seq = prep.X_seq, prep.y
    in_features = X_seq.shape[-1]

    # 5-fold cross validation
    cv = cross_validate(
        X_seq, y_seq,
        in_features=in_features,
        hidden=args.hidden,
        layers=args.layers,
        lr=args.lr,
        epochs=args.epochs,
        kfolds=5,
        device=device,
    )
    print("Cross-Validation Results:")
    print(f"  Accuracy_CV: {cv['Accuracy_CV']:.2f}%")
    print(f"  Error_CV (RMSE, on normalized target): {cv['Error_CV']:.6f}")

    # Train final model on all data
    model, _ = train_one(
        X_seq, y_seq,
        in_features=in_features,
        hidden=args.hidden,
        layers=args.layers,
        lr=args.lr,
        epochs=args.epochs,
        device=device,
    )

    # Forecast the next step for last sequence and decide sleep using dynamic θ
    last_seq = X_seq[-1:]
    with torch.no_grad():
        pred_norm = model(torch.from_numpy(last_seq).float().to(device)).cpu().numpy()[0]
    # bring prediction back to original energy scale
    pred_energy = float(prep.energy_scaler.inverse_transform(np.array([[pred_norm]], dtype=np.float32))[0, 0])

    # Compute dynamic θ from historical energy (original scale)
    theta = dynamic_threshold(y)
    decision = sleep_decision(pred_energy, theta)

    print("\nForecast and Decision:")
    print(f"  Predicted energy (next step): {pred_energy:.6f}")
    print(f"  Dynamic θ: {theta:.6f}")
    print(f"  Sleep mode? {'YES' if decision else 'NO'}")


if __name__ == "__main__":
    main()

