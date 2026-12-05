import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.historical import load_incidents, save_model, train_evaluate


def main():
    parser = argparse.ArgumentParser(description="Train/evaluate an area-level Poisson baseline.")
    parser.add_argument("--input", required=True, help="CSV containing timestamp, area_id, latitude, longitude.")
    parser.add_argument("--output", default="models/historical")
    args = parser.parse_args()
    data = load_incidents(args.input)
    model, metrics = train_evaluate(data)
    save_model(model, args.output, metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
