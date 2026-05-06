import argparse
from ..models.pocketflow import PocketFlowV3
from ..training.trainer import Trainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hidden-dim', type=int, default=128)
    args = parser.parse_args()
    model = PocketFlowV3(hidden_dim=args.hidden_dim)
    trainer = Trainer(model)
    trainer.fit()


if __name__ == '__main__':
    main()
