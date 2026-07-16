#!/usr/bin/env python3
from torch.utils.data import DataLoader

from config import local_config, metacentrum_config, sge_config
from common import build_model, get_drift_dataloaders
from parse_arguments import parse_args


def main():
    args = parse_args()

    config = sge_config if args.sge else metacentrum_config if args.metacentrum else local_config

    model, trainer = build_model(args)

    print(f"Trainer: {type(trainer).__name__}")

    # Load the model from the checkpoint
    if args.checkpoint:
        trainer.load_model(args.checkpoint)
    else:
        raise ValueError("Checkpoint must be specified when only evaluating.")

    # Load the dataset
    ref_dataloader = get_drift_dataloaders(
        dataset=args.dataset,
        config=config,
        lstm=True if "LSTM" in args.classifier else False,
    )
    assert isinstance( # Is here for type checking and hinting compliance
        ref_dataloader, DataLoader
    ), "Error type of eval_dataloader returned from get_dataloaders."

    print(f"Generating DRIFT reference from dataset: {args.dataset}")

    # trainer.generate_drift_reference(ref_dataloader, output_name=f"ref_fake_{args.dataset}.npy")
    trainer.generate_drift_reference(ref_dataloader)


if __name__ == "__main__":
    main()
