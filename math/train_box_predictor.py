import argparse
import os

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data_loader.loader import LGDataset, lg_collate_fn, load_dataset_vocab
from models.cond_vae import SceneVAEModel
from models.loss import BoxL1Criterion, VaeGaussCriterion
from parse_config import cfg, cfg_from_file
from utils.util import fix_seed, save_boxes


def make_loader(training):
    return DataLoader(
        LGDataset(training=training),
        batch_size=cfg.train.batch_size,
        shuffle=training,
        collate_fn=lg_collate_fn,
        num_workers=cfg.data_loader.num_workers,
        pin_memory=True,
        persistent_workers=cfg.data_loader.num_workers > 0,
    )


def main(args):
    cfg_from_file(args.cfg)
    fix_seed(cfg.train.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = load_dataset_vocab()
    train_loader = make_loader(True)
    validation_loader = make_loader(False)

    model = SceneVAEModel(
        cfg,
        len(vocab["object_idx_to_name"]),
        len(vocab["pred_idx_to_name"]),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.solver.base_lr)
    vae_loss = VaeGaussCriterion()
    box_loss = BoxL1Criterion()

    model_dir = "output/model"
    sample_dir = "output/sample"
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(sample_dir, exist_ok=True)

    for epoch in range(cfg.solver.epochs):
        model.train()
        total_loss = 0.0
        progress = tqdm(train_loader, dynamic_ncols=True, desc=f"Epoch {epoch + 1}")
        for step, batch in enumerate(progress):
            _, objects, boxes, triples, object_to_image, _, _, _ = batch
            objects = objects.to(device)
            boxes = boxes.to(device)
            triples = triples.to(device)
            object_to_image = object_to_image.to(device)

            mean, log_variance, predicted_boxes, _ = model(
                objects, boxes, triples, object_to_image
            )
            loss = 10 * box_loss(predicted_boxes, boxes)
            loss = loss + 0.1 * vae_loss(mean, log_variance)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")

        print(f"Epoch {epoch + 1}: loss={total_loss / len(train_loader):.4f}")
        if (epoch + 1) % 10:
            continue

        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
        }
        torch.save(checkpoint, os.path.join(model_dir, f"epoch-{epoch + 1}.pt"))

        model.eval()
        mean, covariance = model.collect_data_statistics(train_loader, device=device)
        batch = next(iter(validation_loader))
        _, objects, boxes, triples, object_to_image, _, names, _ = batch
        objects = objects.to(device)
        boxes = boxes.to(device)
        triples = triples.to(device)
        object_to_image = object_to_image.to(device)
        predicted_boxes, _ = model.sample(
            mean, covariance, objects, triples, object_to_image, device=device
        )
        save_boxes(
            objects,
            predicted_boxes,
            boxes,
            object_to_image,
            sample_dir,
            names,
            epoch + 1,
            vocab,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", default="configs/IAM64_scratch.yml")
    main(parser.parse_args())
