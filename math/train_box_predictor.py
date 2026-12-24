import argparse
import os

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data_loader.loader import LGDataset, lg_collate_fn, load_dataset_vocab
from models.cond_vae import SceneVAEModel, hierarchy_to_device
from models.loss import BoxL1Criterion, VaeGaussCriterion
from parse_config import cfg, cfg_from_file
from utils.util import fix_seed, save_boxes


def make_loader(training):
    return DataLoader(
        LGDataset(training=training, load_images=False),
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

    relation_ids = vocab["pred_name_to_idx"]
    boundary_relation_ids = {
        relation_ids[name]
        for name in ("Above", "Below", "Inside", "Sup", "Sub", "lSup")
        if name in relation_ids
    }
    fraction_class_ids = {
        vocab["object_name_to_idx"]["\\frac"]
        if "\\frac" in vocab["object_name_to_idx"]
        else -1
    }

    model = SceneVAEModel(
        cfg,
        len(vocab["object_idx_to_name"]),
        len(vocab["pred_idx_to_name"]),
        fraction_class_ids=fraction_class_ids,
        boundary_relation_ids=boundary_relation_ids,
        above_relation_id=relation_ids["Above"],
        below_relation_id=relation_ids["Below"],
        inside_relation_id=relation_ids["Inside"],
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
        totals = {"loss": 0.0, "box": 0.0, "scaffold": 0.0, "kl": 0.0}
        progress = tqdm(train_loader, dynamic_ncols=True, desc=f"Epoch {epoch + 1}")
        for step, batch in enumerate(progress):
            _, objects, boxes, triples, object_to_image, _, _, _ = batch

            hierarchy = model.build_hierarchy(
                objects, triples, boxes, object_to_image
            )
            hierarchy = hierarchy_to_device(hierarchy, device)

            objects = objects.to(device)
            boxes = boxes.to(device)
            triples = triples.to(device)
            object_to_image = object_to_image.to(device)

            mean, log_variance, predicted_boxes, predicted_scaffolds = model(
                objects,
                boxes,
                triples,
                object_to_image,
                hierarchy=hierarchy,
            )
            box_error = box_loss(predicted_boxes, boxes)
            if predicted_scaffolds.numel():
                scaffold_error = box_loss(
                    predicted_scaffolds, hierarchy["target_unit_boxes"]
                )
            else:
                scaffold_error = predicted_scaffolds.sum()
            kl_error = vae_loss(mean, log_variance)
            loss = 10.0 * (box_error + scaffold_error) + 0.1 * kl_error
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            totals["loss"] += loss.item()
            totals["box"] += box_error.item()
            totals["scaffold"] += scaffold_error.item()
            totals["kl"] += kl_error.item()
            progress.set_postfix(
                loss=f"{loss.item():.4f}",
                box_l1=f"{box_error.item():.4f}",
                scaffold_l1=f"{scaffold_error.item():.4f}",
                kl=f"{kl_error.item():.4f}",
            )

        averages = {key: value / len(train_loader) for key, value in totals.items()}
        print(
            f"Epoch {epoch + 1}: loss={averages['loss']:.4f}, "
            f"box_l1={averages['box']:.4f}, "
            f"scaffold_l1={averages['scaffold']:.4f}, "
            f"kl={averages['kl']:.4f}"
        )
        if (epoch + 1) % 10:
            continue

        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
        }
        torch.save(checkpoint, os.path.join(model_dir, f"epoch-{epoch + 1}.pt"))

        model.eval()
        batch = next(iter(validation_loader))
        _, objects, boxes, triples, object_to_image, _, names, _ = batch
        hierarchy = model.build_hierarchy(
            objects, triples, None, object_to_image
        )
        hierarchy = hierarchy_to_device(hierarchy, device)
        objects = objects.to(device)
        boxes = boxes.to(device)
        triples = triples.to(device)
        object_to_image = object_to_image.to(device)
        predicted_boxes, _ = model.sample(
            objects,
            triples,
            obj_to_img=object_to_image,
            hierarchy=hierarchy,
            device=device,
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
