import argparse
import os
from tqdm import tqdm
import torch
from torch import optim
from parse_config import cfg, cfg_from_file, assert_and_infer_cfg
from utils.util import fix_seed
from data_loader.loader import ScriptDataset
from models.vae.autoencoder_loss import AutoencoderLoss
from models.vae.autoencoder_kl import AutoencoderKL
from utils.util import save_images
def main(opt):
    cfg_from_file(opt.cfg_file)
    assert_and_infer_cfg()
    fix_seed(cfg.train.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset = ScriptDataset(cfg.train.type)
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=64, drop_last=True, collate_fn=train_dataset.collate_fn,
        num_workers=8, pin_memory=True, persistent_workers=True
    )

    test_dataset = ScriptDataset(cfg.test.type)
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=64, drop_last=True, collate_fn=test_dataset.collate_fn,
        num_workers=8, pin_memory=True
    )

    vae_config = "/data/wjp/Handwriting/HAUCH/offline/models/vae/VAE_64x768.json"
    vae = AutoencoderKL.from_config(vae_config).to(device)
    vae.train()
    vae.requires_grad_(True)

    loss_fn = AutoencoderLoss()
    optimizer = optim.AdamW(vae.parameters(), lr=1e-4)

    save_model_dir = 'vae_output/model'
    save_sample_dir = 'vae_output/sample'
    os.makedirs(save_model_dir, exist_ok=True)
    os.makedirs(save_sample_dir, exist_ok=True)

    step_interval_valid = 10000
    global_step = 0

    for epoch in range(10):
        pbar = tqdm(train_loader, leave=True, mininterval=0.5, dynamic_ncols=True)
        total_loss = 0.0
        total_steps = 0

        for step, data in enumerate(pbar):
            images = data['target_imgs'].to(device)

            posterior = vae.encode(images).latent_dist
            z = posterior.sample()
            reconstructions = vae.decode(z).sample

            loss = loss_fn(images=images, z=z, reconstructions=reconstructions, posteriors=posterior)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_steps += 1
            global_step += 1

            pbar.set_postfix({"loss": f"{(total_loss / total_steps):.4f}"})

            if global_step % step_interval_valid == 0:
                checkpoint_path = os.path.join(save_model_dir, str(global_step)+'-'+"ckpt.pt")
                model_weight = vae.state_dict()  
                checkpoint = {
                    "model": model_weight,
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch,
                }
                torch.save(checkpoint, checkpoint_path)

                vae.eval()
                val_loss_total = 0.0
                val_steps = 0
                with torch.no_grad():
                    for val_data in test_loader:
                        val_images = val_data['target_imgs'].to(device)
                        posterior = vae.encode(val_images).latent_dist
                        z = posterior.sample()
                        reconstructions = vae.decode(z).sample
                        pred = (reconstructions / 2 + 0.5).clamp(0, 1)
                        gt = (val_images / 2 + 0.5).clamp(0, 1) 
                        val_loss = loss_fn(images=val_images, z=z, reconstructions=reconstructions, posteriors=posterior)
                        val_loss_total += val_loss.item()
                        val_steps += 1
                        for i in range(val_images.size(0)):
                            out_path = os.path.join(save_sample_dir, f"{epoch}-{global_step}-{i}.png")
                            save_images(pred[i].unsqueeze(0), out_path, originals=gt[i].unsqueeze(0))
                        break

                val_loss_avg = val_loss_total / val_steps
                print(f"[Step {global_step}] Validation Loss: {val_loss_avg:.4f}")
                vae.train()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', dest='cfg_file', default='configs/IAM64_scratch.yml',
                        help='Config file for training (and optionally testing)')
    opt = parser.parse_args()
    main(opt)
