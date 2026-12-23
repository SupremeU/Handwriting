import argparse
from parse_config import cfg, cfg_from_file, assert_and_infer_cfg
from utils.util import fix_seed
import torch
from torch import optim
from data_loader.loader import ScriptDataset
import os
from tqdm import tqdm
from models.style_encoder import MultiScaleFormer
import torch.nn as nn

class StyleEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        depths = [3, 3, 9, 3]
        embed_dims = [96, 192, 384, 512]
        num_heads = [3, 6, 10, 12]
        attention_heads = [1]*3 + [3]*3 + [7] * 5 + [9] * 4 + [11] * 3
        self.feature_extracter = MultiScaleFormer(img_size=64,
            depths=depths,
            embed_dims=embed_dims,
            num_heads=num_heads,
            attention_heads=attention_heads,
            use_layer_scale=True, layer_scale_init_value=1e-6)
            
        self.style_classifier = nn.Sequential(
            nn.Flatten(1, 2),         
            nn.Linear(4 * 512, 512),
            nn.ReLU(),
            nn.Linear(512, 1020)
        )
    def construct_triplets(self, style_embeds: torch.Tensor, writer_ids: torch.Tensor):
        B, N, D = style_embeds.shape
        half_N = N // 2 

        anc = style_embeds[:, :half_N, :].reshape(B * half_N, D)
        pos = style_embeds[:, half_N:, :].reshape(B * half_N, D)

        anc_writer_ids = writer_ids.repeat_interleave(half_N)

        shuffled_idxs = torch.randperm(B)
        neg_candidates = style_embeds[shuffled_idxs][:, :half_N, :].reshape(B * half_N, D)
        neg_writer_ids = writer_ids[shuffled_idxs].repeat_interleave(half_N)

        for i in range(B * half_N):
            while neg_writer_ids[i] == anc_writer_ids[i]:
                rand_b = torch.randint(0, B, (1,))
                rand_idx = torch.randint(0, half_N, (1,))
                neg_candidates[i] = style_embeds[rand_b, rand_idx, :]
                neg_writer_ids[i] = writer_ids[rand_b]
        neg = neg_candidates

        return anc, pos, neg

    def forward(self, style_imgs, writer_id):
        batch_size, num_imgs, in_planes, h, w = style_imgs.shape
        style_imgs = style_imgs.view(-1, in_planes, h, w)  
        style_embe = self.feature_extracter(style_imgs)
        style_embe = style_embe.view(batch_size, num_imgs, -1, 512)
        temp = style_embe.mean(1)
        logits = self.style_classifier(temp)
        temp = style_embe.mean(2)
        anc, pos, neg = self.construct_triplets(temp, writer_id)

        return logits, anc, pos, neg

def main(opt):
    """ load config file into cfg"""
    cfg_from_file(opt.cfg_file)
    assert_and_infer_cfg()

    """fix the random seed"""
    fix_seed(cfg.train.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    """ set dataset"""
    train_dataset = ScriptDataset(cfg.train.type)
    print('number of training images: ', len(train_dataset))
    train_loader = torch.utils.data.DataLoader(train_dataset,
                                               batch_size=64,
                                               drop_last=False,
                                               collate_fn=train_dataset.collate_fn,
                                               num_workers=8,
                                               pin_memory=True,
                                               persistent_workers=True)
    
    
    test_dataset = ScriptDataset(cfg.test.type)
    print('number of testing images: ', len(test_dataset))
    test_loader = torch.utils.data.DataLoader(test_dataset,
                                              batch_size=64,
                                              drop_last=False,
                                              collate_fn=test_dataset.collate_fn,
                                              pin_memory=True,
                                              num_workers=8)
    
    style_encoder = StyleEncoder()
    style_encoder.to(device)
    """build criterion and optimizer"""
    cls_criterion = torch.nn.CrossEntropyLoss()
    triplet_criterion = nn.TripletMarginLoss(margin=1.0, p=2) 
    optimizer = optim.AdamW(style_encoder.parameters(), lr=1e-4)
    save_model_dir = 'style_output/model'
    os.makedirs(save_model_dir, exist_ok=True)
    for epoch in range(1000):
        pbar = tqdm(train_loader, leave=True, mininterval=0.5, dynamic_ncols=True)
        total_loss = 0.0
        total_steps = 0
        train_correct = 0
        train_total = 0

        style_encoder.train()
        for step, data in enumerate(pbar):
            total_step = epoch * len(train_loader) + step
            images, style_imgs, target_chars, style_chars, writers = data['target_imgs'].to(device), \
            data['style_imgs'].to(device), \
            data['target_chars'], \
            data['style_chars'], \
            data['writers'].to(device)
            
            logits, anc, pos, neg = style_encoder(style_imgs, writers)

            triplet_loss = triplet_criterion(anc, pos, neg)
            cls_loss = cls_criterion(logits, writers)

            loss = triplet_loss + cls_loss

            preds = torch.argmax(logits, dim=1)
            train_correct += (preds == writers).sum().item()
            train_total += writers.size(0)

            total_loss += loss.item() 
            total_steps += 1
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "cls": f"{cls_loss.item():.4f}",
                "tri": f"{triplet_loss.item():.4f}"
            })

        avg_loss = total_loss / total_steps
        train_acc = train_correct / train_total
        print(f"Epoch {epoch+1}/{1000} - Avg Loss: {avg_loss:.4f} - Train Acc: {train_acc:.4f}")


        if (epoch + 1) % 1 == 0:
            checkpoint_path = os.path.join(save_model_dir, str(total_step)+'-'+"ckpt.pt")
            model_weight = style_encoder.state_dict()  
            checkpoint = {
                "model": model_weight,
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
            }
            torch.save(checkpoint, checkpoint_path)
            print(f"Saved checkpoint to {checkpoint_path}")
            
            print(f'loading test dataset, the number is {len(test_loader)}')
            style_encoder.eval()
            test_correct = 0
            test_total = 0
            with torch.no_grad():
                for _, data in enumerate(test_loader):
                    images, style_imgs, target_chars, style_chars, writers = data['target_imgs'].to(device), \
                        data['style_imgs'].to(device), \
                        data['target_chars'], \
                        data['style_chars'], \
                        data['writers'].to(device)

                    logits, *rest = style_encoder(style_imgs, writers)
                    preds = torch.argmax(logits, dim=1)
                    test_correct += (preds == writers).sum().item()
                    test_total += writers.size(0)
                test_acc = test_correct / test_total
                print(f"Test Acc: {test_acc:.4f}")

if __name__ == '__main__':
    """Parse input arguments"""
    parser = argparse.ArgumentParser()

    parser.add_argument('--cfg', dest='cfg_file', default='configs/IAM64_scratch.yml',
                        help='Config file for training (and optionally testing)')
    opt = parser.parse_args()
    main(opt)