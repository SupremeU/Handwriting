import torch
import numpy as np
import tqdm
from metrics.dtw import evaluate_dtw
from models.eval_model import *


def fast_norm_len_dtw(test_loader):
    """Compatibility wrapper using the metrics.dtw implementation."""
    scores = []

    for data in tqdm.tqdm(test_loader):
        preds = data["coords"].detach().cpu().numpy()
        targets = data["coords_gt"].detach().cpu().numpy()
        pred_lengths = data["coords_len"].long().cpu().numpy()
        target_lengths = data["len_gt"].long().cpu().numpy()
        valid = (pred_lengths > 0) & (target_lengths > 0)
        if not valid.any():
            continue

        summary = evaluate_dtw(
            preds[valid],
            targets[valid],
            generated_lengths=pred_lengths[valid],
            reference_lengths=target_lengths[valid],
            cumulative=True,
        )
        scores.extend(summary.normalized_distances.tolist())

    if not scores:
        raise ValueError("The test loader did not contain valid trajectories")
    return float(np.mean(scores))

def get_style_score(test_loader,pretrained_model):
    correct = torch.zeros(1).squeeze().cuda()
    total = torch.zeros(1).squeeze().cuda()
    print('calculate the acc for the testset')
    print('loading testset...')

    model = offline_style(num_class=test_loader.dataset.num_class).cuda()

    if len(pretrained_model) > 0:
        model.load_state_dict(torch.load(pretrained_model))
        print('load pretrained model from {}'.format(pretrained_model))

    model.eval()
    with torch.no_grad():
        for data, labels in tqdm.tqdm(test_loader):
            data, labels = data.cuda(), labels.cuda()
            test_preds = model(data)
            prediction = torch.argmax(test_preds, 1)
            correct += (prediction == labels).sum().float()
            total += len(labels)
        acc_str = (correct/total).cpu().numpy()
    return acc_str

def get_content_score(test_loader,pretrained_model):
    """ set model, criterion and optimizer"""
    Net = Character_Net(nclass=len(test_loader.dataset.char_dict)).cuda().eval()
    if len(pretrained_model) > 0:
        Net.load_state_dict(torch.load(pretrained_model))
        print('load pretrained model from {}'.format(pretrained_model))

    """start test iterations"""

    Net.eval()
    correct = torch.zeros(1).squeeze().cuda()
    total = torch.zeros(1).squeeze().cuda()

    for data in tqdm.tqdm(test_loader):
        coords, coords_len, character_id, writer_id = data['coords'].cuda(), \
                                                      data['coords_len'].cuda(), \
                                                      data['character_id'].long().cuda(), \
                                                      data['writer_id'].long().cuda()

        with torch.no_grad():   
            coords = torch.transpose(coords, 1, 2)
            logits = Net(coords, coords_len)
            prediction = torch.argmax(logits, 1)
            correct += (prediction == character_id.long()).sum().float()
            total += len(coords)
    acc = (correct/total).cpu().numpy()
    return acc
