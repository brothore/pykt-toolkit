"""Epoch-defined supervision schedules and per-UID calibration protection."""
import types

import torch


def pair_coefficient(schedule, epoch, maximum):
    if epoch < 1 or maximum < 0:
        raise ValueError('Invalid epoch or ranking strength')
    if schedule == 'constant':
        return maximum
    if schedule == 'early':
        return maximum if epoch <= 10 else 0.
    if schedule == 'middle':
        return maximum if 11 <= epoch <= 20 else 0.
    if schedule == 'decay':
        return maximum * max(0., min(1., (20 - epoch) / 15.))
    raise ValueError('Unknown ranking curriculum')


def uid_mean_logit_loss(probabilities, teacher, mask, uids):
    """Anchor each training UID's mean change, allowing local score changes."""
    device = probabilities.device
    labels_mask = mask.to(device).bool()
    difference = torch.logit(probabilities.double().clamp(1e-6, 1-1e-6))
    difference = difference - torch.logit(teacher.to(device).double().clamp(1e-6, 1-1e-6))
    groups = torch.as_tensor(uids).cpu().reshape(-1)
    means = []
    for uid in torch.unique(groups):
        selected = labels_mask & (groups == uid).to(device)[:, None]
        count = selected.sum().clamp_min(1)
        means.append((difference * selected).sum() / count)
    return torch.stack(means).square().mean() if means else probabilities.sum() * 0


def install_uid_mean_anchor(model, strength):
    if strength < 0:
        raise ValueError('Negative UID anchor strength')
    if strength == 0:
        return model
    original_step = model.train_one_step

    def step(self, batch, **kwargs):
        prediction, loss = original_step(batch, **kwargs)
        penalty = uid_mean_logit_loss(prediction, batch['_teacher'], batch['smasks'], batch['uid'])
        return prediction, loss + strength * penalty

    model.train_one_step = types.MethodType(step, model)
    return model
