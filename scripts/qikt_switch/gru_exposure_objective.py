"""Configurable real-history exposure and training-only selective ranking."""
import types

import torch
from torch.nn import functional as F
from torch.utils.data import default_collate

from gru_uid_pair_objective import native_fusion_logit, uid_pair_loss


def install_exposure(model, extra, generator, every=10, strength=.1, anchor=.02):
    if every < 1 or not isinstance(every, int) or min(strength, anchor) < 0:
        raise ValueError('Invalid exposure configuration')
    original_step = model.train_one_step
    model._v2_step = 0

    def step(self, batch, **kwargs):
        self._v2_step += 1
        clean = {key: value for key, value in batch.items() if not key.startswith('_')}
        prediction, loss = original_step(clean, **kwargs)
        if anchor:
            mask = clean['smasks'].to(prediction.device).bool()
            p = prediction[mask].double().clamp(1e-7, 1-1e-7)
            q = batch['_teacher'].to(prediction.device)[mask].double().clamp(1e-7, 1-1e-7)
            loss = loss + anchor * (F.binary_cross_entropy(p, q) - F.binary_cross_entropy(q, q))
        if extra is not None and self._v2_step % every == 0:
            indices = torch.randint(len(extra), (len(clean['smasks']),), generator=generator).tolist()
            view = default_collate([extra[i] for i in indices])
            _, auxiliary = original_step(view)
            loss = loss + strength * auxiliary
        return prediction, loss

    model.train_one_step = types.MethodType(step, model)
    return model


def install_selective_pairs(model, strength, generator, target_uids=None, keep=64):
    """All native BCE remains; only the added pair masks may be restricted."""
    if strength < 0 or keep < 1:
        raise ValueError('Invalid pair configuration')
    target_uids = None if target_uids is None else frozenset(map(int, target_uids))
    if target_uids == frozenset():
        raise ValueError('Empty training-only target set')
    predict_before, step_before = model.predict_one_step, model.train_one_step
    model._combined_capture = False
    model._combined_details = None
    model._combined_stats = None

    def predict(self, data, return_details=False, **kwargs):
        if not self._combined_capture or self._combined_details is not None:
            return predict_before(data, return_details=return_details, **kwargs)
        outputs, processed = predict_before(data, return_details=True, **kwargs)
        self._combined_details = outputs, processed
        return (outputs, processed) if return_details else outputs['y']

    def step(self, batch, **kwargs):
        if not strength:
            return step_before(batch, **kwargs)
        self._combined_details = None
        self._combined_capture = True
        try:
            prediction, base = step_before(batch, **kwargs)
        except BaseException:
            self._combined_details = None
            raise
        finally:
            self._combined_capture = False
        outputs, _ = self._combined_details
        self._combined_details = None
        mask = batch['smasks'].clone().bool()
        if target_uids is not None:
            allowed = torch.tensor([int(uid) in target_uids for uid in batch['uid'].reshape(-1)], dtype=torch.bool)
            mask &= allowed[:, None]
        pair, stats = uid_pair_loss(native_fusion_logit(self, outputs), batch['shft_rseqs'], mask,
                                    batch['uid'], 'fragment', generator, keep)
        values = torch.stack([base.detach().double(), pair.detach().double(),
                              strength * pair.detach().double(), stats['cross_pairs'].double()])
        if self._combined_stats is None:
            self._combined_stats = dict(steps=0, pairs=0, eligible_UIDs=0, sums=torch.zeros_like(values))
        s = self._combined_stats
        s['sums'].add_(values)
        s['steps'] += 1
        s['pairs'] += stats['pairs']
        s['eligible_UIDs'] += stats['eligible_UIDs']
        return prediction, base + strength * pair

    model.predict_one_step = types.MethodType(predict, model)
    model.train_one_step = types.MethodType(step, model)
    return model
