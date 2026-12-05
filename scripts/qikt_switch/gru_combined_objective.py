"""Independent resumable samplers and native-only ranking for auxiliary views."""
import types

import torch

from gru_uid_pair_objective import native_fusion_logit, uid_pair_loss


class GeneratorBundle:
    """Checkpoint two CPU generators via the existing sampler RNG interface."""

    def __init__(self, *generators):
        if not generators:
            raise ValueError('At least one generator is required')
        self.generators = generators

    def get_state(self):
        return torch.stack([g.get_state() for g in self.generators])

    def set_state(self, state):
        expected = self.get_state()
        if state.dtype != torch.uint8 or state.shape != expected.shape:
            raise ValueError('Sampler bundle state shape/type differs')
        for generator, saved in zip(self.generators, state):
            generator.set_state(saved.cpu())


def install_combined_pairs(model, mode, strength, generator, keep=64):
    """Rank the first (native) forward, never the subsequent auxiliary view."""
    if mode not in ('uid', 'fragment', 'hard') or strength < 0 or keep < 1:
        raise ValueError('Invalid combined ranking configuration')
    predict_before = model.predict_one_step
    step_before = model.train_one_step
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
        if strength == 0:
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
        if self._combined_details is None:
            raise RuntimeError('Native forward was not captured')
        outputs, _ = self._combined_details
        self._combined_details = None
        pair, stats = uid_pair_loss(
            native_fusion_logit(self, outputs), batch['shft_rseqs'],
            batch['smasks'], batch['uid'], mode, generator, keep,
        )
        # Keep only detached scalars on device. One host transfer per epoch,
        # rather than four synchronizing .cpu() calls on every update.
        values = torch.stack([
            base.detach().double(), pair.detach().double(),
            strength * pair.detach().double(), stats['cross_pairs'].double(),
        ])
        s = self._combined_stats
        if s is None:
            s = self._combined_stats = dict(steps=0, pairs=0, eligible_UIDs=0,
                                           sums=torch.zeros_like(values))
        s['sums'].add_(values)
        s['steps'] += 1
        s['pairs'] += stats['pairs']
        s['eligible_UIDs'] += stats['eligible_UIDs']
        return prediction, base + strength * pair

    model.predict_one_step = types.MethodType(predict, model)
    model.train_one_step = types.MethodType(step, model)
    return model


def epoch_statistics(model):
    stats = model._combined_stats
    if stats is None:
        return dict(steps=0)
    base, pair, weighted, cross = stats['sums'].cpu().tolist()
    return dict(steps=stats['steps'], pairs=stats['pairs'],
                eligible_UIDs=stats['eligible_UIDs'],
                mean_base_loss=base / stats['steps'],
                mean_pair_loss=pair / stats['steps'],
                mean_weighted_pair_loss=weighted / stats['steps'],
                cross_pair_fraction=cross / max(stats['pairs'], 1))
