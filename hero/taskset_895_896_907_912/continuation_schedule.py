"""A C1-continuous, low-amplitude LR tail after the original 150k cosine."""
import json
import math
from pathlib import Path
import torch
from common import write

START = 150000
END = 210000
RAMP = 1000
PEAK_FACTOR = 0.01


class TailMultiplier:
    def __init__(self, start=START, end=END, ramp=RAMP, peak=PEAK_FACTOR):
        if not 0 < ramp < end-start or not 0 < peak <= 1:
            raise ValueError('Invalid continuation schedule')
        self.start, self.end, self.ramp, self.peak = start, end, ramp, peak

    def __call__(self, step):
        offset = step-self.start
        if offset <= 0 or step >= self.end:
            return 0.0
        if offset < self.ramp:
            return self.peak*0.5*(1-math.cos(math.pi*offset/self.ramp))
        fraction = (offset-self.ramp)/(self.end-self.start-self.ramp)
        return self.peak*0.5*(1+math.cos(math.pi*fraction))


def settings():
    return {'original_schedule_end':START,'total_steps':END,'ramp_steps':RAMP,
            'peak_factor_of_original_group_lr':PEAK_FACTOR,
            'action_peak_lr':1e-6,'vision_peak_lr':1e-7,
            'curve':'0 -> cosine rise over 1000 steps -> cosine decay to zero at 210000',
            'boundary_lr':0.0,'optimizer_and_moments':'restored without reset',
            'original_150k_schedule':'unchanged',
            'resume_limit':'native iterable sampler reseeds on resume, so exact sample order changes'}


class ContinuationScheduleMixin:
    def create_scheduler(self, num_training_steps, optimizer=None):
        if num_training_steps != END:
            raise ValueError(f'Continuation must target {END} total optimizer steps')
        if self.lr_scheduler is None:
            optimizer = optimizer if optimizer is not None else self.optimizer
            self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, TailMultiplier())
            self._created_lr_scheduler = True
        return self.lr_scheduler

    def _load_optimizer_and_scheduler(self, checkpoint):
        if checkpoint is None:
            raise ValueError('A complete >=150k checkpoint is required')
        super()._load_optimizer_and_scheduler(checkpoint)
        state = json.loads((Path(checkpoint)/'trainer_state.json').read_text())
        step = int(state['global_step'])
        if not START <= step < END:
            raise ValueError('Resume step outside continuation range')
        scheduler = getattr(self.lr_scheduler, 'scheduler', self.lr_scheduler)
        if scheduler.last_epoch != step:
            raise RuntimeError('Scheduler/global step mismatch')
        expected = [base*TailMultiplier()(step) for base in scheduler.base_lrs]
        observed = [float(group['lr']) for group in self.optimizer.param_groups]
        if len(expected) != len(observed) or any(not math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-18) for a,b in zip(expected,observed)):
            raise RuntimeError(f'Restored LR is discontinuous: {observed} != {expected}')
        states = list(self.optimizer.state.values())
        if not states:
            raise RuntimeError('Optimizer moments were not restored')
        sample_steps = [int(states[i]['step']) for i in sorted({0,len(states)-1})]
        if any(n != step for n in sample_steps):
            raise RuntimeError(f'Optimizer update count mismatch: {sample_steps} != {step}')
        write(Path(self.args.output_dir)/'continuation_resume_audit.json',
              {'resume_step':step,'scheduler_last_epoch':scheduler.last_epoch,
               'group_names':[g.get('group_name') for g in self.optimizer.param_groups],
               'restored_group_lrs':observed,'expected_group_lrs':expected,
               'sample_optimizer_steps':sample_steps,'optimizer_states':len(states),
               'schedule':settings()})
