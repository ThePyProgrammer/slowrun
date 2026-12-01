"""Hard CE plus masked real-vocabulary forward KL from one frozen teacher."""

from time import perf_counter

import torch
from torch.nn import functional as F

from .teacher import tensor_hash


def valid_targets(targets,loss_mask,vocab_size):
    if targets.dtype not in (torch.int32,torch.int64) or torch.any((targets < -1)|(targets >= vocab_size)):
        raise ValueError('Targets must be real vocabulary IDs or ignored -1')
    valid=targets!=-1
    if loss_mask is not None:
        if loss_mask.shape!=targets.shape: raise ValueError('Distillation loss mask must match original labels')
        valid=valid & loss_mask.bool()
    if not valid.any(): raise ValueError('Distillation requires valid original next-token targets')
    return valid


def distillation_loss(student_logits,teacher_logits,targets,*,vocab_size,alpha,temperature=1.0,
                      temperature_squared=True,loss_mask=None):
    """Independent tensor API; teacher gradients are detached, padding is excluded."""
    if (type(alpha) not in (int,float) or not 0<=alpha<=1 or type(temperature) not in (int,float) or not 0<temperature<float('inf')
            or type(temperature_squared) is not bool or type(vocab_size) is not int or vocab_size<1):
        raise ValueError('Invalid distillation mixture/temperature/vocabulary')
    valid=valid_targets(targets,loss_mask,vocab_size)
    if (student_logits.shape[:-1]!=targets.shape or student_logits.size(-1)<vocab_size
            or teacher_logits.shape[:-1]!=targets.shape or teacher_logits.size(-1)<vocab_size):
        raise ValueError('Teacher/student logits must align with original targets and logical vocabulary')
    student=student_logits[...,:vocab_size].float()[valid]
    teacher=teacher_logits[...,:vocab_size].detach().float()[valid]
    if not torch.isfinite(student).all() or not torch.isfinite(teacher).all():
        raise FloatingPointError('Nonfinite real-vocabulary teacher/student logits')
    ce=F.cross_entropy(student,targets[valid].long())
    log_teacher=(teacher/temperature).log_softmax(-1)
    log_student=(student/temperature).log_softmax(-1)
    kl=(log_teacher.exp()*(log_teacher-log_student)).sum(-1).mean()
    scaled=kl*(temperature**2 if temperature_squared else 1)
    loss=(1-alpha)*ce+alpha*scaled
    return loss,dict(clean_ce=float(ce.detach()),forward_kl=float(kl.detach()),scaled_kl=float(scaled.detach()),
        weighted_ce=float(((1-alpha)*ce).detach()),weighted_kl=float((alpha*scaled).detach()),
        total_loss=float(loss.detach()),alpha=alpha,temperature=temperature,temperature_squared=temperature_squared,
        valid_targets=int(valid.sum()))


class DistillationObjective:
    def __init__(self,spec,teacher,alpha):
        self.spec=spec.validate(); self.teacher=teacher; self.alpha=alpha; self.last_metrics={}

    def __call__(self,model,tokens,targets,*,loss_mask=None,**kwargs):
        if self.teacher is None: raise ValueError('Positive distillation requires a FrozenTeacher runtime provider')
        valid_targets(targets,loss_mask,model.spec.vocab_size)
        start=perf_counter()
        teacher_logits=self.teacher.logits(tokens,positions=kwargs.get('positions'),document_ids=kwargs.get('document_ids'))
        teacher_seconds=perf_counter()-start
        start=perf_counter(); student_logits=model(tokens,**kwargs)
        loss,metrics=distillation_loss(student_logits,teacher_logits,targets,vocab_size=model.spec.vocab_size,
            alpha=self.alpha,temperature=self.spec.temperature,temperature_squared=self.spec.temperature_squared,loss_mask=loss_mask)
        self.last_metrics=dict(**metrics,student_forward_loss_seconds=perf_counter()-start,teacher_inference_seconds=teacher_seconds,
            teacher_forward_calls=1,student_forward_calls=1,teacher_input_tokens=tokens.numel(),
            teacher_recurrent_token_visits=tokens.numel()*self.teacher.model.execution.passes,
            original_labels_sha256=tensor_hash(targets),original_inputs_sha256=tensor_hash(tokens))
        return loss


def validate_distillation_runtime(training,runtime):
    if training.objective.distillation is None: return
    training.validate()
    if runtime.device!='cpu' or runtime.precision!='fp32' or runtime.attention_backend!='sdpa' or runtime.compile:
        raise ValueError('Distillation currently requires eager CPU FP32 SDPA without AMP/GPU/compile')
