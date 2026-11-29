"""Hook registries that arm families plug into (see cleanroom.arms and cleanroom.models.arm_model).

AUX[name](ctx, params) -> scalar loss tensor, or None when the episode is ineligible for this term
    (lambda is then exactly 0 for the step and the step is journaled as such). ctx is an EpisodeContext.
HEADS[name](params, seed) -> nn.Module refiner with
    forward(fs, fq, ctx) -> (fs', fq')          fs, fq: D x 32 x 32 encoder outputs (support, query)
    after_update(ctx)  (optional)                state writes after the optimizer step (e.g. CRR memory)
    param_groups()     (optional) -> {group: [params]}  named groups for per-group decay (CR05);
                                                 parameters not listed fall in group "head"
    At evaluation the head is in eval() mode and must not mutate state.
SCORERS[name](qfeat, sfeat, smask, window, mode, sw) -> 2 x 256 x 256 logits [BG, FG]: an alternative
    to ALP (frozen inference variants), used when eval.scorer names it.
CE[name](logits, target, ctx, sw) -> scalar base CE (loss.ce variants beyond the built-ins).
STREAMS[name](fold, base_episodes, preps, regions, pools, fork=10000) -> (episodes, rejections): a manifest
    variant that keeps slots 0..fork-1 identical and changes only what the arm declares; preps/regions may
    carry stream-specific alias entries (cleanroom.data.streams.with_inputs). Built, checked and validated
    by cleanroom.data.streams.build_stream (scripts/prepare.py --streams).
AUX_MODULES[name](params, seed) -> nn.Module holding the trainable parameters of aux term `name` (e.g. the
    PCM attention heads). ArmModel builds one per aux term with a registered module, as
    `model.aux_modules[name]`; the aux function looks it up through ctx.model. Its parameters get their own
    optimizer group named after the term (see ArmModel.head_param_groups).
"""
AUX, HEADS, SCORERS, CE, STREAMS, AUX_MODULES = {}, {}, {}, {}, {}, {}


def _reg(table, name):
    def deco(fn):
        if name in table:
            raise ValueError(f"{name} registered twice")
        table[name] = fn
        return fn
    return deco


def aux(name):
    return _reg(AUX, name)


def head(name):
    return _reg(HEADS, name)


def scorer(name):
    return _reg(SCORERS, name)


def ce(name):
    return _reg(CE, name)


def stream(name):
    return _reg(STREAMS, name)


def aux_module(name):
    return _reg(AUX_MODULES, name)
