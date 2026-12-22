"""Plain-language status of a hiker's personal models, derived only from saved fields.

The dashboard, My pace and Plan a hike all describe the models with these
presenters so the pages never contradict each other. Nothing here trains,
evaluates or changes which estimate is primary; that policy stays in
predictor.train_predictor and break_model.train_break_predictor.
"""
from dataclasses import dataclass

from .break_model import BASELINE
from .modeling import MODEL_LABELS, NAISMITH_LABEL
from .ui_format import MOVING_MODEL_NAMES, RULE_DEFINITION, RULE_NAME


@dataclass(frozen=True)
class MovingStatus:
    state: str            # none | too_few | unstable | personal
    badge: str
    color: str
    icon: str
    headline: str
    detail: str = ''
    hikes: int = 0
    personal_mae: float | None = None
    rule_mae: float | None = None
    rule_bias: float | None = None


@dataclass(frozen=True)
class BreakStatus:
    state: str            # none | unavailable | early | rate | terrain
    badge: str
    color: str
    headline: str
    detail: str = ''
    minutes_per_mile: float | None = None
    mae: float | None = None


def _metric(rows, model):
    row = next((r for r in rows or [] if r.get('model') == model), None)
    return row


def selection_counts(hikes) -> tuple[int, int]:
    """(selected for training, total) for hikes that are not pending deletion."""
    usable = [h for h in hikes or [] if not h.get('deleting')]
    return sum(bool(h.get('training_enabled')) for h in usable), len(usable)


def _plural(count, word):
    return f'{count} {word}{"s" if count != 1 else ""}'


def moving_status(artifact, models, hikes=()) -> MovingStatus:
    """Which estimate Plan a hike uses for moving time, in one plain sentence."""
    evaluation = getattr(artifact, 'evaluation', None) or {}
    eligible = int(evaluation.get('eligible_hikes') or 0)
    rule = _metric(evaluation.get('whole_hike_metrics'), NAISMITH_LABEL)
    rule_mae = rule.get('MAE_min') if rule else None
    rule_bias = rule.get('bias_pred_minus_actual_min') if rule else None
    rule_badge = dict(badge='Standard hiking rule', color='gray', icon=':material/straighten:')
    if not models:
        selected, total = selection_counts(hikes)
        if not total:
            headline = (f'Estimates use the {RULE_NAME} ({RULE_DEFINITION}) for now. '
                        'Add hikes you\'ve recorded and the app will learn your own pace.')
        elif not selected:
            headline = (f'You have {_plural(total, "hike")}, but none is selected to learn from. '
                        'Choose some on My hikes.')
        else:
            headline = (f'{selected} hike{"s are" if selected != 1 else " is"} ready. '
                        'Update your pace to base estimates on them.')
        return MovingStatus('none', headline=headline, **rule_badge)
    model_name = getattr(artifact, 'model_name', None)
    common = dict(hikes=eligible, rule_mae=rule_mae, rule_bias=rule_bias)
    if model_name is None or getattr(artifact, 'estimator', None) is None:
        if eligible < 2:
            need = 2 - eligible
            headline = (f'Add {_plural(need, "more hike")} with good GPS and estimates switch to your own pace. '
                        f'Until then they use the {RULE_NAME}.')
            return MovingStatus('too_few', headline=headline, **common, **rule_badge)
        return MovingStatus(
            'unstable', headline=('Your hikes gave an unrealistic pace fit, so estimates use the '
                                  f'{RULE_NAME} for now. Adding more hikes usually fixes this.'),
            **common, **rule_badge)
    personal = _metric(evaluation.get('whole_hike_metrics'), MODEL_LABELS.get(model_name))
    personal_mae = personal.get('MAE_min') if personal else None
    detail = ''
    if personal_mae is not None and rule_mae is not None:
        checked = int(personal.get('hikes') or 0)
        detail = (f'Predicting each of {_plural(checked, "past hike")} from the others, it was off by about '
                  f'{personal_mae:.0f} min on average (the {RULE_NAME}: about {rule_mae:.0f} min).')
    return MovingStatus(
        'personal', badge='Your pace', color='green', icon=':material/person_pin_circle:',
        headline=(f'Estimates use your own pace, learned from {_plural(eligible, "past hike")} '
                  f'({MOVING_MODEL_NAMES[model_name]}).'),
        detail=detail, personal_mae=personal_mae, **common)


def rule_bias_sentence(status: MovingStatus) -> str:
    """'On your past hikes the standard rule overestimated your moving time by about 17 min.'"""
    if status.rule_bias is None or abs(status.rule_bias) < 1:
        return ''
    direction = 'overestimated' if status.rule_bias > 0 else 'underestimated'
    return f'On your past hikes the {RULE_NAME} {direction} your moving time by about {abs(status.rule_bias):.0f} min.'


def _rate(minutes_per_mile):
    return f'{minutes_per_mile:.0f}' if minutes_per_mile >= 10 else f'{minutes_per_mile:.1f}'


def _rest_pattern(breaks):
    """' Rest breaks: about one every 4 mi, typically 8 min.' or ''."""
    count, mean = getattr(breaks, 'breaks_per_mile', None), getattr(breaks, 'mean_duration_minutes', None)
    if not count or not mean:
        return ''
    spacing = round(2 / count) / 2  # nearest half mile
    every = 'every mile' if spacing <= 1 else f'every {spacing:g} mi'
    return f' Rest breaks: about one {every}, typically {mean:.0f} min.'


def break_status(breaks, models) -> BreakStatus:
    """How break time is added to trip totals."""
    if not models:
        return BreakStatus('none', 'No break estimate yet', 'gray',
                           'Break estimates appear once your pace has been learned from hikes with complete timing.')
    rate = getattr(breaks, 'minutes_per_mile', None)
    hikes = int(getattr(breaks, 'training_hikes', 0) or 0)
    if rate is None:
        return BreakStatus('unavailable', 'No break estimate yet', 'gray',
                           'None of your selected hikes had complete enough timing to learn your breaks, '
                           'so trip totals show moving time only unless you add break time yourself.')
    evaluation = getattr(breaks, 'evaluation', None) or {}
    minimum = int(evaluation.get('minimum_evaluation_hikes') or 5)
    selected = getattr(breaks, 'selected_model', BASELINE)
    row = _metric(evaluation.get('metrics'), selected)
    mae = row.get('MAE_minutes') if row else None
    stopped = (f'about {_rate(rate)} min stopped per mile (rests, short pauses and unclear GPS time), '
               f'from {_plural(hikes, "hike")}.{_rest_pattern(breaks)}')
    accuracy = (f'Predicting each past hike from the others, it was off by about {mae:.0f} min per hike.'
                if mae is not None else '')
    if hikes < minimum:
        return BreakStatus('early', 'Your break rate', 'green', f'You spend {stopped}', minutes_per_mile=rate)
    if selected == BASELINE:
        return BreakStatus('rate', 'Your break rate', 'green', f'You spend {stopped}',
                           accuracy, minutes_per_mile=rate, mae=mae)
    return BreakStatus('terrain', 'Terrain-aware breaks', 'green',
                       f'Break time adjusts for distance and climbing. On average you spend {stopped}',
                       accuracy, minutes_per_mile=rate, mae=mae)


def is_stale(models, fingerprint) -> bool:
    """True when hikes or selections changed since the active pair was trained."""
    return bool(models) and any(row.get('dataset_fingerprint') != fingerprint for row in models)
