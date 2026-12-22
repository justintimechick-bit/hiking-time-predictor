"""My pace: personal model status, training, and the evaluation behind it."""
import pandas as pd
import streamlit as st

from .breaks import NON_MOVING_TARGET
from .model_status import break_status, is_stale, moving_status, rule_bias_sentence, selection_counts
from .modeling import MODEL_LABELS, NAISMITH_LABEL
from .personal_hiking import snapshot_fingerprint, train_personal_models
from .ui_format import (BREAK_METHOD_NAMES, HIKE_TYPE_LABELS, METRIC_MODEL_NAMES, RULE_NAME, feet, friendly_date,
                        miles, relative_day)
from .ui_nav import flash, nav_button, take_pace_update_request, update_pace_button
from .web_components import performance_page


def _training_summary(moving, breaks):
    hikes = moving.evaluation.get('eligible_hikes', 0)
    if moving.selected:
        text = f'Pace updated: estimates now use your own pace from {hikes} hike{"s" if hikes != 1 else ""}.'
    elif hikes < 2:
        text = f'Pace updated. Estimates use the {RULE_NAME} until 2 of your hikes pass the GPS checks.'
    else:
        text = f'Pace updated. Your hikes gave an unrealistic pace fit, so estimates use the {RULE_NAME} for now.'
    if breaks.minutes_per_mile is not None:
        text += f' Breaks: about {breaks.minutes_per_mile:.1f} min stopped per mile.'
    return text


def run_training(repo, codec):
    """Relearn pace and breaks from the selected hikes; reruns on success, shows why on failure."""
    selected, _ = selection_counts(repo.list_hikes())
    if not selected:
        return
    with st.status('Updating your pace…', expanded=True) as status:
        st.write(f'Learning from {selected} selected hike{"s" if selected != 1 else ""}.')
        try:
            moving, breaks, _ = train_personal_models(repo, codec)
        except ValueError as error:
            status.update(label="Your pace couldn't be updated", state='error', expanded=True)
            message = str(error)
            if 'History changed while training' in message:
                message += ' Select Update my pace again.'
            st.warning(message, icon=':material/warning:')
            return
        status.update(label='Pace updated', state='complete', expanded=False)
    st.session_state.pop('_models', None)
    flash(_training_summary(moving, breaks), icon=':material/sync:')
    st.rerun()


def handle_pace_update(repo, codec):
    """Run a pending Update my pace request (from a button, an import, a stop fix or a deletion)."""
    if take_pace_update_request():
        run_training(repo, codec)


def _metric_table(rows, names, value_key, in_use):
    table = pd.DataFrame([{
        'Method': names.get(row['model'], row['model']) + (' · in use' if row['model'] == in_use else ''),
        'Hikes checked': row.get('hikes'), 'Average miss': row.get(value_key)} for row in rows])
    st.dataframe(table, hide_index=True, width='stretch', column_config={
        'Method': st.column_config.TextColumn(width='medium'),
        'Hikes checked': st.column_config.NumberColumn(width='small',
                                                       help='Each hike was predicted from your other hikes'),
        'Average miss': st.column_config.NumberColumn(format='%.1f min', help='Average difference from your actual time per hike')})


def _moving_card(artifact, mstatus):
    with st.container(border=True, height='stretch'):
        st.markdown('**Moving time**')
        st.badge(mstatus.badge, icon=mstatus.icon, color=mstatus.color)
        rows = artifact.evaluation.get('whole_hike_metrics') or []
        if rows:
            in_use = MODEL_LABELS.get(artifact.model_name) if artifact.selected else NAISMITH_LABEL
            _metric_table(rows, METRIC_MODEL_NAMES, 'MAE_min', in_use)
            note = rule_bias_sentence(mstatus)
            if note:
                st.caption(note)
        else:
            st.caption('Accuracy appears once at least 2 of your hikes are complete recordings without GPS gaps.')
        ranges = artifact.route_ranges or {}
        if ranges.get('distance_miles') and ranges.get('elevation_gain_ft'):
            (dlo, dhi), (glo, ghi) = ranges['distance_miles'], ranges['elevation_gain_ft']
            st.caption(f'Learned from hikes of {miles(dlo)} to {miles(dhi)} with {feet(glo)} to {feet(ghi)} of climbing. '
                       'Routes outside that range are rougher estimates.')
        if len(artifact.hike_types or []) == 1:
            st.caption(f'Trained on {HIKE_TYPE_LABELS.get(artifact.hike_types[0], artifact.hike_types[0]).lower()} '
                       'recordings only.')


def _break_card(breaks, bstatus, models):
    with st.container(border=True, height='stretch'):
        st.markdown('**Breaks**')
        st.badge(bstatus.badge, icon=':material/local_cafe:', color=bstatus.color)
        st.write(bstatus.headline)
        if bstatus.detail:
            st.caption(bstatus.detail)
        rows = breaks.evaluation.get('metrics') or []
        if rows:
            _metric_table(rows, BREAK_METHOD_NAMES, 'MAE_minutes', breaks.selected_model)
        if models:
            st.caption('Break time counts all stopped time, including short pauses and unclear GPS time, '
                       'so trip totals aren\'t too optimistic.')


def _history(versions, tz):
    frame = pd.DataFrame(versions)
    runs = []
    for version, group in frame.groupby('version', sort=False):
        by_type = {row['model_type']: row for row in group.to_dict('records')}
        moving, breaks = by_type.get('moving', {}), by_type.get('break', {})
        any_row = moving or breaks
        runs.append({'Updated': f"{friendly_date(any_row.get('trained_at'), tz)} ({relative_day(any_row.get('trained_at'), tz=tz)})",
                     'Hikes (moving)': moving.get('training_hike_count'),
                     'Hikes (breaks)': breaks.get('training_hike_count'),
                     'Segments': moving.get('training_segment_count'),
                     'In use': bool(group.is_active.all())})
    st.dataframe(pd.DataFrame(runs), hide_index=True, width='stretch',
                 column_config={'In use': st.column_config.CheckboxColumn()})


def models_page(repo, codec, artifact, breaks, models, *, model_error=None):
    tz = st.context.timezone
    st.title('My pace')
    st.caption('The app learns how fast you move and how long you rest from the hikes you select, and checks '
               'itself by predicting each past hike from the others.')
    hikes = repo.list_hikes()
    if model_error:
        selected, _ = selection_counts(hikes)
        with st.container(border=True, key='pace_status'):
            st.error("We couldn't verify your saved pace model, so it isn't being used. Update your pace to rebuild it. "
                     'Your hikes and settings are safe.', icon=':material/gpp_bad:')
            st.caption(model_error)
            update_pace_button('Update my pace', 'train_models', disabled=not selected)
        return
    selected, total = selection_counts(hikes)
    stale = is_stale(models, snapshot_fingerprint(repo.snapshot())) if models else False
    mstatus = moving_status(artifact, models, hikes)
    bstatus = break_status(breaks, models)
    with st.container(border=True, key='pace_status'):
        st.badge(mstatus.badge, icon=mstatus.icon, color=mstatus.color)
        st.markdown(mstatus.headline)
        if mstatus.detail:
            st.caption(mstatus.detail)
        if stale:
            st.warning('Your hikes or selections changed since your pace was last updated.',
                       icon=':material/update:')
        elif models:
            st.caption(f":material/check: Up to date with your hikes · updated {relative_day(models[0]['trained_at'], tz=tz)}")
        if models and breaks.evaluation.get('target_definition') != NON_MOVING_TARGET:
            st.info('Break estimates now count all stopped time. Update your pace to include it.',
                    icon=':material/info:')
        with st.container(horizontal=True, vertical_alignment='center', gap='small'):
            update_pace_button('Update my pace', 'train_models',
                               type='primary' if (not models or stale) else 'secondary', disabled=not selected,
                               help=None if selected else 'Select at least one hike on My hikes first.')
            st.caption(f'{selected} of {total} hike{"s" if total != 1 else ""} selected')
            nav_button('Change selection', 'pace_change_selection', 'hikes', type='tertiary', icon=':material/checklist:')
    left, right = st.columns(2, gap='medium')
    with left:
        _moving_card(artifact, mstatus)
    with right:
        _break_card(breaks, bstatus, models)
    versions = repo.models()
    if versions:
        runs = len({row['version'] for row in versions})
        with st.expander(f"Update history ({runs} update{'s' if runs != 1 else ''})", icon=':material/history:'):
            _history(versions, tz)
    if models:
        nav_button('Plan a hike at your pace', 'pace_plan', 'plan', icon=':material/route:')
    with st.expander('How your pace model works (technical details)', icon=':material/science:'):
        performance_page(artifact, embedded=True)
