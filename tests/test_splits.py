"""Splitting a planned hike (e.g. up to the summit and back down). Synthetic routes only."""
from datetime import date, datetime, time
from math import degrees
from zoneinfo import ZoneInfo

import pytest

from hiking_time_predictor.gpx import EARTH_RADIUS_M, METERS_PER_MILE
from hiking_time_predictor.planned import predict_planned_route
from hiking_time_predictor.predictor import ModelArtifact
from hiking_time_predictor.splits import (ends_near_start, farthest_mile, high_point_mile, split_choice,
                                          split_parts)
from hiking_time_predictor.trail_card import mile_markers, trail_card_pdf
from hiking_time_predictor.ui_plan import _timing
from hiking_time_predictor.web_upload import trip_statistics

# A full round trip in one file: 2 miles east climbing 1,500 ft to a summit, then the same way back down.
UP = [(0.0, 1000), (0.5, 1400), (1.0, 1800), (1.5, 2200), (2.0, 2500)]
ROUND_TRIP = UP + [(mile, feet) for mile, feet in reversed(UP[:-1])]
# One way up only: the high point is the finish.
ONE_WAY_UP = UP


def _gpx(tmp_path, profile, name='Summit round trip'):
    lat = 35.6
    points = ''.join(
        f'<rtept lat="{lat}" lon="{-83.5 + degrees(mile * METERS_PER_MILE / EARTH_RADIUS_M) / 0.8131:.7f}">'
        f'<ele>{feet / 3.28084:.2f}</ele></rtept>' for mile, feet in profile)
    path = tmp_path / 'route.gpx'
    path.write_text(f'<gpx version="1.1"><rte><name>{name}</name>{points}</rte></gpx>')
    return path


def _plan(tmp_path, profile=ROUND_TRIP, direction='one-way', breaks=40):
    prediction = predict_planned_route(_gpx(tmp_path, profile), 'day_hike', direction, artifact=ModelArtifact(),
                                       break_artifact=None)
    return prediction, trip_statistics(prediction, include_predicted_breaks=True, manual_break_minutes=breaks)


def test_round_trip_file_splits_at_the_summit_into_up_and_down(tmp_path):
    prediction, stats = _plan(tmp_path)
    route = prediction.route
    assert ends_near_start(route)
    assert high_point_mile(route) == pytest.approx(2.0, abs=0.05)
    assert farthest_mile(route) == pytest.approx(2.0, abs=0.05)
    mile, names, place = split_choice(prediction, 'high')
    assert names == ('Up to the high point', 'Back down') and place == 'the high point'
    up, down = split_parts(prediction, stats, mile, names)
    # The parts add up to the plan exactly.
    for key in ('distance_miles', 'elevation_gain_ft', 'elevation_loss_ft', 'moving_minutes', 'break_minutes',
                'total_minutes'):
        assert up[key] + down[key] == pytest.approx(stats[key])
    assert down['end_min'] == pytest.approx(stats['total_minutes']) and up['end_min'] == up['total_minutes']
    # Nearly all climbing is on the way up, nearly all descent on the way down.
    assert up['elevation_gain_ft'] > 0.95 * stats['elevation_gain_ft']
    assert down['elevation_loss_ft'] > 0.95 * stats['elevation_loss_ft']
    # The standard rule adds time for climbing, so the same distance takes longer up than down.
    assert up['distance_miles'] == pytest.approx(down['distance_miles'], abs=0.05)
    assert up['moving_minutes'] > down['moving_minutes']
    # Breaks are spread by moving time.
    assert up['break_minutes'] / up['moving_minutes'] == pytest.approx(stats['break_minutes'] / stats['moving_minutes'])


def test_split_at_any_mile_and_turnaround(tmp_path):
    prediction, stats = _plan(tmp_path)
    mile, names, place = split_choice(prediction, 'mile', 1.0)
    assert mile == 1.0 and names == ('Start to mile 1.0', 'Mile 1.0 to the finish') and place == 'mile 1.0'
    first, second = split_parts(prediction, stats, mile, names)
    assert first['distance_miles'] == pytest.approx(1.0) and first['total_minutes'] < second['total_minutes']
    assert split_choice(prediction, 'far')[1] == ('Way out', 'Way back')
    assert split_choice(prediction, 'none') is None
    assert split_choice(prediction, 'mile', None) is None
    assert split_choice(prediction, 'mile', 0.05) is None  # too close to the start
    with pytest.raises(ValueError):
        split_parts(prediction, stats, 99, names)


def test_one_way_up_has_no_high_point_split_but_out_and_back_splits_at_the_turnaround(tmp_path):
    prediction, stats = _plan(tmp_path, ONE_WAY_UP)
    assert not ends_near_start(prediction.route)
    assert split_choice(prediction, 'high') is None  # the summit is the finish
    prediction, stats = _plan(tmp_path, ONE_WAY_UP, direction='out-and-back')
    mile, names, place = split_choice(prediction, 'none')  # always the turnaround
    assert names == ('Way out', 'Way back') and place == 'the turnaround'
    out, back = split_parts(prediction, stats, mile, names)
    legs = prediction.leg_totals
    assert out['moving_minutes'] == pytest.approx(legs.loc['outbound', 'predicted_time_min'])
    assert back['moving_minutes'] == pytest.approx(legs.loc['return', 'predicted_time_min'])
    start = datetime.combine(date(2026, 6, 20), time(8, 0), ZoneInfo('America/New_York'))
    facts = _timing(prediction, stats, start, 'out-and-back')
    assert out['end_min'] == pytest.approx((facts['turnaround'] - start).total_seconds() / 60, abs=0.02)


def test_trail_card_lists_the_split(tmp_path):
    prediction, stats = _plan(tmp_path)
    mile, names, place = split_choice(prediction, 'mile', 1.3)
    parts = split_parts(prediction, stats, mile, names)
    rows = mile_markers(prediction, stats, split_mile=mile)
    split_row = next(row for row in rows if row['kind'] == 'split')
    assert split_row['mile'] == pytest.approx(1.3) and split_row['elapsed_min'] == pytest.approx(parts[0]['end_min'])
    # A split at the high point isn't listed twice.
    high = split_choice(prediction, 'high')[0]
    assert 'split' not in [row['kind'] for row in mile_markers(prediction, stats, split_mile=high)]
    split = {'mile': mile, 'parts': parts, 'place': place}
    assert trail_card_pdf(prediction, stats, hike_type='day_hike', direction='one-way', split=split).startswith(b'%PDF')
    start = datetime.combine(date(2026, 6, 20), time(8, 0), ZoneInfo('America/New_York'))
    facts = _timing(prediction, stats, start, 'one-way')
    with pytest.raises(ValueError):
        trail_card_pdf(prediction, stats, hike_type='day_hike', direction='one-way', start=start, facts=facts,
                       split=split)
    from hiking_time_predictor.ui_plan import _clock_after
    split['reach'] = _clock_after(start, parts[0]['end_min'])
    assert trail_card_pdf(prediction, stats, hike_type='day_hike', direction='one-way', start=start, facts=facts,
                          split=split).startswith(b'%PDF')
