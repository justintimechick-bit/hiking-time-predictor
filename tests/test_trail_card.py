"""Phone-sized trail card PDF: marker times, climbs and rendering. Synthetic routes only."""
from datetime import date, datetime, time
from math import degrees
import re
from zoneinfo import ZoneInfo

import pytest

from hiking_time_predictor.gpx import EARTH_RADIUS_M, METERS_PER_MILE
from hiking_time_predictor.planned import predict_planned_route
from hiking_time_predictor.predictor import ModelArtifact
from hiking_time_predictor.trail_card import climbs, mile_markers, steepest_stretch, trail_card_pdf
from hiking_time_predictor.ui_plan import _timing
from hiking_time_predictor.web_upload import trip_statistics

# Out 3 miles along the equator-parallel at 35.6 N (eastern US, so sunset applies in New York time):
# a steady 600 ft climb over the first 1.5 miles, a 100 ft dip, then 400 ft more to the high point.
PROFILE = [(0.0, 1000), (0.5, 1200), (1.0, 1400), (1.5, 1600), (1.8, 1570), (2.0, 1500),
           (2.5, 1700), (3.0, 1900)]


def _gpx(tmp_path, name='Ridge $5 *trail*'):
    lat = 35.6
    points = ''.join(
        f'<rtept lat="{lat}" lon="{-83.5 + degrees(mile * METERS_PER_MILE / EARTH_RADIUS_M) / 0.8131:.7f}">'
        f'<ele>{feet / 3.28084:.2f}</ele></rtept>' for mile, feet in PROFILE)
    path = tmp_path / 'ridge.gpx'
    path.write_text(f'<gpx version="1.1"><rte><name>{name}</name>{points}</rte></gpx>')
    return path


@pytest.fixture
def planned(tmp_path):
    def build(direction='out-and-back', breaks=45):
        prediction = predict_planned_route(_gpx(tmp_path), 'day_hike', direction, artifact=ModelArtifact(),
                                           break_artifact=None)
        stats = trip_statistics(prediction, include_predicted_breaks=True, manual_break_minutes=breaks)
        return prediction, stats
    return build


def test_markers_include_start_turnaround_high_point_and_finish_matching_the_plan(planned):
    prediction, stats = planned()
    start = datetime.combine(date(2026, 6, 20), time(8, 0), ZoneInfo('America/New_York'))
    facts = _timing(prediction, stats, start, 'out-and-back')
    rows = mile_markers(prediction, stats, start)
    kinds = [row['kind'] for row in rows]
    assert kinds[0] == 'start' and kinds[-1] == 'finish' and 'turnaround' in kinds
    assert [row['mile'] for row in rows] == sorted(row['mile'] for row in rows)
    # Half-mile markers for a short route, without duplicating the turnaround.
    assert sum(1 for row in rows if abs(row['mile'] - 3.0) < 0.06) == 1
    assert rows[0]['elapsed_min'] == 0 and rows[0]['eta'] == start
    finish, turn = rows[-1], next(row for row in rows if row['kind'] == 'turnaround')
    assert finish['elapsed_min'] == pytest.approx(stats['total_minutes'])
    assert abs((finish['eta'] - facts['finish']).total_seconds()) < 1
    assert abs((turn['eta'] - facts['turnaround']).total_seconds()) < 1
    assert turn['elevation_ft'] == pytest.approx(1900, abs=40)
    # The high point is the turnaround here, so it isn't listed twice.
    assert 'high point' not in kinds
    # Ascent and descent between markers add up to the route totals.
    assert sum(row['gain_ft'] or 0 for row in rows) == pytest.approx(stats['elevation_gain_ft'], rel=0.01)
    assert sum(row['loss_ft'] or 0 for row in rows) == pytest.approx(stats['elevation_loss_ft'], rel=0.01)
    assert all(later['elapsed_min'] >= earlier['elapsed_min'] for earlier, later in zip(rows, rows[1:]))


def test_markers_without_start_count_time_in_and_time_left(planned):
    prediction, stats = planned('one-way', breaks=0)
    rows = mile_markers(prediction, stats)
    assert all(row['eta'] is None for row in rows)
    assert rows[-1]['remaining_min'] == pytest.approx(0, abs=1e-6)
    assert rows[0]['remaining_min'] == pytest.approx(stats['total_minutes'])
    assert 'turnaround' not in [row['kind'] for row in rows]


def test_sustained_climbs_ignore_small_dips_and_descents_mirror_on_return(planned):
    prediction, _ = planned('one-way')
    found = climbs(prediction)
    # The 100 ft dip ends the first climb; each side is a separate sustained climb.
    assert len(found) == 2
    assert found[0]['start_mile'] == pytest.approx(0, abs=0.05)
    assert found[0]['change_ft'] == pytest.approx(600, abs=40)
    assert found[1]['change_ft'] == pytest.approx(400, abs=40)
    assert all(item['moving_min'] > 0 and item['grade_pct'] > 0 for item in found)
    assert climbs(prediction, descents=True) == []
    back, _ = planned('out-and-back')
    assert len(climbs(back, descents=True)) == 2
    assert steepest_stretch(prediction)['feet_per_mile'] > 300


def test_pdf_is_phone_sized_and_prints_user_text_literally(planned):
    prediction, stats = planned()
    start = datetime.combine(date(2026, 6, 20), time(18, 0), ZoneInfo('America/New_York'))
    facts = _timing(prediction, stats, start, 'out-and-back')
    assert facts['margin'] < 0  # finishes after sunset: the card must still render the warning
    pdf = trail_card_pdf(prediction, stats, hike_type='day_hike', direction='out-and-back', start=start,
                         facts=facts, basis=['Moving time uses the standard hiking rule.'],
                         notes=['Costs $5 to park.'], generated=datetime(2026, 6, 1, 9, 0))
    assert pdf.startswith(b'%PDF') and pdf.rstrip().endswith(b'%%EOF')
    boxes = re.findall(rb'/MediaBox \[\s*0 0 ([\d.]+) ([\d.]+)', pdf)
    assert boxes and all((float(w), float(h)) == (288.0, 612.0) for w, h in boxes)  # 4 x 8.5 in
    assert b'Ridge $5 *trail* trail card' in pdf  # title metadata keeps the name as written


def test_pdf_renders_without_start_and_requires_facts_with_one(planned):
    prediction, stats = planned('one-way')
    assert trail_card_pdf(prediction, stats, hike_type='backpacking', direction='one-way',
                          include_breaks=False).startswith(b'%PDF')
    with pytest.raises(ValueError, match='Timing facts'):
        trail_card_pdf(prediction, stats, hike_type='day_hike', direction='one-way',
                       start=datetime(2026, 6, 20, 8, 0))


def test_long_multi_day_route_flows_onto_more_pages(tmp_path):
    lat, points = 35.6, []
    for index in range(121):  # 30 miles, rolling terrain
        mile = index * 0.25
        points.append(f'<rtept lat="{lat}" lon="{-83.5 + degrees(mile * METERS_PER_MILE / EARTH_RADIUS_M) / 0.8131:.7f}">'
                      f'<ele>{(1000 + 300 * ((index // 8) % 2) + index * 2) / 3.28084:.2f}</ele></rtept>')
    path = tmp_path / 'long.gpx'
    path.write_text(f'<gpx version="1.1"><rte><name>Long traverse</name>{"".join(points)}</rte></gpx>')
    prediction = predict_planned_route(path, 'backpacking', 'one-way', artifact=ModelArtifact(), break_artifact=None)
    stats = trip_statistics(prediction, include_predicted_breaks=True, manual_break_minutes=600)
    start = datetime.combine(date(2026, 6, 20), time(7, 0), ZoneInfo('America/New_York'))
    facts = _timing(prediction, stats, start, 'one-way')
    rows = mile_markers(prediction, stats, start)
    assert (rows[-1]['eta'] - start).total_seconds() == pytest.approx(stats['total_minutes'] * 60, abs=1)
    assert (rows[-1]['eta'].date() - start.date()).days >= 1
    pdf = trail_card_pdf(prediction, stats, hike_type='backpacking', direction='one-way', start=start, facts=facts)
    assert pdf.count(b'/MediaBox') >= 3
