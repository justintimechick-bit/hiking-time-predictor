"""A phone-sized PDF trail card for a planned hike, to open on the trail.

Pure: builds PDF bytes from a PlannedPrediction, its trip statistics and the
plan page's timing facts; no Streamlit. Pages are 4 x 8.5 in (about a phone
screen) with large type, so the card reads without zooming on a phone.

Every number comes from the same segment predictions as the plan page. Times
between half-mile segment boundaries are interpolated linearly, and break time
is spread along the route in proportion to moving time (as the plan page does
for the turnaround), so marker times are planning estimates.
"""
from datetime import datetime, timedelta, timezone
from io import BytesIO
import textwrap

import numpy as np

from .gpx import FEET_PER_METER
from .solar import sun_times
from .ui_format import DIRECTION_LABELS, HIKE_TYPE_LABELS, clock, feet, miles, pace
from .web_components import duration

WIDTH, HEIGHT, MARGIN = 4.0, 8.5, 0.3  # inches
FOREST, MOSS, GOLD = '#24533f', '#819857', '#ba852b'
INK, MUTED, RULE, PANEL = '#1f3329', '#4d5752', '#d5dfd6', '#ebf0e9'
GOOD, WARN, BAD = '#1f5238', '#8a4300', '#9e2a2b'
MIN_CLIMB_FT, CLIMB_TOLERANCE_FT = 200.0, 60.0


# --- Measurements -------------------------------------------------------------

def _profile(route):
    """Distance (mi), elevation (ft), cumulative ascent and descent (ft) along the route.

    Nothing is added across disconnected GPX sections or at the out-and-back turn.
    """
    profile = route.profile
    if profile.empty:
        return None
    distance = profile.distance_miles.to_numpy(dtype=float)
    elevation = profile.smoothed_elevation_m.to_numpy(dtype=float) * FEET_PER_METER
    groups = (profile.leg.astype(str) + '/' + profile.section_index.astype(str)).to_numpy() \
        if {'leg', 'section_index'} <= set(profile) else np.zeros(len(profile))
    change = np.r_[0.0, np.diff(elevation)]
    change[1:][groups[1:] != groups[:-1]] = 0.0
    return {'distance': distance, 'elevation': elevation, 'groups': groups,
            'gain': np.cumsum(np.clip(change, 0, None)), 'loss': np.cumsum(np.clip(-change, 0, None))}


def _clock_after(start, minutes):
    if start is None:
        return None
    if start.tzinfo is None:
        return start + timedelta(minutes=minutes)
    return (start.astimezone(timezone.utc) + timedelta(minutes=minutes)).astimezone(start.tzinfo)


def _marker_step(distance):
    return 0.5 if distance <= 8 else 1.0 if distance <= 40 else 2.0


def mile_markers(prediction, stats, start=None, step=None, split_mile=None):
    """Rows for the mile-by-mile table: start, regular markers, high point, turnaround, split, finish.

    ``elapsed_min`` includes breaks spread in proportion to moving time, so the
    finish row matches the plan page's total and "back around" time.
    """
    segments = prediction.segments
    route_miles = np.r_[0.0, segments.cumulative_distance_miles.to_numpy(dtype=float)]
    route_minutes = np.r_[0.0, segments.cumulative_predicted_time_min.to_numpy(dtype=float)]
    total_distance = float(route_miles[-1])
    moving = float(stats['moving_minutes'])
    scale = stats['total_minutes'] / moving if moving > 0 else 1.0
    profile = _profile(prediction.route)
    step = step or _marker_step(total_distance)

    special = {0.0: 'start', total_distance: 'finish'}
    if prediction.route.direction == 'out-and-back' and segments.leg.eq('outbound').any():
        turn = float(segments.loc[segments.leg.eq('outbound'), 'cumulative_distance_miles'].iloc[-1])
        special[turn] = 'turnaround'
    if profile is not None:
        high = float(profile['distance'][int(np.argmax(profile['elevation']))])
        if all(abs(high - mile) > 0.1 for mile in special):
            special[high] = 'high point'
    # A split at the high point or turnaround is already listed there.
    if split_mile is not None and all(abs(split_mile - mile) > 0.1 for mile in special):
        special[float(split_mile)] = 'split'
    stops = dict(special)
    for mile in np.arange(step, total_distance, step):
        if all(abs(mile - other) > 0.05 for other in special):
            stops[float(mile)] = 'marker'

    rows, previous = [], None
    for mile in sorted(stops):
        moving_at = float(np.interp(mile, route_miles, route_minutes))
        row = {'mile': mile, 'kind': stops[mile], 'moving_min': moving_at,
               'elapsed_min': moving_at * scale,
               'remaining_min': stats['total_minutes'] - moving_at * scale,
               'elevation_ft': None, 'gain_ft': None, 'loss_ft': None}
        row['eta'] = _clock_after(start, row['elapsed_min'])
        if profile is not None:
            row['elevation_ft'] = float(np.interp(mile, profile['distance'], profile['elevation']))
            gain = float(np.interp(mile, profile['distance'], profile['gain']))
            loss = float(np.interp(mile, profile['distance'], profile['loss']))
            if previous is not None:
                row['gain_ft'], row['loss_ft'] = gain - previous[0], loss - previous[1]
            previous = (gain, loss)
        rows.append(row)
    return rows


def _runs(distance, elevation, min_change, tolerance):
    """(start, end) indexes of sustained rises: dips smaller than ``tolerance`` don't end a climb."""
    runs, low, high = [], 0, 0
    for index in range(1, len(elevation)):
        if elevation[index] >= elevation[high]:
            high = index
        elif elevation[high] - elevation[index] > tolerance:
            if elevation[high] - elevation[low] >= min_change:
                runs.append((low, high))
            low = high = index
        if elevation[index] < elevation[low]:
            low = high = index
    if elevation[high] - elevation[low] >= min_change:
        runs.append((low, high))
    return runs


def climbs(prediction, *, descents=False, min_change_ft=MIN_CLIMB_FT, tolerance_ft=CLIMB_TOLERANCE_FT):
    """Sustained climbs (or descents) along the route, in route order."""
    profile = _profile(prediction.route)
    if profile is None:
        return []
    segments = prediction.segments
    route_miles = np.r_[0.0, segments.cumulative_distance_miles.to_numpy(dtype=float)]
    route_minutes = np.r_[0.0, segments.cumulative_predicted_time_min.to_numpy(dtype=float)]
    found = []
    sign = -1.0 if descents else 1.0
    for group in dict.fromkeys(profile['groups']):
        mask = profile['groups'] == group
        distance, elevation = profile['distance'][mask], profile['elevation'][mask]
        for low, high in _runs(distance, sign * elevation, min_change_ft, tolerance_ft):
            start, end = float(distance[low]), float(distance[high])
            length = end - start
            if length <= 0:
                continue
            change = float(abs(elevation[high] - elevation[low]))
            found.append({'start_mile': start, 'end_mile': end, 'change_ft': change,
                          'grade_pct': change / (length * 5280) * 100,
                          'moving_min': float(np.interp(end, route_miles, route_minutes)
                                              - np.interp(start, route_miles, route_minutes))})
    return found


def steepest_stretch(prediction):
    """The half-mile segment with the most climbing per mile, or None for flat routes."""
    segments = prediction.segments
    usable = segments.loc[segments.distance_miles.astype(float).ge(0.2)]
    if usable.empty:
        usable = segments
    rate = usable.elevation_gain_ft.astype(float) / usable.distance_miles.astype(float)
    if not len(rate) or float(rate.max()) < 100:
        return None
    row = usable.loc[rate.idxmax()]
    end = float(row.cumulative_distance_miles)
    return {'start_mile': end - float(row.distance_miles), 'end_mile': end, 'gain_ft': float(row.elevation_gain_ft),
            'feet_per_mile': float(rate.max()), 'pace': float(row.predicted_pace_min_per_mile)}


def _when(moment, start):
    days = (moment.date() - start.date()).days
    return clock(moment) + (f' (+{days} day{"s" if days > 1 else ""})' if days > 0 else '')


def _hours(minutes):
    minutes = int(round(max(0.0, float(minutes))))
    return f'{minutes // 60}:{minutes % 60:02d}'


# --- Layout --------------------------------------------------------------------

class _Card:
    """Phone-sized pages that sections flow onto; ``y`` is a cursor in inches from the top."""

    def __init__(self):
        self.pages = []
        self.new_page()

    def new_page(self):
        from matplotlib.figure import Figure
        self.figure = Figure(figsize=(WIDTH, HEIGHT))
        self.figure.patch.set_facecolor('white')
        self.pages.append(self.figure)
        self.y = MARGIN + 0.05

    def need(self, height):
        """Start a new page unless ``height`` inches still fit above the footer."""
        if HEIGHT - 0.45 - self.y < height:
            self.new_page()
            return True
        return False

    def text(self, x, y, value, size=10, *, color=INK, weight='normal', ha='left', **kwargs):
        # parse_math=False: a '$' in a route name must print literally.
        return self.figure.text(x / WIDTH, 1 - y / HEIGHT, value, fontsize=size, color=color, fontweight=weight,
                                ha=ha, va='baseline', parse_math=False, **kwargs)

    def rect(self, top, height, color, *, left=MARGIN, width=WIDTH - 2 * MARGIN):
        from matplotlib.patches import Rectangle
        self.figure.patches.append(Rectangle(
            (left / WIDTH, 1 - (top + height) / HEIGHT), width / WIDTH, height / HEIGHT,
            transform=self.figure.transFigure, facecolor=color, edgecolor='none', zorder=-1))

    def line(self, y, color=RULE, width=0.8):
        from matplotlib.lines import Line2D
        self.figure.add_artist(Line2D([MARGIN / WIDTH, 1 - MARGIN / WIDTH], [1 - y / HEIGHT] * 2,
                                      color=color, linewidth=width))

    def heading(self, value, *, keep_with=0.3):
        if self.need(0.46 + keep_with):
            value += ' (continued)' if getattr(self, '_last_heading', None) == value else ''
        self._last_heading = value.replace(' (continued)', '')
        self.y += 0.32
        self.text(MARGIN, self.y, value.upper(), 8.5, color=FOREST, weight='bold')
        self.y += 0.08
        self.line(self.y, FOREST, 1.0)
        self.y += 0.06

    def paragraph(self, value, size=9, *, color=INK, width=52, gap=0.17):
        for line in textwrap.wrap(value, width) or ['']:
            self.need(gap + 0.05)
            self.y += gap
            self.text(MARGIN, self.y, line, size, color=color)

    def row(self, label, value, *, color=INK, note=None, note_color=MUTED):
        self.need(0.5 if note else 0.3)
        self.y += 0.27
        self.text(MARGIN, self.y, label, 9.5, color=MUTED)
        self.text(WIDTH - MARGIN, self.y, value, 11, color=color, weight='bold', ha='right')
        if note:
            self.y += 0.18
            self.text(WIDTH - MARGIN, self.y, note, 8, color=note_color, ha='right')

    def footers(self, generated):
        for number, figure in enumerate(self.pages, 1):
            self.figure = figure
            self.text(MARGIN, HEIGHT - 0.22, 'Planning estimate, not a guaranteed arrival time.', 7, color=MUTED)
            self.text(WIDTH - MARGIN, HEIGHT - 0.22, f'{number}/{len(self.pages)}', 7, color=MUTED, ha='right')
            self.text(MARGIN, HEIGHT - 0.1, f'Made {generated}', 6.5, color=MUTED)


def _title(card, route, stats, hike_type, direction, start):
    when = f"{start.strftime('%a %b')} {start.day}, {start.year}" if start is not None else 'Trail card'
    card.text(MARGIN, card.y + 0.1, when.upper(), 8, color=MUTED, weight='bold')
    card.y += 0.14
    name = textwrap.wrap(route.name or 'Planned hike', 24) or ['Planned hike']
    if len(name) > 2:
        name = [name[0], textwrap.shorten(' '.join(name[1:]), 24, placeholder='…')]
    for line in name:
        card.y += 0.32
        card.text(MARGIN, card.y, line, 18, color=FOREST, weight='bold')
    card.y += 0.24
    distance = miles(stats['distance_miles']) + (' round trip' if direction == 'out-and-back' else '')
    card.text(MARGIN, card.y, f'{distance} · {DIRECTION_LABELS[direction]} · {HIKE_TYPE_LABELS[hike_type]}',
              9, color=MUTED)


def _summary(card, stats, include):
    top = card.y + 0.16
    card.rect(top, 1.0, PANEL)
    card.text(MARGIN + 0.15, top + 0.25, 'ESTIMATED TOTAL TRIP', 7.5, color=MUTED, weight='bold')
    card.text(MARGIN + 0.15, top + 0.62, duration(stats['total_minutes']), 24, color=INK, weight='bold')
    breaks = duration(stats['break_minutes']) + ' breaks' if include else 'no breaks'
    speed = 60 / stats['average_speed_mph'] if stats['average_speed_mph'] else None
    card.text(MARGIN + 0.15, top + 0.86, f"{duration(stats['moving_minutes'])} moving + {breaks} · {pace(speed)}",
              8.5, color=MUTED)
    card.y = top + 1.0


def _daylight(prediction, start, facts):
    """Sunrise (when known), plus a note on how the finish compares with sunset."""
    sunrise = None
    profile = prediction.route.profile
    if not profile.empty and start.tzinfo is not None:
        rise = sun_times(float(profile.latitude.iloc[0]), float(profile.longitude.iloc[0]), start.date())[0]
        sunrise = rise.astimezone(start.tzinfo) if rise else None
    margin = facts.get('margin')
    if margin is None or facts.get('days_later'):
        return sunrise, None, MUTED
    if margin >= 60:
        return sunrise, f'Back {duration(margin)} before sunset', GOOD
    if margin >= 0:
        return sunrise, f'Only {duration(margin)} before sunset', WARN
    return sunrise, f'{duration(-margin)} after sunset: bring a headlamp', BAD


def _parts(card, split, start):
    """Each part of a split hike: its time, distance and climbing, and when you reach the split."""
    for index, part in enumerate(split['parts']):
        note = f"{miles(part['distance_miles'])} · ↑{feet(part['elevation_gain_ft'])} ↓{feet(part['elevation_loss_ft'])}"
        if start is not None and index == 0:
            note += f" · there by {_when(split['reach'], start)}"
        card.row(part['name'], duration(part['total_minutes']), color=GOLD if index == 0 else FOREST, note=note)


def _timing(card, rows, stats, start, facts, prediction, split=None):
    card.heading('Timing')
    turn = next((row for row in rows if row['kind'] == 'turnaround'), None)
    if start is None:
        card.paragraph('Add a start time on the plan page to get a clock time for every mile marker, '
                       'your turnaround and how you finish against sunset.', 9, color=MUTED)
        if split:
            _parts(card, split, start)
        elif turn:
            card.row('Turn around after', duration(turn['elapsed_min']), color=GOLD)
        card.row('Back after' if turn else 'Finish after', duration(stats['total_minutes']), color=FOREST)
        return
    card.row('Start', clock(start))
    if facts.get('turnaround'):
        card.row('Turn around by', _when(facts['turnaround'], start), color=GOLD)
    card.row('Back around', _when(facts['finish'], start), color=FOREST)
    if split:
        _parts(card, split, start)
    if not facts.get('sunset'):
        return
    sunrise, note, tone = _daylight(prediction, start, facts)
    card.row('Sunrise · sunset', f"{clock(sunrise) + ' · ' if sunrise else ''}{clock(facts['sunset'])}",
             note=note, note_color=tone)
    if sunrise and start < sunrise:
        card.y += 0.18
        card.text(WIDTH - MARGIN, card.y, 'Starts before sunrise: bring a headlamp', 8, color=WARN, ha='right')
    margin = facts.get('margin')
    if margin is not None and not facts.get('days_later'):
        tone = GOOD if margin >= 0 else BAD
        card.row('Latest start for daylight', clock(start + timedelta(minutes=margin)), color=tone)
        if facts.get('turnaround'):
            card.row('Latest turnaround', clock(facts['turnaround'] + timedelta(minutes=margin)), color=tone)


def _route_stats(card, prediction, stats):
    card.heading('The route', keep_with=0.5)
    profile = _profile(prediction.route)
    cells = [('Distance', miles(stats['distance_miles'])),
             ('Moving pace', pace(60 / stats['average_speed_mph'] if stats['average_speed_mph'] else None)),
             ('Total climb', '↑ ' + feet(stats['elevation_gain_ft'])),
             ('Total descent', '↓ ' + feet(stats['elevation_loss_ft']))]
    if profile is not None:
        high, low = int(np.argmax(profile['elevation'])), int(np.argmin(profile['elevation']))
        cells += [(f"High point · mile {profile['distance'][high]:.1f}", feet(profile['elevation'][high])),
                  (f"Low point · mile {profile['distance'][low]:.1f}", feet(profile['elevation'][low])),
                  ('Start elevation', feet(profile['elevation'][0])),
                  ('Elevation range', feet(profile['elevation'][high] - profile['elevation'][low]))]
    for index in range(0, len(cells), 2):
        card.need(0.5)
        top = card.y + 0.08
        for column, (label, value) in enumerate(cells[index:index + 2]):
            x = MARGIN + column * (WIDTH - 2 * MARGIN) / 2
            card.text(x, top + 0.16, label, 8, color=MUTED)
            card.text(x, top + 0.4, value, 12.5, color=INK, weight='bold')
        card.y = top + 0.45


def _elevation_chart(card, prediction, rows, height=2.3):
    profile = _profile(prediction.route)
    if profile is None:
        return
    card.heading('Elevation', keep_with=height)
    top = card.y + 0.12
    axes = card.figure.add_axes([0.58 / WIDTH, 1 - (top + height - 0.32) / HEIGHT,
                                 (WIDTH - MARGIN - 0.62) / WIDTH, (height - 0.5) / HEIGHT])
    floor = profile['elevation'].min()
    for group in dict.fromkeys(profile['groups']):
        mask = profile['groups'] == group
        is_return = str(group).startswith('return')
        axes.plot(profile['distance'][mask], profile['elevation'][mask], color=MOSS if is_return else FOREST,
                  linewidth=1.6, linestyle=(0, (2, 1.5)) if is_return else '-')
        axes.fill_between(profile['distance'][mask], profile['elevation'][mask], floor,
                          color=FOREST, alpha=0.07, linewidth=0)
    for row in rows:
        if row['kind'] in ('turnaround', 'split'):
            axes.axvline(row['mile'], color=GOLD, linestyle='--', linewidth=1)
            axes.annotate('Turn' if row['kind'] == 'turnaround' else 'Split', (row['mile'], 1), xycoords=('data', 'axes fraction'), xytext=(2, -9),
                          textcoords='offset points', fontsize=7, color=GOLD)
    high = int(np.argmax(profile['elevation']))
    axes.plot(profile['distance'][high], profile['elevation'][high], marker='^', color=GOLD, markersize=6)
    axes.annotate(feet(profile['elevation'][high]), (profile['distance'][high], profile['elevation'][high]),
                  xytext=(0, 5), textcoords='offset points', ha='center', fontsize=7, color=INK)
    span = profile['elevation'].max() - floor
    axes.set_ylim(floor - 0.05 * span - 1, profile['elevation'].max() + 0.22 * span + 10)
    axes.set_xlim(0, max(float(profile['distance'].max()), 0.01))
    axes.tick_params(labelsize=7, colors=MUTED, length=2)
    axes.yaxis.set_major_formatter(lambda value, _: f'{value:,.0f}')
    axes.set_xlabel('Miles', fontsize=7.5, color=MUTED, labelpad=1)
    axes.set_ylabel('Feet', fontsize=7.5, color=MUTED, labelpad=1)
    axes.grid(color='#e7ece8', linewidth=0.6)
    for side in ('top', 'right'):
        axes.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        axes.spines[side].set_color(RULE)
    card.y = top + height


_COLUMNS = (('Mile', MARGIN + 0.05, 'left'), ('Elev ft', 1.35, 'right'), ('Up', 1.85, 'right'),
            ('Down', 2.35, 'right'), ('Time in', 2.87, 'right'))
_TAGS = {'start': ('START', FOREST), 'finish': ('FINISH', FOREST), 'turnaround': ('TURNAROUND', GOLD),
         'high point': ('HIGH POINT', GOLD), 'split': ('SPLIT', GOLD)}


def _table_header(card, start):
    card.y += 0.3
    for label, x, align in (*_COLUMNS, ('ETA' if start is not None else 'Time left', WIDTH - MARGIN - 0.05, 'right')):
        card.text(x, card.y, label, 8, color=MUTED, weight='bold', ha=align)
    card.y += 0.08
    card.line(card.y, FOREST, 1.0)


def _table_row(card, row, start, shade):
    tag = _TAGS.get(row['kind'])
    height = 0.42 if tag else 0.28
    if tag:
        card.rect(card.y, height, '#fbf3e4' if tag[1] == GOLD else PANEL)
    elif shade:
        card.rect(card.y, height, '#f5f8f4')
    baseline = card.y + 0.2
    weight = 'bold' if tag else 'normal'
    elevation = f"{row['elevation_ft']:,.0f}" if row['elevation_ft'] is not None else '—'
    up = f"+{row['gain_ft']:,.0f}" if row['gain_ft'] is not None else ''
    down = f"−{row['loss_ft']:,.0f}" if row['loss_ft'] is not None else ''
    values = (f"{row['mile']:.1f}", elevation, up, down, _hours(row['elapsed_min']))
    for value, (_, x, align) in zip(values, _COLUMNS):
        card.text(x, baseline, value, 10, color=INK, weight=weight, ha=align)
    right = WIDTH - MARGIN - 0.05
    if start is not None:
        card.text(right, baseline, clock(row['eta']), 10, color=FOREST, weight='bold', ha='right')
        days = (row['eta'].date() - start.date()).days
        if days > 0:
            card.text(right, baseline + 0.15, f'day {days + 1}', 6.5, color=MUTED, ha='right')
    else:
        card.text(right, baseline, _hours(row['remaining_min']), 10, color=FOREST, weight='bold', ha='right')
    if tag:
        card.text(MARGIN + 0.05, baseline + 0.16, tag[0], 6.5, color=tag[1], weight='bold')
    card.y += height


def _table(card, rows, start):
    card.heading('Mile by mile', keep_with=1.3)
    card.paragraph('Time in includes breaks spread along the way. Check your watch at each marker: '
                   'if you\'re running late early on, expect to be late at the end too.', 8, color=MUTED, width=56,
                   gap=0.15)
    _table_header(card, start)
    for index, row in enumerate(rows):
        if card.need(0.45):
            card.heading('Mile by mile')
            _table_header(card, start)
        _table_row(card, row, start, index % 2 == 1)


def _climb_table(card, title, found, kind):
    card.heading(title, keep_with=0.6)
    if not found:
        card.paragraph(f'No sustained {kind} of {MIN_CLIMB_FT:.0f} ft or more.', 9, color=MUTED)
        return
    card.y += 0.26
    for label, x, align in (('Miles', MARGIN, 'left'), ('Change', 2.0, 'right'), ('Grade', 2.75, 'right'),
                            ('Moving', WIDTH - MARGIN, 'right')):
        card.text(x, card.y, label, 8, color=MUTED, weight='bold', ha=align)
    sign = '+' if kind == 'climbs' else '−'
    for item in found:
        card.need(0.3)
        card.y += 0.25
        card.text(MARGIN, card.y, f"{item['start_mile']:.1f} – {item['end_mile']:.1f}", 10)
        card.text(2.0, card.y, f"{sign}{item['change_ft']:,.0f} ft", 10, weight='bold', ha='right')
        card.text(2.75, card.y, f"{item['grade_pct']:.0f}%", 10, ha='right')
        card.text(WIDTH - MARGIN, card.y, duration(item['moving_min']), 10, ha='right')


def _largest(found, count):
    """The ``count`` biggest, listed in route order."""
    return sorted(sorted(found, key=lambda item: -item['change_ft'])[:count], key=lambda item: item['start_mile'])


def trail_card_pdf(prediction, stats, *, hike_type, direction, include_breaks=True, start=None, facts=None,
                   basis=(), notes=(), generated=None, split=None) -> bytes:
    """PDF bytes for a planned hike: overview, timing, elevation, mile markers, climbs and notes.

    ``facts`` are the plan page's timing facts (finish, turnaround, sunset, margin)
    and are required with ``start``. ``basis`` and ``notes`` are plain sentences.
    ``split`` is the plan page's split (mile, parts and, with a start, ``reach``).
    """
    from matplotlib.backends.backend_pdf import PdfPages

    facts = facts or {}
    if start is not None and 'finish' not in facts:
        raise ValueError('Timing facts are required with a planned start.')
    route = prediction.route
    if split and start is not None and 'reach' not in split:
        raise ValueError('The split arrival time is required with a planned start.')
    rows = mile_markers(prediction, stats, start, split_mile=split['mile'] if split else None)
    generated = generated or datetime.now().astimezone()

    card = _Card()
    _title(card, route, stats, hike_type, direction, start)
    _summary(card, stats, include_breaks)
    _timing(card, rows, stats, start, facts, prediction, split)
    _route_stats(card, prediction, stats)
    _elevation_chart(card, prediction, rows)
    _table(card, rows, start)
    _climb_table(card, 'Big climbs', _largest(climbs(prediction), 6), 'climbs')
    _climb_table(card, 'Big descents', _largest(climbs(prediction, descents=True), 4), 'descents')
    steep = steepest_stretch(prediction)
    if steep:
        card.heading('Steepest stretch')
        card.paragraph(f"Miles {steep['start_mile']:.1f} – {steep['end_mile']:.1f}: "
                       f"+{steep['gain_ft']:,.0f} ft ({steep['feet_per_mile']:,.0f} ft per mile), "
                       f"expected pace {pace(steep['pace'])}.", 9.5, width=46, gap=0.19)
    about = [*basis, *notes, 'Weather, trail conditions, fatigue, navigation and pack weight can change your pace.']
    card.heading('About this estimate', keep_with=min(3.0, sum(0.2 + 0.16 * (len(s) // 52) for s in about)))
    for sentence in about:
        card.paragraph('• ' + sentence, 8.5, width=56, gap=0.16)
        card.y += 0.04
    card.footers(f"{generated.strftime('%b')} {generated.day}, {generated.year} {clock(generated)}")

    buffer = BytesIO()
    with PdfPages(buffer, metadata={'Title': f'{route.name} trail card', 'Subject': 'Planned hike estimate',
                                    'Creator': 'Personal Hiking Time Predictor'}) as pdf:
        for figure in card.pages:
            pdf.savefig(figure)
    return buffer.getvalue()
