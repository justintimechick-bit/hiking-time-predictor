"""Split a planned hike in two, e.g. up to the summit and back down. Pure; no Streamlit.

A part's moving time is read off the same cumulative segment predictions as the
plan page, charts and trail card, interpolated linearly inside the segment that
holds the split. Breaks are spread in proportion to moving time (as for the
turnaround), so the parts always add up to the trip totals.
"""
import numpy as np

from .gpx import distance_meters

SPLIT_MODES = ('none', 'high', 'far', 'mile')
SPLIT_LABELS = {'none': 'Whole hike', 'high': 'At the high point', 'far': 'At the turnaround',
                'mile': 'At a mile'}
# A part shorter than this is not worth showing on its own.
MIN_PART_MILES = 0.1
# A track that ends this close to its start is a full loop or round trip.
LOOP_METERS = 150


def ends_near_start(route):
    """True when the uploaded route (outbound leg) already finishes where it starts."""
    profile = route.profile
    outbound = profile.loc[profile.leg.eq('outbound')] if 'leg' in profile else profile
    if len(outbound) < 2:
        return False
    first, last = outbound.iloc[0], outbound.iloc[-1]
    try:
        return distance_meters(first.latitude, first.longitude, last.latitude, last.longitude) < LOOP_METERS
    except ValueError:
        return False


def high_point_mile(route):
    """Mile of the highest smoothed elevation (the summit on a mountain hike)."""
    profile = route.profile
    if profile.empty:
        return None
    return float(profile.distance_miles.iloc[int(np.argmax(profile.smoothed_elevation_m.to_numpy()))])


def farthest_mile(route):
    """Mile of the point farthest in a straight line from the start: the turnaround of a round trip."""
    profile = route.profile
    if profile.empty:
        return None
    first = profile.iloc[0]
    distances = [distance_meters(first.latitude, first.longitude, row.latitude, row.longitude)
                 for row in profile.itertuples()]
    return float(profile.distance_miles.iloc[int(np.argmax(distances))])


def turnaround_mile(prediction):
    """Where an out-and-back's added return leg starts."""
    segments = prediction.segments
    outbound = segments.loc[segments.leg.eq('outbound'), 'cumulative_distance_miles']
    return float(outbound.iloc[-1]) if len(outbound) else None


def split_choice(prediction, mode, mile=None):
    """(split mile, (first name, second name), place) for a split mode, or None when there is no split.

    ``place`` names the split point in a sentence, e.g. "the high point".

    Out-and-back routes always split at the turnaround. A split point at (or
    within ``MIN_PART_MILES`` of) either end of the route is no split.
    """
    route = prediction.route
    if route.direction == 'out-and-back':
        point, names, place = turnaround_mile(prediction), ('Way out', 'Way back'), 'the turnaround'
    elif mode == 'high':
        point = high_point_mile(route)
        names = ('Up to the high point', 'Back down' if ends_near_start(route) else 'High point to the finish')
        place = 'the high point'
    elif mode == 'far':
        point, names, place = farthest_mile(route), ('Way out', 'Way back'), 'the turnaround'
    elif mode == 'mile' and mile is not None:
        point = float(mile)
        names = (f'Start to mile {point:.1f}', f'Mile {point:.1f} to the finish')
        place = f'mile {point:.1f}'
    else:
        return None
    total = float(prediction.segments.distance_miles.sum())
    if point is None or not MIN_PART_MILES <= point <= total - MIN_PART_MILES:
        return None
    return point, names, place


def split_parts(prediction, stats, mile, names=('First part', 'Second part')):
    """The two parts of a trip split at ``mile``, each with distance, climbing and times.

    ``stats`` are trip_statistics for the shown plan, so the parts' moving,
    break and total minutes add up to the plan's. Times in minutes; ``end_min``
    is the elapsed trip time (breaks included) at the end of the part.
    """
    segments = prediction.segments
    route_miles = np.r_[0.0, segments.cumulative_distance_miles.to_numpy(dtype=float)]
    cumulative = {
        'moving': np.r_[0.0, segments.cumulative_predicted_time_min.to_numpy(dtype=float)],
        'gain': np.r_[0.0, np.cumsum(segments.elevation_gain_ft.to_numpy(dtype=float))],
        'loss': np.r_[0.0, np.cumsum(segments.elevation_loss_ft.to_numpy(dtype=float))],
    }
    total_miles = float(route_miles[-1])
    if not 0 < mile < total_miles:
        raise ValueError('The split must be inside the route.')

    def at(name, point):
        return float(np.interp(point, route_miles, cumulative[name]))

    route_moving = float(cumulative['moving'][-1])
    parts = []
    for name, (begin, end) in zip(names, [(0.0, float(mile)), (float(mile), total_miles)]):
        share = (at('moving', end) - at('moving', begin)) / route_moving if route_moving > 0 else 0.0
        parts.append({
            'name': name, 'start_mile': begin, 'end_mile': end, 'distance_miles': end - begin,
            'elevation_gain_ft': at('gain', end) - at('gain', begin),
            'elevation_loss_ft': at('loss', end) - at('loss', begin),
            'moving_minutes': stats['moving_minutes'] * share,
            'break_minutes': stats['break_minutes'] * share,
            'total_minutes': stats['total_minutes'] * share,
        })
    parts[0]['end_min'] = parts[0]['total_minutes']
    parts[1]['end_min'] = stats['total_minutes']
    return parts
