"""Load editable rectangle/circle maps from JSON without changing GUI state."""
import json
from pathlib import Path

from path_planning_utils.custom_map import MapSpec, Obstacle, integer


DEFAULTS = dict(width=224, height=224, start=(15, 15), goal=(208, 208), clearance=0)


def _object(pairs):
    result = {}
    for key, value in pairs:
        name = key.strip().lower()
        if name in result:
            raise ValueError('Duplicate JSON field: {}'.format(key))
        result[name] = value
    return result


def _fields(value, allowed, label):
    if not isinstance(value, dict):
        raise ValueError('{} must be an object'.format(label))
    value = _object(value.items())
    unknown = set(value)-set(allowed)
    if unknown:
        raise ValueError('{}: unknown field(s): {}'.format(label, ', '.join(sorted(unknown))))
    return value


def _number(value, label, minimum=0):
    if isinstance(value, bool):
        raise ValueError('{} must be an integer, not true/false'.format(label))
    return integer(value, label, minimum)


def _required(value, key, label):
    if key not in value:
        raise ValueError('{}: missing {}'.format(label, key))
    return value[key]


def _point(value, label):
    if isinstance(value, dict):
        value = _fields(value, ('x', 'y'), label)
        value = [_required(value, axis, label) for axis in ('x', 'y')]
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError('{} must be [x, y] or an object with x and y'.format(label))
    return tuple(_number(number, label+' '+axis) for axis, number in zip(('x', 'y'), value))


def _obstacle(value, index):
    label = 'Obstacle {}'.format(index+1)
    value = _fields(value, ('shape', 'x', 'y', 'length', 'width', 'height', 'radius', 'size'), label)
    shape = _required(value, 'shape', label)
    if not isinstance(shape, str) or shape.lower() not in ('rectangle', 'circle'):
        raise ValueError('{}: shape must be rectangle or circle'.format(label))
    shape = shape.lower()
    x, y = (_number(_required(value, axis, label), label+' '+axis) for axis in ('x', 'y'))
    dimensions = {key: number for key, number in value.items() if key not in ('shape', 'x', 'y')}
    if 'size' in dimensions:
        size = dimensions.pop('size')
        if isinstance(size, dict):
            if dimensions:
                raise ValueError('{}: use either size dimensions or flat dimensions'.format(label))
            dimensions = _object(size.items())
        else:
            key = 'radius' if shape == 'circle' else 'length'
            if key in dimensions:
                raise ValueError('{}: size conflicts with {}'.format(label, key))
            dimensions[key] = size
    if shape == 'circle':
        dimensions = _fields(dimensions, ('radius',), label+' circle dimensions')
        radius = _number(_required(dimensions, 'radius', label), label+' radius', 1)
        return Obstacle('Circle', x, y, radius)
    if set(dimensions) == {'width', 'height'}:
        length, width = dimensions['width'], dimensions['height']
    elif set(dimensions) == {'length', 'width'}:
        length, width = dimensions['length'], dimensions['width']
    else:
        raise ValueError('{}: rectangle needs length and width, or width and height'.format(label))
    return Obstacle('Rectangle', x, y, _number(length, label+' x dimension', 1),
                    _number(width, label+' y dimension', 1))


def parse_map_json(data, defaults=None):
    """Accept a full map object or an obstacle list using current map settings.

    Rectangles use top-left x/y and length/width (x/y extents), or width/height.
    Circles use center x/y and radius. Size may also contain those dimensions.
    """
    settings = dict(DEFAULTS)
    if defaults is not None:
        settings.update(defaults)
    if isinstance(data, list):
        obstacles = data
    else:
        data = _fields(data, ('width', 'height', 'start', 'goal', 'clearance', 'obstacles'), 'Map')
        obstacles = data.pop('obstacles', [])
        settings.update(data)
    if not isinstance(obstacles, list):
        raise ValueError('obstacles must be a list of shape objects')
    spec = MapSpec(_number(settings['width'], 'Map width', 2),
                   _number(settings['height'], 'Map height', 2),
                   _point(settings['start'], 'Start'), _point(settings['goal'], 'Goal'),
                   tuple(_obstacle(value, index) for index, value in enumerate(obstacles)),
                   _number(settings['clearance'], 'Clearance'))
    spec.validate()
    return spec


def load_map_json(filename, defaults=None):
    def reject_constant(value):
        raise ValueError('JSON numbers must be finite: '+value)

    path = Path(filename).expanduser().resolve()
    with path.open(encoding='utf-8-sig') as stream:
        contents = stream.read()
    if not contents.strip():
        raise ValueError('{} is empty. Save the JSON contents before importing.'.format(path))
    try:
        data = json.loads(contents, object_pairs_hook=_object, parse_constant=reject_constant)
    except json.JSONDecodeError as error:
        hint = (' Remove Markdown code fences; the file must contain only JSON.'
                if contents.lstrip().startswith('```') else '')
        raise ValueError('Invalid JSON in {} at line {}, column {}: {}.{}'.format(
            path, error.lineno, error.colno, error.msg, hint)) from error
    return parse_map_json(data, defaults)
