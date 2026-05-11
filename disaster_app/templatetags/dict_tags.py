from django import template

register = template.Library()

@register.filter
def get_item(dictionary, key):
    if isinstance(dictionary, dict):
        return dictionary.get(key)
    return None

@register.filter
def attr(obj, attr_name):
    if obj is None:
        return None
    try:
        return getattr(obj, attr_name)
    except AttributeError:
        return None

@register.filter
def pct(value, digits=1):
    try:
        return f"{float(value) * 100:.{int(digits)}f}%"
    except (TypeError, ValueError):
        return "0.0%"

@register.filter
def pct_width(value):
    try:
        return max(0, min(100, float(value) * 100))
    except (TypeError, ValueError):
        return 0
