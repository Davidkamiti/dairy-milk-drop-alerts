"""Farm file in, alert table out."""
from .prepare import prepare_farm_data
from .features import make_features
from .alerts import add_alerts


def analyse(raw, herd_name="my_farm", dayfirst=True):
    """Clean the file, build features, add alerts. Returns (table, report)."""
    clean, report = prepare_farm_data(raw, herd_name=herd_name, dayfirst=dayfirst)
    table = add_alerts(make_features(clean))
    return table, report
