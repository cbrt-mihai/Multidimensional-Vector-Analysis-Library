from datetime import datetime, timezone

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _parse_date(s):
    """Try every date format in supported_encodings['dates'] and return the
    first successfully parsed datetime, or None if none match."""
    for fmt in supported_encodings["dates"]:
        try:
            return datetime.strptime(str(s), fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


supported_encodings = {
    "boolean": {
        "yes": 1, "no": 0,
        "true": 1, "false": 0,
    },
    "dates": [
        "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y",
        "%Y-%m-%d", "%Y.%m.%d", "%Y/%m/%d",
        "%m/%d/%Y", "%m-%d-%Y", "%m.%d.%Y",
        "%d/%m/%y", "%d-%m-%y", "%d.%m.%y",
        "%y/%m/%d", "%y-%m-%d", "%y.%m.%d",
    ],
    "days": {
        # Full names
        "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
        "friday": 4, "saturday": 5, "sunday": 6,
        # Abbreviations
        "mon": 0, "tue": 1, "wed": 2, "thu": 3,
        "fri": 4, "sat": 5, "sun": 6,
    },
    "months": {
        # Full names
        "january": 0, "february": 1, "march": 2, "april": 3,
        "may": 4, "june": 5, "july": 6, "august": 7,
        "september": 8, "october": 9, "november": 10, "december": 11,
        # Abbreviations
        "jan": 0, "feb": 1, "mar": 2, "apr": 3,
        "jun": 5, "jul": 6, "aug": 7,
        "sep": 8, "oct": 9, "nov": 10, "dec": 11,
    },
    "ordinal_categorical": {
        "low": 0, "lo": 0,
        "medium": 1, "med": 1,
        "high": 2, "hi": 2,
    },
}


def encode(s, encoding_type):
    """
    Encode a single value given a known encoding type.

    - For dict-based types (boolean, days, months, ordinal_categorical):
      plain dict lookup returning the mapped integer.
    - For 'dates': parses the string using known format patterns and
      returns the number of days since the Unix epoch (1970-01-01),
      preserving the natural ordinal ordering of dates.

    Returns None if the encoding type is unknown or the value cannot be encoded.
    """
    if encoding_type == "dates":
        dt = _parse_date(s)
        if dt is None:
            return None
        return (dt - _EPOCH).days

    mapping = supported_encodings.get(encoding_type)
    if mapping is None:
        return None
    return mapping.get(str(s).lower(), None)


def detect_encoding_type(column):
    """
    Inspect the unique non-null values of a pandas Series and return the
    name of the first matching encoding type from supported_encodings,
    or None if no encoding applies.

    Matching requires that *all* unique values in the column are covered
    by the candidate encoding.
    """
    unique_values = [str(v).lower() for v in column.dropna().unique()]
    if not unique_values:
        return None

    for encoding_type, mapping in supported_encodings.items():
        if all(v in mapping for v in unique_values):
            return encoding_type

    return None


def encode_column(column, skip_columns=None):
    """
    Attempt to encode a non-numeric pandas Series into numeric values.

    Detects the encoding type automatically, then maps every value to its
    numeric equivalent.  Returns a tuple of (encoded_series, encoding_type)
    where encoding_type is None and the series is unchanged if no supported
    encoding was detected.

    Parameters
    ----------
    column : pandas.Series
        The column to encode.  ``column.name`` is used to check against
        ``skip_columns``.
    skip_columns : list or None
        An optional collection of column names that should never be encoded.
        When ``column.name`` is found in this list the column is returned
        unchanged with an encoding_type of None, regardless of its content.
    """
    if skip_columns and column.name in skip_columns:
        return column, None

    encoding_type = detect_encoding_type(column)
    if encoding_type is None:
        return column, None

    encoded = column.map(lambda v: encode(v, encoding_type))
    return encoded, encoding_type