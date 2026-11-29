import re

_AR_DIGITS = str.maketrans('٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹', '01234567890123456789')
_DIAC = re.compile(r'[\u064B-\u065F\u0670\u0640]')   # tashkeel + tatweel
_WS = re.compile(r'\s+')


def normalize_text(s):
    """Light cleaning only: keep the words, the model understands Arabic dialects itself."""
    if s is None:
        return ''
    s = str(s)
    if s.strip().lower() == 'nan':
        return ''
    s = _DIAC.sub('', s).translate(_AR_DIGITS).lower()
    return _WS.sub(' ', s).strip()


def normalize_label(s):
    return _WS.sub(' ', str(s).replace('\u0640', '')).strip()
