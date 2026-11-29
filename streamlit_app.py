import io
import json
from copy import copy

import pandas as pd
import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from openpyxl import load_workbook
from openpyxl.styles import PatternFill
from openpyxl.utils import get_column_letter
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from textutils import normalize_text

st.set_page_config(page_title='Call-note classifier', page_icon='📞', layout='wide')
torch.set_num_threads(2)

if 'HF_REPO_ID' not in st.secrets:
    st.error('Missing secret HF_REPO_ID. Add it in Manage app > Settings > Secrets, then reboot the app.')
    st.stop()
REPO_ID = st.secrets['HF_REPO_ID']
HF_TOKEN = st.secrets.get('HF_TOKEN', None)
DEFAULT_THRESHOLD = float(st.secrets.get('CONF_THRESHOLD', 0.85))
QUANTIZE = str(st.secrets.get('QUANTIZE', 'false')).lower() == 'true'
MAX_LEN = 128

# ---------- optional password gate (set APP_PASSWORD in secrets) ----------
pw = st.secrets.get('APP_PASSWORD', None)
if pw and not st.session_state.get('auth'):
    entered = st.text_input('Password', type='password')
    if entered and entered == pw:
        st.session_state['auth'] = True
        st.rerun()
    elif entered:
        st.error('Wrong password')
    st.stop()


@st.cache_resource(ttl=6 * 3600, show_spinner='Loading model from Hugging Face...')
def load_model(repo_id, token):
    tok = AutoTokenizer.from_pretrained(repo_id, token=token)
    model = AutoModelForSequenceClassification.from_pretrained(repo_id, token=token).float().eval()
    if QUANTIZE:  # int8 = about 3x less RAM, tiny accuracy change: re-check before using it
        model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    try:
        info = json.load(open(hf_hub_download(repo_id, 'model_info.json', token=token), encoding='utf-8'))
    except Exception:
        info = {}
    return tok, model, info


def classify(texts, tok, model, threshold, batch_size=32):
    norm = [normalize_text(t) for t in texts]
    id2label = model.config.id2label
    probs = []
    for i in range(0, len(norm), batch_size):
        enc = tok(norm[i:i + batch_size], truncation=True, max_length=MAX_LEN,
                  padding=True, return_tensors='pt')
        with torch.no_grad():
            probs.extend(torch.softmax(model(**enc).logits.float(), -1).numpy())
    rows = []
    for n, p in zip(norm, probs):
        k = int(p.argmax()); conf = float(p[k]); empty = n == ''
        rows.append({'predicted_label': None if empty else id2label[k],
                     'confidence': round(conf, 4),
                     'needs_review': bool(empty or conf < threshold)})
    return pd.DataFrame(rows)


RESULT_HEADERS = ['predicted_label', 'confidence', 'needs_review']
REVIEW_FILL = PatternFill('solid', start_color='FFF2CC', end_color='FFF2CC')


def annotate_workbook(file_bytes, sheet_name, text_col, tok, model, threshold, highlight=True):
    """Add 3 result columns to the uploaded workbook IN PLACE.
    Original cells are never rewritten, so values, data types, number formats, fonts, fills,
    borders, column widths, merged cells and the other sheets stay exactly as they were."""
    wb = load_workbook(io.BytesIO(file_bytes))
    if sheet_name not in wb.sheetnames:
        raise ValueError(f'Sheet "{sheet_name}" not found. Sheets: {wb.sheetnames}')
    ws = wb[sheet_name]

    header_row = text_c = None
    for r in range(1, min(ws.max_row, 30) + 1):
        for c in range(1, ws.max_column + 1):
            v = ws.cell(r, c).value
            if v is not None and str(v).strip() == text_col:
                header_row, text_c = r, c
                break
        if header_row:
            break
    if header_row is None:
        raise ValueError(f'Column "{text_col}" not found in the first 30 rows of sheet "{sheet_name}".')

    headers, last_c = {}, 0
    for c in range(1, ws.max_column + 1):
        v = ws.cell(header_row, c).value
        if v is not None and str(v).strip() != '':
            headers[str(v).strip()] = c
            last_c = max(last_c, c)
    res_cols, nxt = {}, last_c + 1
    for h in RESULT_HEADERS:               # re-use the columns if the file was already classified
        if h in headers:
            res_cols[h] = headers[h]
        else:
            res_cols[h] = nxt
            nxt += 1

    first, last = header_row + 1, ws.max_row
    n = max(last - first + 1, 0)
    raw = [ws.cell(r, text_c).value for r in range(first, last + 1)]
    if any(isinstance(v, str) and v.startswith('=') for v in raw):   # formulas: use cached results
        wbv = load_workbook(io.BytesIO(file_bytes), data_only=True, read_only=True)
        raw = [row[0].value for row in wbv[sheet_name].iter_rows(
            min_row=first, max_row=last, min_col=text_c, max_col=text_c)]
        raw += [None] * (n - len(raw))
    texts = ['' if v is None else str(v) for v in raw]

    idx = [i for i, t in enumerate(texts) if normalize_text(t)]
    res = classify([texts[i] for i in idx], tok, model, threshold) if idx else pd.DataFrame(columns=RESULT_HEADERS)

    hdr_style = ws.cell(header_row, last_c)
    for h, c in res_cols.items():
        cell = ws.cell(header_row, c, h)
        if c > last_c:
            cell._style = copy(hdr_style._style)
        ws.column_dimensions[get_column_letter(c)].width = 18
    for k, i in enumerate(idx):
        r = first + i
        label, conf, review = res.iloc[k]['predicted_label'], float(res.iloc[k]['confidence']), bool(res.iloc[k]['needs_review'])
        for h, val in zip(RESULT_HEADERS, (label, conf, review)):
            c = res_cols[h]
            cell = ws.cell(r, c)
            if c > last_c:
                cell._style = copy(ws.cell(r, last_c)._style)   # same look as the row's last column
            cell.value = val
            cell.number_format = '0.0000' if h == 'confidence' else 'General'
            if highlight and review:
                cell.fill = REVIEW_FILL

    out = io.BytesIO()
    wb.save(out)
    preview = pd.DataFrame({'excel_row': [first + i for i in idx],
                            'text': [texts[i] for i in idx]})
    preview = pd.concat([preview, res.reset_index(drop=True)], axis=1)
    return out.getvalue(), preview


tok, model, info = load_model(REPO_ID, HF_TOKEN)

# ------------------------------- sidebar -------------------------------
with st.sidebar:
    st.header('Model')
    st.write('Version:', info.get('version', 'unknown'))
    if info.get('val'):
        st.write(f"Validation macro-F1: {info['val']['macro_f1']:.3f}")
    if info.get('test') and info['test'].get('macro_f1') is not None:
        st.write(f"Test macro-F1: {info['test']['macro_f1']:.3f}")
    st.caption(f"Published: {info.get('pushed_at', '-')}")
    threshold = st.slider('Confidence threshold (below = needs review)', 0.5, 0.99, DEFAULT_THRESHOLD, 0.01)
    if st.button('Check for a newer model'):
        st.cache_resource.clear()
        st.rerun()

st.title('📞 Call-note classifier: ناجحة / غير ناجحة')
tab1, tab2 = st.tabs(['Single note', 'Excel file'])

with tab1:
    text = st.text_area('Note (Arabic, English or mixed)', height=150)
    if st.button('Classify', type='primary') and text.strip():
        r = classify([text], tok, model, threshold).iloc[0]
        if r.predicted_label is None:
            st.warning('Empty note after cleaning.')
        else:
            st.subheader(r.predicted_label)
            st.progress(float(r.confidence), text=f'confidence {r.confidence:.1%}')
            if r.needs_review:
                st.warning('Low confidence: please review manually.')

with tab2:
    st.caption('Your workbook is returned with the same formatting, data types and sheets. '
               'Three result columns are added to the right of the last column of the chosen sheet.')
    up = st.file_uploader('Workbook (.xlsx)', type=['xlsx'])
    c1, c2 = st.columns(2)
    sheet = c1.text_input('Sheet name', 'Data')
    col = c2.text_input('Text column', 'Notes')
    highlight = st.checkbox('Highlight low-confidence rows (new cells only)', True)
    if up is not None and st.button('Classify file', type='primary'):
        try:
            with st.spinner('Classifying...'):
                data, preview = annotate_workbook(up.getvalue(), sheet, col, tok, model, threshold, highlight)
            st.session_state['result'] = (up.name, data, preview)
        except ValueError as e:
            st.session_state.pop('result', None)
            st.error(str(e))
    if 'result' in st.session_state:
        name, data, preview = st.session_state['result']
        m1, m2, m3 = st.columns(3)
        m1.metric('Rows classified', len(preview))
        m2.metric('ناجحة', int((preview.predicted_label == 'ناجحة').sum()))
        m3.metric('Needs review', int(preview.needs_review.sum()))
        st.dataframe(preview, use_container_width=True)
        st.download_button('Download classified workbook (.xlsx)', data, f'classified_{name}',
                           'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
