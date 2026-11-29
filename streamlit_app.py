import io
import json

import pandas as pd
import streamlit as st
import torch
from huggingface_hub import hf_hub_download, HfApi
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from textutils import normalize_text

st.set_page_config(page_title='Call-note classifier', page_icon='📞', layout='wide')
torch.set_num_threads(2)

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

st.write('Repo id:', repr(REPO_ID))
st.write('Token present:', bool(HF_TOKEN),
         '| starts with hf_:', str(HF_TOKEN).startswith('hf_'),
         '| length:', len(str(HF_TOKEN or '')))
try:
    api = HfApi(token=HF_TOKEN)
    st.write('Token belongs to:', api.whoami()['name'])
    st.write('Files in repo:', api.list_repo_files(REPO_ID))
except Exception as e:
    st.error(f'{type(e).__name__}: {str(e)[:300]}')
st.stop()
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
    up = st.file_uploader('Workbook (.xlsx)', type=['xlsx'])
    c1, c2 = st.columns(2)
    sheet = c1.text_input('Sheet name', 'Data')
    col = c2.text_input('Text column', 'Notes')
    if up is not None and st.button('Classify file', type='primary'):
        df = pd.read_excel(up, sheet_name=sheet, engine='openpyxl', dtype=str)
        df.columns = [str(c).strip() for c in df.columns]
        if col not in df.columns:
            st.error(f'Column "{col}" not found. Columns: {list(df.columns)}')
        else:
            with st.spinner(f'Classifying {len(df)} rows...'):
                res = classify(df[col].fillna('').tolist(), tok, model, threshold)
            out = pd.concat([df.reset_index(drop=True), res], axis=1)
            m1, m2, m3 = st.columns(3)
            m1.metric('Rows', len(out))
            m2.metric('ناجحة', int((out.predicted_label == 'ناجحة').sum()))
            m3.metric('Needs review', int(out.needs_review.sum()))
            st.dataframe(out, use_container_width=True)
            buf = io.BytesIO()
            out.to_excel(buf, index=False)
            st.download_button('Download results (.xlsx)', buf.getvalue(), 'predictions.xlsx',
                               'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
