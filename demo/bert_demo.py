"""
BERT demo for CS-320 project P09 (Group 03).

Two fine-tuned BERT-base models behind one interface:
  - News topic  (AG News, 4 classes)       checkpoint from milestone M4
  - Movie-review sentiment (SST-2, 2 classes) checkpoint from milestone M3

Every prediction also returns the 12 x 12 self-attention maps, which are shown as
  1. token importance (gradient x input, attention rollout, or [CLS] attention of a chosen layer/head)
  2. a token-by-token attention heatmap for any layer and head

Run in Colab (after mounting Drive):
    import bert_demo
    bert_demo.launch(share=True)
"""
import html
import inspect
import os

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

# ----------------------------------------------------------------------------- configuration
MODEL_NAME = "bert-base-uncased"
DRIVE = os.environ.get("BERT_DRIVE", "/content/drive/MyDrive")
M4_DIR = os.environ.get("BERT_M4_DIR", f"{DRIVE}/BERT_M4")
M3_DIR = os.environ.get("BERT_M3_DIR", f"{DRIVE}/BERT_M3")

# Where the fine-tuned weights live. By default: Google Drive (folders BERT_M4 and BERT_M3).
# To run on a fresh runtime WITHOUT Drive, upload the .pt files to a GitHub Release (or any direct-download link) and put the
# links below, or set the environment variables BERT_URL_AGNEWS / BERT_URL_SST2. The file is then downloaded once to LOCAL_DIR.
LOCAL_DIR = os.environ.get("BERT_LOCAL_DIR", "/content/checkpoints")
URLS = {"News topic (AG News)": os.environ.get("BERT_URL_AGNEWS", ""),
        "Movie-review sentiment (SST-2)": os.environ.get("BERT_URL_SST2", "")}

TASKS = {
    "News topic (AG News)": dict(
        ckpt=f"{M4_DIR}/best_Baseline.pt", pooling="cls", max_len=128,
        labels=["World", "Sports", "Business", "Sci/Tech"],
        about="Fine-tuned on 108,000 AG News articles (lr 2e-5, batch 16, 3 epochs, max length 128).",
        score="94.46% accuracy and 0.9446 macro-F1 on the official test set (TF-IDF + logistic regression: 92.05%).",
        placeholder="Paste a news headline or a short article..."),
    "Movie-review sentiment (SST-2)": dict(
        ckpt=f"{M3_DIR}/best_model.pt", pooling="pooler", max_len=128,
        labels=["Negative", "Positive"],
        about="Fine-tuned on the 67,349 SST-2 training sentences (the paper's reproduction task).",
        score="93.12% accuracy on the SST-2 validation set (the paper reports 93.5% on the GLUE test set).",
        placeholder="Type a movie-review sentence..."),
}

EXAMPLES = [
    ["News topic (AG News)", "The striker scored twice in the second half as the home side beat their rivals 3-1 and moved top of the league."],
    ["News topic (AG News)", "Oil prices climbed to a record high on Tuesday as investors worried about supply, pushing stock markets lower."],
    ["News topic (AG News)", "Researchers released a new open-source chip design and a software update that doubles the speed of mobile processors."],
    ["News topic (AG News)", "Foreign ministers from several countries met in Geneva to discuss a ceasefire and the delivery of humanitarian aid."],
    ["Movie-review sentiment (SST-2)", "A beautifully shot film with a script that never lets you down."],
    ["Movie-review sentiment (SST-2)", "The plot is predictable and the acting is so flat that it is hard to care about anyone on screen."],
    ["Movie-review sentiment (SST-2)", "It is not a bad movie, but it is not a good one either."],
]

NAVY, BLUE, TEAL, RED, GREY = "#0B2545", "#1B6CA8", "#2A9D8F", "#C0392B", "#8A94A6"
MID = "#7C8BA1"   # neutral text colour for figures: readable on both light and dark pages
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# static fallback for the results tab (values copied from notebook 05, milestone M4)
ABLATION_FALLBACK = pd.DataFrame({
    "Experiment": ["Baseline", "A1 Learning rate", "A2 Batch size", "A3 Epochs", "A4 Max length", "A5 Mean pooling", "A6 Frozen layers"],
    "Change": ["lr 2e-5, batch 16, 3 epochs, length 128, [CLS]", "lr 3e-5", "batch 32", "4 epochs", "length 256",
               "mean pooling", "first 6 layers frozen"],
    "Validation accuracy (%)": [94.83, 94.74, 94.72, 94.65, 94.83, 94.73, 94.67],
    "Validation macro-F1": [0.9483, 0.9474, 0.9472, 0.9465, 0.9484, 0.9473, 0.9468],
    "Training time (min)": [39.09, 39.22, 33.20, 53.83, 42.52, 41.43, 31.38]})
COMPARISON_FALLBACK = pd.DataFrame({
    "Model": ["TF-IDF + Logistic Regression", "BERT-base-uncased (fine-tuned)"],
    "Test accuracy (%)": [92.05, 94.46], "Test macro-F1": [0.9203, 0.9446]})
CONFUSION_FALLBACK = pd.DataFrame(
    [[1809, 11, 47, 33], [13, 1874, 9, 4], [34, 5, 1726, 135], [28, 10, 92, 1770]],
    index=["World", "Sports", "Business", "Sci/Tech"], columns=["World", "Sports", "Business", "Sci/Tech"])


# ----------------------------------------------------------------------------- model
class BertClassifier(nn.Module):
    """Same parameter names as the notebooks (bert.*, classifier.*), so the checkpoints load directly.
    Eager attention is required so that the attention maps can be returned."""

    def __init__(self, n_labels, pooling):
        super().__init__()
        self.bert = AutoModel.from_pretrained(MODEL_NAME, attn_implementation="eager")
        self.pooling = pooling
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(self.bert.config.hidden_size, n_labels)

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, inputs_embeds=None):
        out = self.bert(input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                        token_type_ids=token_type_ids, output_attentions=True)
        if out.attentions is None:
            raise RuntimeError("The model did not return attentions. Load it with attn_implementation='eager'.")
        if self.pooling == "pooler":
            vec = out.pooler_output
        elif self.pooling == "mean":
            m = attention_mask.unsqueeze(-1).float()
            vec = (out.last_hidden_state * m).sum(1) / m.sum(1).clamp(min=1)
        else:
            vec = out.last_hidden_state[:, 0]
        return self.classifier(self.dropout(vec)), out.attentions


_BUNDLES = {}


def _state_dict_from(ckpt):
    if isinstance(ckpt, dict):
        for key in ("model_state", "state_dict", "model_state_dict"):
            if key in ckpt:
                return ckpt[key]
    return ckpt


def get_bundle(task):
    """Load (once) the tokenizer and the fine-tuned model of a task."""
    if task in _BUNDLES:
        return _BUNDLES[task]
    cfg = TASKS[task]
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = BertClassifier(len(cfg["labels"]), cfg["pooling"])
    state = _state_dict_from(torch.load(cfg["ckpt"], map_location="cpu"))
    state = {k.replace("module.", "", 1): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.endswith("position_ids")]
    if missing:
        raise RuntimeError(f"Checkpoint does not match the model. Missing keys: {missing[:5]}")
    model.to(DEVICE).eval()
    _BUNDLES[task] = (tok, model, cfg)
    return _BUNDLES[task]


def ensure_checkpoint(task):
    """Return the path of the task's weights: the Drive path if it exists, else a local copy (downloaded once from URLS)."""
    cfg = TASKS[task]
    if os.path.exists(cfg["ckpt"]):
        return cfg["ckpt"]
    local = os.path.join(LOCAL_DIR, os.path.basename(cfg["ckpt"]))
    if os.path.exists(local):
        cfg["ckpt"] = local
        return local
    url = URLS.get(task, "")
    if url:
        import urllib.request
        os.makedirs(LOCAL_DIR, exist_ok=True)
        print(f"Downloading the weights for '{task}' (about 440 MB) ...")
        urllib.request.urlretrieve(url, local)
        cfg["ckpt"] = local
        return local
    return None


def available_tasks():
    """Tasks whose weights are on Drive, already downloaded, or downloadable from URLS."""
    return [t for t in TASKS if ensure_checkpoint(t)]


def analyse_text(task, text):
    """Run one text through the model. Returns tokens, probabilities, all attention maps [layers, heads, T, T]
    and a gradient x input saliency for the predicted class."""
    tok, model, cfg = get_bundle(task)
    enc = tok(text, truncation=True, max_length=cfg["max_len"], return_tensors="pt")
    n_full = len(tok(text, truncation=False, verbose=False)["input_ids"])
    ids = enc["input_ids"].to(DEVICE)
    mask = enc["attention_mask"].to(DEVICE)
    tt = enc.get("token_type_ids", torch.zeros_like(enc["input_ids"])).to(DEVICE)
    with torch.enable_grad():
        emb = model.bert.embeddings.word_embeddings(ids).detach().requires_grad_(True)
        logits, attentions = model(attention_mask=mask, token_type_ids=tt, inputs_embeds=emb)
        k = int(logits.argmax(-1))
        grad = torch.autograd.grad(logits[0, k], emb)[0]
    saliency = (grad * emb).detach().float().norm(dim=-1)[0].cpu().numpy()
    probs = torch.softmax(logits.detach().float(), dim=-1)[0].cpu().numpy()
    attn = torch.stack([a[0].detach() for a in attentions]).float().cpu().numpy()  # [L, H, T, T]
    return {"task": task, "tokens": tok.convert_ids_to_tokens(enc["input_ids"][0]), "probs": probs,
            "attn": attn, "saliency": saliency, "n_tokens": ids.shape[1], "n_full": n_full}


# ----------------------------------------------------------------------------- attention views
def head_attention(attn, layer, head):
    a = attn[int(layer) - 1]
    return a.mean(0) if head == "All heads (mean)" else a[int(head) - 1]


METHOD_GRAD = "Gradient x input (what drives the prediction)"
METHOD_ROLLOUT = "Attention rollout (all layers)"
METHOD_CLS = "[CLS] attention of the chosen layer and head"


def importance_scores(res, method, layer, head):
    """Importance of every token for the prediction. [CLS] and [SEP] are set to 0."""
    attn = res["attn"]
    n_layers, _, T, _ = attn.shape
    if method == METHOD_GRAD:
        row = res["saliency"]
    elif method == METHOD_ROLLOUT:
        A = attn.mean(1)                                   # mean over heads: [L, T, T]
        A = 0.5 * A + 0.5 * np.eye(T)[None]                # add the residual connection
        A = A / A.sum(-1, keepdims=True)
        rollout = A[0]
        for l in range(1, n_layers):
            rollout = A[l] @ rollout
        row = rollout[0]
    else:
        row = head_attention(attn, layer, head)[0]
    score = np.zeros(T)
    if T > 2:
        inner = row[1:T - 1]
        score[1:T - 1] = inner / (inner.max() + 1e-12)
    return score


def tokens_html(tokens, score):
    parts = []
    for i, (t, s) in enumerate(zip(tokens, score)):
        if t in ("[CLS]", "[SEP]"):
            parts.append(f'<span style="display:inline-block;margin:2px 3px;padding:2px 7px;border-radius:6px;'
                         f'background:var(--chip);color:{GREY};font-size:12px">{t}</span>')
            continue
        piece = t.startswith("##")
        text = html.escape(t[2:] if piece else t)
        alpha = 0.06 + 0.84 * float(s)
        colour = "#fff" if alpha > 0.55 else "var(--head)"
        parts.append(f'<span title="importance {s:.2f}" style="display:inline-block;margin:2px {"0" if piece else "3px"} 2px '
                     f'{"0" if piece else "3px"};padding:2px 6px;border-radius:6px;background:rgba(27,108,168,{alpha:.2f});'
                     f'color:{colour};font-size:15px">{text}</span>')
    return '<div style="line-height:2.1;padding:6px 2px">' + "".join(parts) + "</div>"


def _soft(fig, *axes):
    """Transparent figure with neutral text, so it looks right on a light or a dark page."""
    fig.patch.set_alpha(0)
    for ax in axes:
        ax.set_facecolor("none")
        ax.tick_params(colors=MID, labelcolor=MID)
        ax.xaxis.label.set_color(MID); ax.yaxis.label.set_color(MID)
        for t in (ax.title, ax._left_title, ax._right_title):
            t.set_color(MID)
        for sp in ax.spines.values():
            sp.set_color(MID)


def bar_figure(tokens, score, title):
    idx = [i for i, t in enumerate(tokens) if t not in ("[CLS]", "[SEP]")]
    idx = sorted(idx, key=lambda i: -score[i])[:10]
    fig, ax = plt.subplots(figsize=(8.6, 3.3))
    ax.barh([tokens[i] for i in idx][::-1], [score[i] for i in idx][::-1], color=BLUE)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Relative importance (top token = 1)")
    ax.set_title(title, fontsize=11, loc="left", fontweight="bold")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    _soft(fig, ax)
    fig.tight_layout()
    return fig


def heatmap_figure(tokens, attn, layer, head, max_tokens=40):
    mat = head_attention(attn, layer, head)
    n = min(len(tokens), max_tokens)
    mat, labels = mat[:n, :n], tokens[:n]
    fig, ax = plt.subplots(figsize=(max(5.2, 0.34 * n + 2.2), max(4.4, 0.3 * n + 1.8)))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=float(mat.max()) or 1.0)
    ax.set_xticks(range(n)); ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_yticks(range(n)); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Token being looked at (key)")
    ax.set_ylabel("Token that is looking (query)")
    which = "all heads (mean)" if head == "All heads (mean)" else f"head {head}"
    note = f"  (first {n} of {len(tokens)} tokens)" if n < len(tokens) else ""
    ax.set_title(f"Layer {int(layer)}, {which}{note}", fontsize=11, loc="left", fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.ax.tick_params(colors=MID, labelcolor=MID); cb.outline.set_edgecolor(MID)
    _soft(fig, ax)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- UI helpers
CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Source+Serif+4:opsz,wght@8..60,600;8..60,700&display=swap');
:root {{ --bg: #F6F8FB; --card: #FFFFFF; --line: #DCE3EE; --head: #0B2545; --text2: #3E4A5E; --muted: #5B6577; --soft: #EEF4FB; --chip: #EEF1F6; --track: #E8EDF4; --fill: #9DB6D1; --best: #0B2545; --btn: #0B2545; --shadow: rgba(11,37,69,.07); }}
.dark {{ --bg: #0E1621; --card: #162234; --line: #2A3B54; --head: #EAF1FB; --text2: #B9C6D8; --muted: #94A5BD; --soft: #14283F; --chip: #223149; --track: #2A3B54; --fill: #4B6A8F; --best: #5AA9E6; --btn: #2F5D9A; --shadow: rgba(0,0,0,.35); }}
.gradio-container {{ max-width: 1220px !important; margin: auto; font-family: 'Inter', 'Segoe UI', Arial, sans-serif !important; background: var(--bg) !important; }}
button[role="tab"] {{ font-weight: 600 !important; font-size: 14px !important; padding: 12px 22px !important; color: var(--muted) !important; }}
button[role="tab"][aria-selected="true"] {{ color: var(--head) !important; border-bottom: 3px solid {BLUE} !important; }}
button.primary, .primary {{ background: var(--btn) !important; border-color: var(--btn) !important; color: #fff !important; font-weight: 600 !important; }}
button.primary:hover {{ background: #13315C !important; }}

/* masthead */
.mast {{ background: var(--card); border: 1px solid var(--line); border-top: 0; border-radius: 0 0 10px 10px; box-shadow: 0 2px 10px var(--shadow);
         overflow: hidden; margin-bottom: 12px; }}
.mast .bar {{ height: 6px; background: linear-gradient(90deg, #0B2545 0%, #1B6CA8 68%, #B08D3C 100%); }}
.mast .row {{ display: flex; align-items: center; justify-content: space-between; gap: 24px; padding: 20px 30px; flex-wrap: wrap; }}
.mast .brand {{ display: flex; align-items: center; gap: 18px; flex: 1 1 520px; min-width: 0; }}
.mast .eyebrow {{ font-size: 11px; letter-spacing: .16em; text-transform: uppercase; color: #B08D3C; font-weight: 700; }}
.mast .title {{ font-family: 'Source Serif 4', Georgia, serif; font-size: 26px; font-weight: 700; color: var(--head); line-height: 1.15; margin: 3px 0 4px 0; }}
.mast .sub {{ font-size: 13.5px; color: var(--muted); max-width: 560px; line-height: 1.5; }}
.mast .stats {{ display: flex; gap: 16px; flex: 0 0 auto; }}
.mast .stat {{ border-left: 1px solid var(--line); padding-left: 14px; }}
.mast .stat b {{ display: block; font-family: 'Source Serif 4', Georgia, serif; font-size: 24px; color: var(--head); line-height: 1.1; }}
.mast .stat span {{ font-size: 10.5px; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); font-weight: 600; }}

/* section labels and notes */
.sec {{ font-family: 'Source Serif 4', Georgia, serif; font-size: 20px; font-weight: 700; color: var(--head); margin: 18px 0 8px 0; padding-bottom: 7px;
        border-bottom: 1px solid var(--line); position: relative; }}
.sec::after {{ content: ""; position: absolute; left: 0; bottom: -1px; width: 58px; height: 3px; background: #B08D3C; }}
.sec .n {{ color: #B08D3C; margin-right: 8px; }}
.note {{ font-size: 13px; color: var(--text2); background: var(--soft); border-left: 3px solid {BLUE}; border-radius: 0 6px 6px 0; padding: 10px 14px; line-height: 1.6; }}
.minfo {{ background: var(--card); border: 1px solid var(--line); border-radius: 6px; padding: 12px 16px; font-size: 13px; color: var(--text2); line-height: 1.6; }}
.minfo b {{ color: var(--head); }}

/* prediction card */
.res {{ background: var(--card); border: 1px solid var(--line); border-top: 3px solid var(--best); border-radius: 6px; padding: 18px 22px; box-shadow: 0 1px 4px var(--shadow); }}
.res .top {{ display: flex; justify-content: space-between; align-items: flex-end; gap: 16px; margin-bottom: 14px; }}
.res .k {{ font-size: 10.5px; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); font-weight: 700; }}
.res .v {{ font-family: 'Source Serif 4', Georgia, serif; font-size: 38px; font-weight: 700; color: var(--head); line-height: 1.15; }}
.res .cv {{ font-family: 'Source Serif 4', Georgia, serif; font-size: 30px; font-weight: 700; color: {TEAL}; line-height: 1.15; text-align: right; }}
.res .row {{ display: grid; grid-template-columns: 92px 1fr 56px; align-items: center; gap: 10px; margin: 7px 0; font-size: 13px; color: var(--text2); }}
.res .track {{ background: var(--track); border-radius: 4px; height: 12px; overflow: hidden; }}
.res .fill {{ height: 100%; border-radius: 4px; background: var(--fill); }}
.res .row.best .fill {{ background: var(--best); }}
.res .row.best {{ font-weight: 700; color: var(--head); }}
.res .pc {{ text-align: right; font-variant-numeric: tabular-nums; }}
.res .meta {{ margin-top: 12px; padding-top: 10px; border-top: 1px solid var(--line); font-size: 12px; color: var(--muted); line-height: 1.5; }}
.res.empty {{ border-top-color: var(--line); color: var(--muted); font-size: 14px; text-align: center; padding: 46px 22px; }}

/* kpi strip */
.kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 6px 0 4px 0; }}
.kpi {{ background: var(--card); border: 1px solid var(--line); border-top: 3px solid {BLUE}; border-radius: 6px; padding: 14px 18px; box-shadow: 0 1px 4px var(--shadow); }}
.kpi .l {{ font-size: 10.5px; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); font-weight: 700; }}
.kpi .v {{ font-family: 'Source Serif 4', Georgia, serif; font-size: 31px; font-weight: 700; color: var(--head); line-height: 1.2; }}
.kpi .s {{ font-size: 12px; color: var(--muted); }}

/* pipeline (about) */
.pipe {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin: 8px 0 6px 0; }}
.pipe .p {{ background: var(--card); border: 1px solid var(--line); border-radius: 6px; padding: 14px 14px; box-shadow: 0 1px 4px var(--shadow); }}
.pipe .p b {{ display: flex; align-items: center; justify-content: center; width: 26px; height: 26px; border-radius: 50%; background: var(--btn); color: #fff; font-size: 13px; margin-bottom: 8px; }}
.pipe .p span {{ font-family: 'Source Serif 4', Georgia, serif; font-weight: 700; color: var(--head); font-size: 16px; display: block; }}
.pipe .p i {{ font-style: normal; font-size: 12.5px; color: var(--muted); line-height: 1.5; display: block; margin-top: 3px; }}
.cards2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 8px; }}
.cardx {{ background: var(--card); border: 1px solid var(--line); border-top: 3px solid #B08D3C; border-radius: 6px; padding: 16px 20px; box-shadow: 0 1px 4px var(--shadow); font-size: 13.5px; color: var(--text2); line-height: 1.65; }}
.cardx h4 {{ font-family: 'Source Serif 4', Georgia, serif; font-size: 18px; color: var(--head); margin: 0 0 6px 0; }}

/* footer */
.footer {{ margin-top: 30px; background: #0B2545; color: #C9D5E6; border-radius: 10px; padding: 28px 34px 18px 34px; font-size: 12.5px; line-height: 1.7; }}
.footer .cols {{ display: grid; grid-template-columns: 1.5fr 1fr 1fr; gap: 34px; }}
.footer .cols > div {{ color: #C9D5E6 !important; }}
.footer .h {{ font-family: 'Source Serif 4', Georgia, serif; color: #fff !important; font-size: 16px; font-weight: 700; margin-bottom: 8px; }}
.footer a {{ color: #E3C98A !important; text-decoration: none; }}
.footer .base {{ border-top: 1px solid rgba(255,255,255,.18); margin-top: 20px; padding-top: 12px; font-size: 11.5px; color: #9FB2CC !important; }}
"""

HERO = """
<div class="mast"><div class="bar"></div>
  <div class="row">
    <div class="brand">
      <svg width="60" height="60" viewBox="0 0 64 64" role="img" aria-label="emblem"><circle cx="32" cy="32" r="30" fill="#0B2545"/>
        <circle cx="32" cy="32" r="27" fill="none" stroke="#B08D3C" stroke-width="1.5"/>
        <g fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round"><path d="M18 42 L32 22 L46 42"/><path d="M23 42 L32 29 L41 42" opacity=".7"/>
        <path d="M28 42 L32 36 L36 42" opacity=".45"/></g><circle cx="32" cy="21" r="3" fill="#B08D3C"/></svg>
      <div><div class="eyebrow">CS-320 ANN &amp; Deep Learning &nbsp;&middot;&nbsp; Group 03 &nbsp;&middot;&nbsp; Project P09</div>
        <div class="title">BERT Text Classifier and Attention Explorer</div>
        <div class="sub">A PyTorch reproduction of BERT fine-tuning, extended to news topics. Classify a text, then see which words and which
        attention heads shaped the decision.</div></div>
    </div>
    <div class="stats"><div class="stat"><b>110M</b><span>parameters</span></div><div class="stat"><b>12 &times; 12</b><span>layers &times; heads</span></div>
      <div class="stat"><b>94.5%</b><span>AG News test accuracy</span></div></div>
  </div>
</div>"""

FOOTER = ('<div class="footer"><div class="cols">'
          '<div><div class="h">BERT Text Classifier and Attention Explorer</div>A reproduction of BERT (Devlin et al., 2019) in PyTorch: '
          'SST-2 fine-tuning, a new dataset (AG News), one-factor ablations and three views of what the model uses for its decision.</div>'
          '<div><div class="h">Data and models</div>AG News: Zhang, Zhao and LeCun (2015).<br>SST-2: Socher et al. (2013), via GLUE.<br>'
          'Model: bert-base-uncased, 12 layers, 12 heads.</div>'
          '<div><div class="h">Code</div><a href="https://github.com/madeeha-noor/BERT-Fine-Tuning-Reproduction" target="_blank">'
          'Notebooks and code on GitHub</a><br>Predictions are model outputs, not facts.</div></div>'
          '<div class="base">CS-320 Artificial Neural Networks &amp; Deep Learning, Fall 2026 &nbsp;&middot;&nbsp; Group 03 &nbsp;&middot;&nbsp; NUST '
          '&nbsp;&middot;&nbsp; Areeba Zahra, Madeeha Noor, Qudsia Batool</div></div>')

EMPTY_CARD = '<div class="res empty">Choose a model, enter a text and press <b>Analyse</b>.<br>The prediction and the class probabilities appear here.</div>'


def section(n, title):
    return f'<div class="sec"><span class="n">{n}</span>{title}</div>'


def model_info(task):
    cfg = TASKS[task]
    return f'<div class="minfo"><b>{html.escape(task)}.</b> {html.escape(cfg["about"])}<br><b>Result:</b> {html.escape(cfg["score"])}</div>'


def result_card(res):
    cfg = TASKS[res["task"]]
    labels, probs = cfg["labels"], res["probs"]
    k = int(np.argmax(probs))
    trunc = ""
    if res["n_full"] > res["n_tokens"]:
        trunc = f" The text was cut from {res['n_full']} to {res['n_tokens']} tokens (maximum length {cfg['max_len']})."
    rows = ""
    for i in np.argsort(-probs):
        pc = probs[i] * 100
        rows += (f'<div class="row{" best" if i == k else ""}"><span>{html.escape(labels[i])}</span>'
                 f'<div class="track"><div class="fill" style="width:{max(pc, 0.4):.1f}%"></div></div>'
                 f'<span class="pc">{"<0.1" if pc < 0.1 else f"{pc:.1f}"}%</span></div>')
    return (f'<div class="res"><div class="top"><div><div class="k">Prediction</div><div class="v">{html.escape(labels[k])}</div></div>'
            f'<div><div class="k" style="text-align:right">Confidence</div><div class="cv">{probs[k] * 100:.1f}%</div></div></div>'
            f'{rows}<div class="meta">{res["n_tokens"]} tokens analysed.{trunc}</div></div>')


def run(task, text):
    if not text or not text.strip():
        raise gr.Error("Please enter some text first.")
    res = analyse_text(task, text.strip())
    return (result_card(res), res, *views(res, METHOD_GRAD, 12, "All heads (mean)"))


def views(res, method, layer, head):
    if res is None:
        return "", None, None
    score = importance_scores(res, method, layer, head)
    which = "all heads (mean)" if head == "All heads (mean)" else f"head {head}"
    if method == METHOD_GRAD:
        title = "Gradient x input for the predicted class"
        caption = ("Highlight strength shows how strongly each word moves the model's score for the predicted class "
                   "(gradient x input). This follows what drives the decision. [CLS] and [SEP] are greyed out.")
    elif method == METHOD_ROLLOUT:
        title = "Attention rollout over all 12 layers"
        caption = ("Rollout combines the attention of all layers into one estimate of what feeds the [CLS] vector. "
                   "BERT often parks attention on punctuation such as '.' and ',', so these can stand out even when the "
                   "meaning words matter more. Compare with gradient x input.")
    else:
        title = f"[CLS] attention, layer {int(layer)}, {which}"
        caption = "Highlight strength is the attention that [CLS] pays to each word in the chosen layer and head."
    page = tokens_html(res["tokens"], score) + f'<div class="note" style="margin-top:8px">{caption}</div>'
    plt.close("all")
    return page, bar_figure(res["tokens"], score, title), heatmap_figure(res["tokens"], res["attn"], layer, head)


def refresh(res, method, layer, head):
    return views(res, method, layer, head)


def _read_csv(name, fallback):
    p = os.path.join(M4_DIR, name)
    try:
        return pd.read_csv(p)
    except Exception:
        return fallback


def ablation_table(df):
    """Display copy of the ablation table: short headers (so they do not wrap) and readable values."""
    t = df.copy()
    t = t.rename(columns={"Learning Rate": "LR", "Batch Size": "Batch", "Max Length": "Max len", "Frozen Layers": "Frozen",
                          "Validation Accuracy (%)": "Val acc (%)", "Validation Macro-F1": "Val macro-F1",
                          "Training Time (min)": "Time (min)", "Validation accuracy (%)": "Val acc (%)",
                          "Validation macro-F1": "Val macro-F1", "Training time (min)": "Time (min)"})
    t[t.columns[0]] = t[t.columns[0]].astype(str).str.replace("_", " ")
    if "LR" in t:
        t["LR"] = t["LR"].map(lambda v: f"{float(v):.0e}".replace("e-0", "e-") if pd.notna(v) else v)
    return t


def ablation_figure(df):
    acc = next(c for c in df.columns if "accuracy" in str(c).lower())
    names = [str(n).replace("_", " ") for n in df[df.columns[0]]]
    vals = df[acc].astype(float).tolist()
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    bars = ax.bar(names, vals, color=["#B08D3C"] + [BLUE] * (len(vals) - 1))
    lo, hi = min(vals), max(vals)
    ax.set_ylim(lo - 0.35, hi + 0.2)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", fontsize=8, color=MID)
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_title("Validation accuracy by experiment (y-axis zoomed in: all runs are within 0.2 points)", fontsize=10, loc="left", fontweight="bold")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    _soft(fig, ax)
    fig.tight_layout()
    return fig


def _launch_takes_style():
    return "css" in inspect.signature(gr.Blocks.launch).parameters




def make_theme():
    return gr.themes.Base(primary_hue="blue", neutral_hue="slate", radius_size=gr.themes.sizes.radius_sm,
                          font=(gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"))


KPIS = ('<div class="kpis">'
        '<div class="kpi"><div class="l">AG News test accuracy</div><div class="v">94.46%</div><div class="s">7,600 unseen articles</div></div>'
        '<div class="kpi" style="border-top-color:#2A9D8F"><div class="l">Gain over TF-IDF baseline</div><div class="v">+2.4 pts</div><div class="s">92.05% to 94.46% accuracy</div></div>'
        '<div class="kpi" style="border-top-color:#B08D3C"><div class="l">SST-2 validation accuracy</div><div class="v">93.12%</div><div class="s">paper: 93.5% on the GLUE test set</div></div>'
        '<div class="kpi" style="border-top-color:#0B2545"><div class="l">Ablation spread</div><div class="v">0.2 pts</div><div class="s">7 runs, one factor changed at a time</div></div></div>')

PIPE = ('<div class="pipe">'
        '<div class="p"><b>1</b><span>Tokenise</span><i>WordPiece splits the text into tokens and adds [CLS] at the start and [SEP] at the end.</i></div>'
        '<div class="p"><b>2</b><span>Embed</span><i>Token, position and segment embeddings give every token a vector of 768 numbers.</i></div>'
        '<div class="p"><b>3</b><span>Encode</span><i>12 Transformer layers, each with 12 attention heads, mix information between all tokens.</i></div>'
        '<div class="p"><b>4</b><span>Summarise</span><i>The [CLS] vector at the top layer stands for the whole text.</i></div>'
        '<div class="p"><b>5</b><span>Classify</span><i>A linear layer turns it into class scores and softmax into probabilities.</i></div></div>')


def build_demo():
    tasks = available_tasks()
    style = {} if _launch_takes_style() else {"theme": make_theme(), "css": CSS}
    with gr.Blocks(title="BERT Text Classifier and Attention Explorer", **style) as demo:
        gr.HTML(HERO)
        if not tasks:
            gr.HTML('<div class="note">No model weights found. Either mount Google Drive and check the paths '
                    f'<code>{M4_DIR}</code> and <code>{M3_DIR}</code>, or set download links (<code>URLS</code>) for the .pt files.</div>')
            return demo
        state = gr.State(None)

        with gr.Tabs():
            with gr.Tab("Live demo"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        gr.HTML(section("1", "Choose a model and enter a text"))
                        task = gr.Dropdown(tasks, value=tasks[0], label="Model")
                        about = gr.HTML(model_info(tasks[0]))
                        text = gr.Textbox(lines=6, label="Text", placeholder=TASKS[tasks[0]]["placeholder"])
                        with gr.Row():
                            go = gr.Button("Analyse", variant="primary")
                            clear = gr.ClearButton([text], value="Clear")
                    with gr.Column(scale=5):
                        gr.HTML(section("2", "Prediction"))
                        card = gr.HTML(EMPTY_CARD)

                gr.HTML(section("3", "Where does the model look?"))
                with gr.Row():
                    method = gr.Radio([METHOD_GRAD, METHOD_ROLLOUT, METHOD_CLS], value=METHOD_GRAD,
                                      label="Token importance method", scale=4)
                    layer = gr.Slider(1, 12, value=12, step=1, label="Layer", scale=3)
                    head = gr.Dropdown(["All heads (mean)"] + [str(i) for i in range(1, 13)], value="All heads (mean)",
                                       label="Head", scale=2)
                with gr.Tabs():
                    with gr.Tab("Token importance"):
                        imp_html = gr.HTML()
                        imp_plot = gr.Plot(label="Most important tokens")
                    with gr.Tab("Attention heatmap"):
                        gr.HTML('<div class="note">Each row shows where one token looks. Pick a layer and head above. '
                                'Early layers mostly attend to neighbouring tokens, later layers to more meaning-bearing ones.</div>')
                        heat_plot = gr.Plot(label="Attention heatmap")
                gr.HTML('<div class="note" style="margin-top:10px">Attention shows where the model looks, which is a helpful hint but not '
                        'a complete explanation of its decision. Comparing the three methods is more reliable than trusting one.</div>')

                outs = [card, state, imp_html, imp_plot, heat_plot]
                go.click(run, [task, text], outs)
                text.submit(run, [task, text], outs)
                for ctl in (method, layer, head):
                    ctl.change(refresh, [state, method, layer, head], [imp_html, imp_plot, heat_plot])
                task.change(lambda t: (model_info(t), gr.update(placeholder=TASKS[t]["placeholder"])), task, [about, text])
                gr.Examples([e for e in EXAMPLES if e[0] in tasks], inputs=[task, text], label="Try an example")

            with gr.Tab("Model results"):
                gr.HTML(section("", "Headline results") + KPIS)
                gr.HTML(section("", "AG News: fine-tuned BERT against a classical baseline (official test set, 7,600 articles)"))
                gr.Dataframe(_read_csv("model_comparison.csv", COMPARISON_FALLBACK), interactive=False)
                gr.HTML(section("", "Ablations: one factor changed at a time (validation set, 12,000 articles)"))
                gr.Dataframe(ablation_table(_read_csv("ablation_results.csv", ABLATION_FALLBACK)), interactive=False, wrap=True)
                gr.HTML('<div class="note">All settings scored within about 0.2 points of each other, so BERT is robust to these choices '
                        'on AG News. The differences between runs are comparable to seed-to-seed noise. An extra run with label smoothing 0.1 '
                        'reached 94.82% test accuracy (baseline 94.46%, +0.36 points); with one seed this is suggestive, not conclusive.</div>')
                with gr.Row():
                    gr.Dataframe(CONFUSION_FALLBACK.reset_index().rename(columns={"index": "Actual \\ Predicted"}),
                                 label="Confusion matrix (test set)", interactive=False)
                    gr.Plot(ablation_figure(_read_csv("ablation_results.csv", ABLATION_FALLBACK)), show_label=False)
                gr.HTML(section("", "SST-2: reproduction of the paper") +
                        '<div class="cardx" style="border-top-color:#1B6CA8">Paper (GLUE test): <b>93.5%</b>. Ours (validation set, lr 2e-5, batch 32, '
                        '3 epochs, seed 42): <b>93.12%</b>. The gap of 0.38 points is 3 to 4 of the 872 validation sentences, which different '
                        'evaluation sets and seeds explain (GLUE test labels are hidden, so we score on the validation set).<br><br>'
                        '<i>Overfitting check:</i> in the baseline the validation loss rose by 0.081 after epoch 1 while accuracy kept improving. '
                        'Label smoothing of 0.1 removed that rise (0.003) with accuracy 92.43% to 92.55% in a same-seed, same-split comparison.</div>')

            with gr.Tab("About"):
                gr.HTML(section("", "How the model works") + PIPE)
                gr.HTML(
                    '<div class="cards2">'
                    '<div class="cardx"><h4>The two models</h4><b>AG News</b> (new dataset, not in the paper): 4 topics, World, Sports, Business, Sci/Tech.<br>'
                    '<b>SST-2</b> (the paper\'s task): positive or negative movie-review sentences.<br>Both fine-tune bert-base-uncased '
                    '(12 layers, 768 hidden units, 12 heads, about 110M parameters).</div>'
                    '<div class="cardx"><h4>Reading the explanation views</h4><b>Gradient x input</b> shows how strongly each word moves the score of the '
                    'predicted class. <b>Attention rollout</b> combines all layers to estimate what feeds the [CLS] vector. '
                    '<b>[CLS] attention</b> shows one layer and head. Attention is a hint about where the model looks, not a full explanation.</div>'
                    '<div class="cardx"><h4>Limits</h4>The news model knows only four topics, so any text is forced into one of them. '
                    'The sentiment model was trained on short movie-review sentences. Texts longer than 128 tokens are cut (only 0.67% of AG News test articles are that long). '
                    'Business and Sci/Tech are the most often confused topics.</div>'
                    '<div class="cardx"><h4>References</h4>Devlin, Chang, Lee and Toutanova (2019), BERT, NAACL, arXiv:1810.04805.<br>'
                    'Zhang, Zhao and LeCun (2015), AG News.<br>Socher et al. (2013), SST-2, via GLUE.</div></div>')
        gr.HTML(FOOTER)
    return demo


def launch(share=True, **kwargs):
    demo = build_demo()
    if _launch_takes_style():
        kwargs.setdefault("theme", make_theme())
        kwargs.setdefault("css", CSS)
    demo.queue()
    demo.launch(share=share, **kwargs)
    return demo


if __name__ == "__main__":
    launch(share=False)
