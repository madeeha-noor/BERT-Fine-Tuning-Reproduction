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
        score="About 93% accuracy on the SST-2 validation set (the paper reports 93.5% on the GLUE test set).",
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


def available_tasks():
    return [t for t, c in TASKS.items() if os.path.exists(c["ckpt"])]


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
                         f'background:#EEF1F6;color:{GREY};font-size:12px">{t}</span>')
            continue
        piece = t.startswith("##")
        text = html.escape(t[2:] if piece else t)
        alpha = 0.06 + 0.84 * float(s)
        colour = "#fff" if alpha > 0.55 else NAVY
        parts.append(f'<span title="importance {s:.2f}" style="display:inline-block;margin:2px {"0" if piece else "3px"} 2px '
                     f'{"0" if piece else "3px"};padding:2px 6px;border-radius:6px;background:rgba(27,108,168,{alpha:.2f});'
                     f'color:{colour};font-size:15px">{text}</span>')
    return '<div style="line-height:2.1;padding:6px 2px">' + "".join(parts) + "</div>"


def bar_figure(tokens, score, title):
    idx = [i for i, t in enumerate(tokens) if t not in ("[CLS]", "[SEP]")]
    idx = sorted(idx, key=lambda i: -score[i])[:10]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.barh([tokens[i] for i in idx][::-1], [score[i] for i in idx][::-1], color=BLUE)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Relative importance (top token = 1)")
    ax.set_title(title, fontsize=11, color=NAVY, loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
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
    ax.set_title(f"Layer {int(layer)}, {which}{note}", fontsize=11, color=NAVY, loc="left")
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- UI helpers
CSS = f"""
.gradio-container {{ max-width: 1180px !important; margin: auto; }}
.hero, .hero * {{ color: #fff !important; }}
.hero {{ background: linear-gradient(120deg, {NAVY} 0%, #14507F 60%, {BLUE} 100%); color: #fff;
        border-radius: 14px; padding: 26px 30px; margin-bottom: 6px; }}
.hero .eyebrow {{ font-size: 11px; letter-spacing: .16em; text-transform: uppercase; opacity: .75; font-weight: 600; }}
.hero h1 {{ margin: 6px 0 6px 0; font-size: 30px; color: #fff; }}
.hero .sub {{ font-size: 14px; opacity: .92; max-width: 760px; }}
.hero .chips {{ margin-top: 14px; display: flex; gap: 8px; flex-wrap: wrap; }}
.hero .chip {{ background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.28); border-radius: 999px;
              padding: 4px 12px; font-size: 12px; }}
.card {{ border: 1px solid #E5E9F0; border-radius: 12px; padding: 16px 20px; background: #fff; }}
.card .k {{ font-size: 11px; letter-spacing: .1em; text-transform: uppercase; color: #6B7280; font-weight: 600; }}
.card .v {{ font-size: 30px; font-weight: 700; color: {NAVY}; margin: 2px 0; }}
.card .s {{ font-size: 13px; color: #4B5563; }}
.note {{ font-size: 12.5px; color: #4B5563; background: #F4F6FA; border-radius: 10px; padding: 10px 14px; line-height: 1.55; }}
.footer {{ margin-top: 18px; padding-top: 12px; border-top: 1px solid #E5E9F0; font-size: 12px; color: #6B7280; text-align: center; }}
"""

HERO = """
<div class="hero">
  <div class="eyebrow">CS-320 ANN &amp; Deep Learning &middot; Group 03 &middot; Project P09</div>
  <h1>BERT: Classify text and see where the model looks</h1>
  <div class="sub">A PyTorch reproduction of BERT fine-tuning, extended to news topics. Type a text, get a prediction,
  then open the attention views to see which words the model used.</div>
  <div class="chips"><span class="chip">BERT-base &middot; 12 layers &middot; 12 heads &middot; 110M parameters</span>
  <span class="chip">AG News &middot; SST-2</span><span class="chip">Attention rollout &amp; heatmaps</span></div>
</div>"""

FOOTER = ('<div class="footer">CS-320 Artificial Neural Networks &amp; Deep Learning, Fall 2026 &middot; Group 03 &middot; NUST<br>'
          'Areeba Zahra &middot; Qudsia Batool &middot; Madeeha Noor &middot; '
          '<a href="https://github.com/madeeha-noor/BERT-Fine-Tuning-Reproduction" target="_blank">Code on GitHub</a></div>')


def result_card(res):
    cfg = TASKS[res["task"]]
    k = int(np.argmax(res["probs"]))
    trunc = ""
    if res["n_full"] > res["n_tokens"]:
        trunc = f" The text was cut from {res['n_full']} to {res['n_tokens']} tokens (maximum length {cfg['max_len']})."
    return (f'<div class="card"><div class="k">Prediction</div><div class="v">{html.escape(cfg["labels"][k])}</div>'
            f'<div class="s">Confidence {res["probs"][k] * 100:.1f}% &middot; {res["n_tokens"]} tokens.{trunc}</div></div>')


def run(task, text):
    if not text or not text.strip():
        raise gr.Error("Please enter some text first.")
    res = analyse_text(task, text.strip())
    labels = TASKS[task]["labels"]
    scores = {l: float(p) for l, p in zip(labels, res["probs"])}
    return (result_card(res), scores, res, *views(res, METHOD_GRAD, 12, "All heads (mean)"))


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


def _image(name):
    p = os.path.join(M4_DIR, name)
    return p if os.path.exists(p) else None


def ablation_figure(df):
    acc = next(c for c in df.columns if "accuracy" in str(c).lower())
    names = [str(n).replace("_", " ") for n in df[df.columns[0]]]
    vals = df[acc].astype(float).tolist()
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    bars = ax.bar(names, vals, color=[NAVY] + [BLUE] * (len(vals) - 1))
    lo, hi = min(vals), max(vals)
    ax.set_ylim(lo - 0.35, hi + 0.2)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", fontsize=8, color=NAVY)
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_title("Validation accuracy by experiment (axis zoomed in)", fontsize=11, color=NAVY, loc="left")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


def _launch_takes_style():
    return "css" in inspect.signature(gr.Blocks.launch).parameters


def build_demo():
    tasks = available_tasks()
    style = {} if _launch_takes_style() else {"theme": gr.themes.Soft(primary_hue="blue", neutral_hue="slate"), "css": CSS}
    with gr.Blocks(title="BERT demo: classify and visualise attention", **style) as demo:
        gr.HTML(HERO)
        if not tasks:
            gr.HTML('<div class="note">No checkpoints found. Mount Google Drive and check the paths '
                    f'<code>{M4_DIR}</code> and <code>{M3_DIR}</code>.</div>')
            return demo
        state = gr.State(None)

        with gr.Tabs():
            with gr.Tab("Live demo"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        task = gr.Dropdown(tasks, value=tasks[0], label="Model")
                        about = gr.Markdown(f"{TASKS[tasks[0]]['about']}  \n**Result:** {TASKS[tasks[0]]['score']}")
                        text = gr.Textbox(lines=6, label="Text", placeholder=TASKS[tasks[0]]["placeholder"])
                        with gr.Row():
                            go = gr.Button("Analyse", variant="primary")
                            clear = gr.ClearButton([text], value="Clear")
                    with gr.Column(scale=5):
                        card = gr.HTML()
                        label = gr.Label(num_top_classes=4, label="Class probabilities")

                gr.Markdown("### Where does the model look?")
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
                        gr.Markdown("Each row shows where one token looks. Pick a layer and head above. "
                                    "Early layers mostly attend to neighbouring tokens, later layers to more meaning-bearing ones.")
                        heat_plot = gr.Plot(label="Attention heatmap")
                gr.Markdown("*Attention shows where the model looks, which is a helpful hint but not a complete explanation of its decision.*")

                outs = [card, label, state, imp_html, imp_plot, heat_plot]
                go.click(run, [task, text], outs)
                text.submit(run, [task, text], outs)
                for ctl in (method, layer, head):
                    ctl.change(refresh, [state, method, layer, head], [imp_html, imp_plot, heat_plot])
                task.change(lambda t: (f"{TASKS[t]['about']}  \n**Result:** {TASKS[t]['score']}", gr.update(placeholder=TASKS[t]["placeholder"])),
                            task, [about, text])
                gr.Examples([e for e in EXAMPLES if e[0] in tasks], inputs=[task, text], label="Try an example")

            with gr.Tab("Model results"):
                gr.Markdown("### AG News: fine-tuned BERT against a classical baseline (official test set, 7,600 articles)")
                gr.Dataframe(_read_csv("model_comparison.csv", COMPARISON_FALLBACK), interactive=False)
                gr.Markdown("### Ablations: one factor changed at a time (validation set, 12,000 articles)")
                gr.Dataframe(_read_csv("ablation_results.csv", ABLATION_FALLBACK), interactive=False, wrap=True)
                gr.Markdown("All settings scored within about 0.2 points of each other, so BERT is robust to these choices on AG News. "
                            "The differences between runs are comparable to seed-to-seed noise.")
                with gr.Row():
                    gr.Dataframe(CONFUSION_FALLBACK.reset_index().rename(columns={"index": "Actual \\ Predicted"}),
                                 label="Confusion matrix (test set)", interactive=False)
                    gr.Plot(ablation_figure(_read_csv("ablation_results.csv", ABLATION_FALLBACK)), label="Ablations")
                gr.Markdown("### SST-2: reproduction of the paper\nPaper (GLUE test): **93.5%**. Ours (validation set, lr 2e-5, batch 32, 3 epochs): "
                            "about **93%**. The gap is within what different evaluation sets and seeds explain.")

            with gr.Tab("About"):
                gr.Markdown(
                    "### What is this?\n"
                    "BERT (Devlin et al., 2019) is a Transformer encoder pre-trained on large text collections. "
                    "We fine-tune `bert-base-uncased` (12 layers, 768 hidden units, 12 attention heads, about 110M parameters) "
                    "by adding a small classification layer on top.\n\n"
                    "### The two models\n"
                    "- **AG News** (new dataset, not in the paper): 4 topics (World, Sports, Business, Sci/Tech).\n"
                    "- **SST-2** (the paper's task): positive or negative movie-review sentences.\n\n"
                    "### Reading the attention views\n"
                    "Every layer has 12 heads and each head produces a token-by-token attention map. "
                    "Three highlights are offered. *Gradient x input* shows how strongly each word moves the score of the predicted class. "
                    "*Attention rollout* combines all layers (averaged over heads, with the residual connection) to estimate which words feed "
                    "the [CLS] vector. *[CLS] attention* shows one chosen layer and head. Attention is a hint about where the model looks, "
                    "so comparing the methods is more reliable than trusting one.\n\n"
                    "### Limits\n"
                    "- The news model only knows four topics, so any text is forced into one of them.\n"
                    "- The sentiment model was trained on short movie-review sentences and may not transfer to other domains.\n"
                    "- Texts longer than 128 tokens are cut.\n"
                    "- Business and Sci/Tech articles are the most often confused (see the confusion matrix).\n\n"
                    "### Data and references\n"
                    "AG News: Zhang, Zhao and LeCun (2015). SST-2: Socher et al. (2013), via GLUE. "
                    "Devlin, Chang, Lee and Toutanova (2019), BERT, NAACL, arXiv:1810.04805.")
        gr.HTML(FOOTER)
    return demo


def launch(share=True, **kwargs):
    demo = build_demo()
    if _launch_takes_style():
        kwargs.setdefault("theme", gr.themes.Soft(primary_hue="blue", neutral_hue="slate"))
        kwargs.setdefault("css", CSS)
    demo.queue()
    demo.launch(share=share, **kwargs)
    return demo


if __name__ == "__main__":
    launch(share=False)
