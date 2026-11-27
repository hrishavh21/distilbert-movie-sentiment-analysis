import os
import sys
import html

sys.path.append(os.path.abspath('.'))

import gradio as gr
from Phase_3_Inference_Evaluation.inference import predict_sentiment

EXAMPLES = [
    "I didn't hate it, but I wouldn't watch it again.",
    "not good",
    "boring",
    "The plot was predictable, but the acting was brilliant.",
    "I expected this to be bad, but it was surprisingly wonderful.",
    "This movie was absolutely fantastic, I loved every minute!",
    "Terrible film. Boring plot and awful acting.",
]


def highlight_html(tokens, weights):
    if not tokens:
        return "<i>if any words not available.</i>"
    if not weights:
        return "<i>The max-pooling model has no attention weights. Choose the 'attention' model.</i>"
    
    top = max(weights) or 1.0
    spans = []
    for tok, w in zip(tokens, weights):
        a = w / top 
        safe = html.escape(tok)                                  
        if a < 0.08:
            spans.append(safe)
        else:
            color = "color:#111;" if a > 0.4 else ""
            spans.append(
                f'<span title="weight {w:.3f}" style="background:rgba(255,193,7,{a:.2f});'
                f'{color}padding:1px 4px;border-radius:4px">{safe}</span>')
    return '<div style="line-height:2.1;font-size:17px">' + " ".join(spans) + "</div>"


def run_model(review, pooling):
    """Ek model ka result: (label, verdict_text, scores_dict, tokens, weights)."""
    try:
        label, prob, tokens, weights = predict_sentiment(review, pooling)
    except FileNotFoundError as e:
        return None, str(e), None, [], None
    verdict = f"{label} (positive probability: {prob:.2f})"
    scores = {"Positive": prob, "Negative": 1 - prob}
    return label, verdict, scores, tokens, weights


def analyze(review):
    if not review or not review.strip():
        msg = "Pehle koi review likho."
        return msg, None, msg, None, "", ""

    mp_label, mp_verdict, mp_scores, _, _ = run_model(review, "maxpool")
    at_label, at_verdict, at_scores, tokens, weights = run_model(review, "attention")

    if mp_label is None or at_label is None:
        agreement = "One model's checkpoint was not found, so the comparison cannot be made."
    elif mp_label == at_label:
        agreement = f"Both models agree: {mp_label}"
    else:
        agreement = f"The models disagree: maxpool = {mp_label}, attention = {at_label}"

    highlight = highlight_html(tokens, weights) if at_label is not None else ""
    return mp_verdict, mp_scores, at_verdict, at_scores, highlight, agreement

with gr.Blocks(title="Movie Review Sentiment Analyzer") as demo:
    gr.Markdown(
        "# Movie Review Sentiment Analyzer\n"
        "Trained on DistilBERT, IMDB + Synthetic IMDB. Write a review and see the result of both models together. "
        "If the score is between 0.35 and 0.65, it shows 'Uncertain / Mixed'."
    )

    review = gr.Textbox(lines=4, label="Movie review", placeholder="Write your movie review here...")
    with gr.Row():
        submit = gr.Button("Analyze", variant="primary")
        clear = gr.Button("Clear")

    agreement = gr.Markdown()

    with gr.Row():
        with gr.Column():
            gr.Markdown("### Max-pooling model")
            mp_verdict = gr.Textbox(label="Prediction")
            mp_scores = gr.Label(label="Confidence", num_top_classes=2)
        with gr.Column():
            gr.Markdown("### Attention model")
            at_verdict = gr.Textbox(label="Prediction")
            at_scores = gr.Label(label="Confidence", num_top_classes=2)

    gr.Markdown("**The attention model focused on these words** (The darker the yellow, the more focus):")
    highlight = gr.HTML()
    gr.Markdown(
        "<small>The highlight only shows where the attention model focused. "
        "It is not a definite explanation of the prediction.</small>"
    )

    gr.Examples(examples=[[e] for e in EXAMPLES], inputs=review)

    outputs = [mp_verdict, mp_scores, at_verdict, at_scores, highlight, agreement]
    submit.click(analyze, inputs=review, outputs=outputs)
    clear.click(lambda: ("", "", None, "", None, "", ""),
                outputs=[review] + outputs)

if __name__ == "__main__":
    demo.launch()
