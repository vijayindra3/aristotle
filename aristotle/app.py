"""A small local web app (Gradio) with three tools:

    Detect        find everyday objects in a photo and describe the scene
    Find by text  type what to look for ("red bicycle, coffee cup") and see where it is
    Generate      make a picture from a prompt, optionally running the detector on it

    python -m aristotle.app                                  # works out of the box
    python -m aristotle.app --checkpoint runs/voc/best       # your own fine-tuned model
"""

from __future__ import annotations

import argparse
from functools import lru_cache

from .draw import draw_detections
from .explain import explain_scene
from .model import DEFAULT_CHECKPOINT, load_detector, pick_device, predict


DETECT_CONF = 0.3


def build_app(checkpoint: str, device_name: str = "auto"):
    import gradio as gr

    device = pick_device(device_name)
    model = load_detector(checkpoint, voc_head=False).to(device)
    labels = [model.config.id2label[i] for i in range(len(model.config.id2label))]

    # The two larger models load the first time their tab is used, so the app opens quickly.
    @lru_cache(maxsize=1)
    def open_vocab():
        from .openvocab import load_open_vocab

        return load_open_vocab(device=device)

    @lru_cache(maxsize=1)
    def generator():
        from .generate import load_generator

        return load_generator(device=device)

    def detect(image):
        if image is None:
            return None, "Upload a picture first."
        dets = predict(model, [image.convert("RGB")], device, conf=DETECT_CONF)[0]
        return draw_detections(image, dets, labels, DETECT_CONF), str(explain_scene(dets, labels, *image.size, min_score=DETECT_CONF))

    def find_by_text(image, queries, threshold):
        from .openvocab import find, parse_queries

        if image is None:
            return None, "Upload a picture first."
        try:
            qs = parse_queries(queries)
        except ValueError as e:
            return None, str(e)
        m, processor, padded = open_vocab()
        dets = find(m, processor, padded, image, qs, device, threshold)
        return draw_detections(image, dets, qs, threshold), str(explain_scene(dets, qs, *image.size, min_score=threshold))

    def generate(prompt, steps, size, seed, then_detect):
        from .generate import generate_image

        try:
            image = generate_image(generator(), prompt, int(steps), int(size), None if seed in (None, "") else int(seed))
        except ValueError as e:
            return None, None, str(e)
        if not then_detect:
            return image, None, "Generated. Tick the box to run the detector on it."
        dets = predict(model, [image], device, conf=0.3)[0]
        return image, draw_detections(image, dets, labels, 0.3), str(explain_scene(dets, labels, *image.size, min_score=0.3))

    with gr.Blocks(title="Aristotle") as demo:
        gr.Markdown("# Aristotle")
        with gr.Tab("Detect"):
            with gr.Row():
                with gr.Column():
                    d_img = gr.Image(type="pil", label="Picture")
                    d_go = gr.Button("Detect", variant="primary")
                with gr.Column():
                    d_out = gr.Image(label="Detections")
                    d_txt = gr.Textbox(label="In plain English")
            d_go.click(detect, [d_img], [d_out, d_txt])

        with gr.Tab("Find by text"):
            gr.Markdown("Type what to look for, separated by commas. Works for things the detector was not trained on. The first use downloads a model (about 600 MB).")
            with gr.Row():
                with gr.Column():
                    f_img = gr.Image(type="pil", label="Picture")
                    f_q = gr.Textbox(label="Look for", placeholder="red bicycle, coffee cup, street sign")
                    f_thr = gr.Slider(0.05, 0.6, value=0.2, step=0.05, label="Threshold (lower finds more, with more mistakes)")
                    f_go = gr.Button("Find", variant="primary")
                with gr.Column():
                    f_out = gr.Image(label="Matches")
                    f_txt = gr.Textbox(label="In plain English")
            f_go.click(find_by_text, [f_img, f_q, f_thr], [f_out, f_txt])

        with gr.Tab("Generate"):
            gr.Markdown("Make a picture from a prompt with SDXL-Turbo. The first use downloads about 7 GB and loading takes a minute.")
            with gr.Row():
                with gr.Column():
                    g_prompt = gr.Textbox(label="Prompt", lines=3, placeholder="two dogs sleeping on a green sofa, soft daylight")
                    g_steps = gr.Slider(1, 8, value=4, step=1, label="Steps (4 is the sweet spot for Turbo)")
                    g_size = gr.Slider(256, 768, value=512, step=64, label="Size (pixels, square)")
                    g_seed = gr.Textbox(label="Seed (optional, same seed gives the same picture)")
                    g_det = gr.Checkbox(value=True, label="Then run the detector on the result")
                    g_go = gr.Button("Generate", variant="primary")
                with gr.Column():
                    g_img = gr.Image(label="Generated picture")
                    g_det_img = gr.Image(label="What Aristotle sees in it")
                    g_txt = gr.Textbox(label="In plain English")
            g_go.click(generate, [g_prompt, g_steps, g_size, g_seed, g_det], [g_img, g_det_img, g_txt])
    return demo


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="Hub id or a folder saved by train.py (default: the COCO-pretrained RT-DETR, no training needed)")
    p.add_argument("--device", default="auto")
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()
    build_app(args.checkpoint, args.device).launch(server_port=args.port, footer_links=[], run_history=False)


if __name__ == "__main__":
    main()
