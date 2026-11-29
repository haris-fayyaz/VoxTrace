"""Web interface: record or upload audio and get a plain-language verdict."""

from pathlib import Path

import gradio as gr
from matplotlib.figure import Figure

from voxtrace.inference import SPOOF_VERDICT
from voxtrace.serving.audio_io import AudioDecodeError, decode_audio
from voxtrace.serving.predictor import AnalysisResult, ChampionPredictor

HUMAN_LABEL = "Real human voice"
AI_LABEL = "AI-generated or manipulated voice"
FLAGGED_COLOR = "#d62728"
CLEAR_COLOR = "#2ca02c"


def plain_label(verdict: str) -> str:
    """Translate the technical verdict into wording a general audience understands."""
    return AI_LABEL if verdict == SPOOF_VERDICT else HUMAN_LABEL


def timeline_figure(result: AnalysisResult) -> Figure:
    """Spoof score of every window over time, with the flagging threshold."""
    centers = [(w.start_seconds + w.end_seconds) / 2 for w in result.windows]
    scores = [w.spoof_score for w in result.windows]
    colors = [FLAGGED_COLOR if w.verdict == SPOOF_VERDICT else CLEAR_COLOR for w in result.windows]

    figure = Figure(figsize=(7, 3.2))
    axes = figure.subplots()
    axes.plot(centers, scores, color="grey", linewidth=1, zorder=1)
    axes.scatter(centers, scores, c=colors, s=60, zorder=2)
    axes.axhline(result.decision_threshold, linestyle="--", color="black", linewidth=1)
    axes.text(
        0.01,
        result.decision_threshold,
        " flagged as AI above this line",
        transform=axes.get_yaxis_transform(),
        va="bottom",
        fontsize=8,
    )
    axes.set_xlabel("Time in the recording (seconds)")
    axes.set_ylabel("Suspicion score")
    axes.set_title("Which parts sounded AI-generated? (red = flagged)")
    figure.tight_layout()
    return figure


def describe_result(result: AnalysisResult) -> str:
    """Markdown summary shown under the verdict."""
    flagged = round(result.spoof_window_ratio * len(result.windows))
    text = (
        f"## {plain_label(result.verdict)}\n"
        f"Suspicion score **{result.mean_spoof_score:.2f}** "
        f"(flagged as AI at {result.decision_threshold:.2f} or above). "
        f"{flagged} of {len(result.windows)} windows looked AI-generated."
    )
    if result.truncated:
        text += f"\n\nOnly the first {result.analysed_seconds:.0f} s were analysed."
    return text


def build_ui(predictor: ChampionPredictor) -> gr.Blocks:
    """Build the Gradio app that talks to the loaded champion model."""
    sample_rate = predictor.params.audio.sample_rate_hz

    def analyze_recording(audio_path: str | None) -> tuple[str, Figure | None, dict[str, object]]:
        if audio_path is None:
            return "Record or upload some audio first.", None, {}
        try:
            waveform = decode_audio(Path(audio_path), sample_rate)
        except AudioDecodeError as error:
            return f"### Could not read the audio\n{error}", None, {}
        result = predictor.analyze(waveform)
        details = {
            "verdict": result.verdict,
            "duration_seconds": round(result.duration_seconds, 2),
            "model": predictor.model_info(),
        }
        return describe_result(result), timeline_figure(result), details

    interface = gr.Blocks(title="VoxTrace")
    with interface:
        gr.Markdown(
            "# VoxTrace\nIs this voice a **real human** or **AI-generated**? "
            "Record your voice or upload a file."
        )
        audio = gr.Audio(
            sources=["microphone", "upload"], type="filepath", label="Recording or audio file"
        )
        analyze_button = gr.Button("Analyze voice", variant="primary")
        verdict = gr.Markdown()
        timeline = gr.Plot(label="Timeline")
        details = gr.JSON(label="Details")
        analyze_button.click(analyze_recording, inputs=audio, outputs=[verdict, timeline, details])
    return interface
