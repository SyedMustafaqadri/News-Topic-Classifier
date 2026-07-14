from __future__ import annotations

import streamlit as st

from src.inference import predict_headline


st.set_page_config(
    page_title="News Topic Classifier",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
            :root {
                --bg: #0f1115;
                --panel: #171a21;
                --panel-2: #1d2028;
                --border: rgba(255, 255, 255, 0.08);
                --text: #f2f0ea;
                --muted: #a9b0bc;
                --accent: #d7b37f;
                --accent-strong: #efc38d;
                --success: #81c995;
            }

            html, body, [data-testid="stAppViewContainer"] {
                background:
                    radial-gradient(circle at top left, rgba(215, 179, 127, 0.14), transparent 28%),
                    radial-gradient(circle at top right, rgba(129, 201, 149, 0.08), transparent 24%),
                    linear-gradient(180deg, #0b0d11 0%, #11141a 100%);
                color: var(--text);
            }

            #MainMenu, footer, header {
                visibility: hidden;
            }

            .block-container {
                max-width: 960px;
                padding-top: 2.2rem;
                padding-bottom: 2.5rem;
            }

            .hero-shell {
                border: 1px solid var(--border);
                background: linear-gradient(180deg, rgba(29, 32, 40, 0.96), rgba(17, 19, 24, 0.98));
                border-radius: 28px;
                padding: 1.6rem 1.6rem 1.25rem;
                box-shadow: 0 28px 80px rgba(0, 0, 0, 0.38);
            }

            .eyebrow {
                display: inline-flex;
                align-items: center;
                gap: 0.55rem;
                font-size: 0.78rem;
                letter-spacing: 0.16em;
                text-transform: uppercase;
                color: var(--muted);
                margin-bottom: 0.9rem;
            }

            .eyebrow-dot {
                width: 8px;
                height: 8px;
                border-radius: 999px;
                background: var(--accent);
                box-shadow: 0 0 18px rgba(215, 179, 127, 0.45);
            }

            .title {
                font-size: clamp(2rem, 4vw, 3.2rem);
                line-height: 1.03;
                margin: 0 0 0.55rem;
                color: var(--text);
                letter-spacing: -0.04em;
            }

            .subtitle {
                font-size: 1rem;
                color: var(--muted);
                line-height: 1.6;
                max-width: 68ch;
                margin-bottom: 1.2rem;
            }

            .panel {
                border: 1px solid var(--border);
                background: rgba(255, 255, 255, 0.02);
                border-radius: 22px;
                padding: 1rem;
            }

            .panel-label {
                font-size: 0.8rem;
                text-transform: uppercase;
                letter-spacing: 0.16em;
                color: var(--muted);
                margin-bottom: 0.65rem;
            }

            .status-box {
                border: 1px solid rgba(129, 201, 149, 0.24);
                background: linear-gradient(180deg, rgba(129, 201, 149, 0.14), rgba(129, 201, 149, 0.08));
                border-radius: 20px;
                padding: 1rem 1.1rem;
            }

            .status-copy {
                color: var(--muted);
                margin-top: 0.35rem;
                font-size: 0.95rem;
                line-height: 1.55;
            }

            .stTextArea textarea {
                background-color: #11141a !important;
                color: var(--text) !important;
                border: 1px solid rgba(255, 255, 255, 0.09) !important;
                border-radius: 18px !important;
                min-height: 230px !important;
            }

            .stTextArea textarea::placeholder {
                color: rgba(242, 240, 234, 0.42) !important;
            }

            .stButton > button {
                width: 100%;
                border-radius: 999px;
                border: 1px solid rgba(215, 179, 127, 0.3);
                background: linear-gradient(180deg, #ead0ae, #d7b37f);
                color: #171410;
                font-weight: 700;
                padding: 0.8rem 1rem;
            }

            .stButton > button:hover {
                border-color: rgba(239, 195, 141, 0.6);
                box-shadow: 0 0 0 3px rgba(215, 179, 127, 0.12);
            }

            .prediction-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
                gap: 0.8rem;
                margin-top: 0.9rem;
            }

            .chip {
                border: 1px solid var(--border);
                background: rgba(255, 255, 255, 0.02);
                border-radius: 16px;
                padding: 0.85rem 0.95rem;
            }

            .chip-label {
                font-size: 0.76rem;
                color: var(--muted);
                text-transform: uppercase;
                letter-spacing: 0.12em;
                margin-bottom: 0.35rem;
            }

            .chip-value {
                font-size: 1.05rem;
                color: var(--text);
                font-weight: 650;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def sample_texts() -> dict[str, str]:
    return {
        "World": "The United Nations announced a new humanitarian corridor after ceasefire talks resumed late Tuesday.",
        "Sports": "The striker scored a late winner as the underdogs completed a dramatic comeback in the final minutes.",
        "Business": "Shares climbed after the company reported stronger-than-expected quarterly revenue and raised guidance.",
        "Sci/Tech": "Researchers unveiled a compact AI accelerator designed to improve on-device inference for mobile apps.",
    }


def render_header() -> None:
    st.markdown(
        """
        <div class="hero-shell">
            <div class="eyebrow"><span class="eyebrow-dot"></span> Local model inference</div>
            <div class="title">News Topic Classifier</div>
            <div class="subtitle">
                Paste a headline or a short article, then run it through the fine-tuned AG News model stored in
                <strong>ag_news_model</strong>. The result is shown in a calm, chat-style interface inspired by modern AI tools.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_samples() -> None:
    st.markdown("<div class='panel-label'>Quick samples</div>", unsafe_allow_html=True)
    sample_values = sample_texts()
    cols = st.columns(4)
    for col, (label, text) in zip(cols, sample_values.items(), strict=True):
        if col.button(label, use_container_width=True):
            st.session_state["news_text"] = text


def main() -> None:
    inject_styles()
    render_header()

    st.write("")
    render_samples()
    st.write("")

    if "news_text" not in st.session_state:
        st.session_state["news_text"] = ""

    with st.container():
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("<div class='panel-label'>Input</div>", unsafe_allow_html=True)
        news_text = st.text_area(
            "",
            key="news_text",
            height=250,
            placeholder="Paste a news headline or a short article here...",
            label_visibility="collapsed",
        )

        run_prediction = st.button("Run Prediction", type="primary", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    if run_prediction:
        try:
            result = predict_headline(news_text)

            st.markdown("<div class='status-box'>", unsafe_allow_html=True)
            st.markdown("<div class='panel-label'>Prediction</div>", unsafe_allow_html=True)
            st.markdown(
                f"<div style='font-size:1.8rem;font-weight:750;letter-spacing:-0.03em;'>{result.label}</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"<div class='status-copy'>Confidence score: <strong>{result.confidence:.1%}</strong></div>",
                unsafe_allow_html=True,
            )
            st.progress(result.confidence)
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("<div class='prediction-grid'>", unsafe_allow_html=True)
            for label, probability in result.probabilities.items():
                st.markdown(
                    f"""
                    <div class='chip'>
                        <div class='chip-label'>{label}</div>
                        <div class='chip-value'>{probability:.1%}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            st.markdown("</div>", unsafe_allow_html=True)

        except ValueError as exc:
            st.error(str(exc))
        except FileNotFoundError as exc:
            st.error(str(exc))
        except Exception as exc:  # pragma: no cover - defensive UI feedback
            st.error(f"Prediction failed: {exc}")


if __name__ == "__main__":
    main()