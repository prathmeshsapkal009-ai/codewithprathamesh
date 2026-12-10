import html

from engine import get_hardware_recommendation, get_llm_recommendation
import streamlit as st
from NLP_layer import get_groq_response
import json

st.set_page_config(
    page_title="RigFinder | Local LLM Advisor",
    page_icon="🧭",
    layout="wide",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@600;700&display=swap');

    :root {
        --rf-ink: #17253d;
        --rf-muted: #66758c;
        --rf-border: rgba(64, 91, 125, 0.16);
        --rf-blue: #397bd8;
        --rf-teal: #168d86;
        --rf-bg: #f4f7fb;
    }

    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(circle at 5% 0%, rgba(96, 158, 235, 0.18), transparent 30rem),
            radial-gradient(circle at 95% 10%, rgba(76, 194, 183, 0.12), transparent 27rem),
            var(--rf-bg);
        color: var(--rf-ink);
        font-family: 'DM Sans', sans-serif;
    }

    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stMainBlockContainer"] { max-width: 1240px; padding-top: 2rem; }
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; color: var(--rf-ink) !important; letter-spacing: -0.03em; }
    label, [data-testid="stWidgetLabel"] p { color: #40516a !important; font-weight: 600 !important; }

    .rf-hero {
        border: 1px solid rgba(57, 123, 216, 0.24);
        border-radius: 24px;
        padding: 2rem 2.4rem;
        margin-bottom: 1.25rem;
        background: linear-gradient(130deg, #e8f1ff, #f5fbff 72%);
        box-shadow: 0 18px 45px rgba(44, 76, 119, 0.11);
    }
    .rf-kicker { color: #237b77; font-size: 0.76rem; font-weight: 700; letter-spacing: 0.15em; text-transform: uppercase; }
    .rf-hero h1 { margin: 0.35rem 0 0.4rem; color: #142a4b !important; font-size: clamp(2.2rem, 5vw, 4rem); }
    .rf-hero p { color: #4e6682; font-size: 1.03rem; max-width: 680px; margin: 0; line-height: 1.6; }
    .rf-chip { display: inline-block; margin-top: 1rem; padding: 0.4rem 0.75rem; border: 1px solid rgba(57, 123, 216, 0.24); border-radius: 999px; color: #2f5e9b; background: rgba(57, 123, 216, 0.08); font-size: 0.8rem; }

    div[data-baseweb="select"] > div, input, textarea {
        background: #ffffff !important;
        color: var(--rf-ink) !important;
        border-color: rgba(64, 91, 125, 0.22) !important;
    }
    div.stButton > button {
        border-radius: 10px;
        border: 1px solid rgba(57, 123, 216, 0.22);
        color: #245a9e;
        font-weight: 700;
        background: #ffffff;
    }
    div.stButton > button:hover { border-color: var(--rf-blue); color: #174b8f; }
    div[data-baseweb="tab-list"] { gap: 0.35rem; border-bottom: 1px solid var(--rf-border); }
    button[data-baseweb="tab"] { color: #718198; border-radius: 10px 10px 0 0; }
    button[data-baseweb="tab"][aria-selected="true"] { color: #245da5; background: rgba(57, 123, 216, 0.08); }
    .rf-result { border: 1px solid var(--rf-border); border-radius: 18px; padding: 1.1rem 1.2rem; margin-top: 1rem; background: rgba(255,255,255,0.82); box-shadow: 0 10px 30px rgba(44, 76, 119, 0.06); }
    .rf-result-title { color: #19365d; font-family: 'Space Grotesk', sans-serif; font-size: 1.1rem; font-weight: 700; margin-bottom: 0.8rem; }
    .rf-result-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.7rem; }
    .rf-metric { background: #eff6ff; border: 1px solid rgba(64, 91, 125, 0.11); border-radius: 13px; padding: 0.8rem; min-height: 72px; }
    .rf-metric-label { color: var(--rf-muted); font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em; }
    .rf-metric-value { color: #172f52; font-size: 1rem; font-weight: 700; margin-top: 0.25rem; word-break: break-word; }
    @media (max-width: 800px) { .rf-hero { padding: 1.5rem; } .rf-result-grid { grid-template-columns: repeat(2, 1fr); } }
    </style>
    """,
    unsafe_allow_html=True,
)


def parse_groq_json(response_text):
    """Parse JSON even if the model adds a code fence or short explanation."""
    text = (response_text or "").strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(text[start : end + 1])


def render_hardware_result(result, title="Recommended hardware"):
    labels = ["CPU", "GPU", "System RAM", "GPU VRAM"]
    values = [
        result[0],
        result[1],
        f"{round(float(result[2]))} GB",
        f"{round(float(result[3]))} GB",
    ]
    cards = "".join(
        f'<div class="rf-metric"><div class="rf-metric-label">{html.escape(label)}</div>'
        f'<div class="rf-metric-value">{html.escape(str(value))}</div></div>'
        for label, value in zip(labels, values)
    )
    st.markdown(
        f'<div class="rf-result"><div class="rf-result-title">{html.escape(title)}</div>'
        f'<div class="rf-result-grid">{cards}</div></div>',
        unsafe_allow_html=True,
    )


def render_model_result(result):
    if not result:
        st.warning("No matching model was found for this hardware configuration.")
        return
    cards = "".join(
        f'<div class="rf-metric"><div class="rf-metric-label">Option {index}</div>'
        f'<div class="rf-metric-value">{html.escape(str(model))}</div></div>'
        for index, model in enumerate(result[:4], start=1)
    )
    st.markdown(
        '<div class="rf-result"><div class="rf-result-title">Compatible models</div>'
        f'<div class="rf-result-grid">{cards}</div></div>',
        unsafe_allow_html=True,
    )


st.markdown(
    """
    <div class="rf-hero">
        <div class="rf-kicker">Local AI hardware intelligence</div>
        <h1>RigFinder</h1>
        <p>Find the right hardware for your local LLM—or discover which models your current machine can run.</p>
        <span class="rf-chip">CPU/GPU-aware recommendations · Built for local AI</span>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs(
    ["model -> hardware", "hardware -> model", "Non-Technical user", "ABOUT"]
)

with tab1:
    parameters_b = st.selectbox(
        "Enter the model size (in billions of parameters):",
        [0.1, 0.2, 0.5, 1.5, 3.0, 3.8, 7.0, 8.0, 9.0, 12.0, 14.0, 27.0, 30.0, 70.0],
    )

    quant_bits = st.selectbox(
        "Enter the quantization bits (e.g., 4, 8):", [4, 8, 16, 32]
    )

    context_windows = {
        "2K": 2048,
        "4K": 4096,
        "8K": 8192,
        "16K": 16384,
        "32K": 32768,
        "64K": 65536,
        "128K": 131072,
        "256K": 262144,
        "512K": 524288,
        "1M": 1048576,
        "2M": 2097152,
    }

    model_file_size_gb = st.selectbox(
        "Enter the model file size (in GB):",
        [0.1, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0],
    )

    context_length_tokens = st.selectbox(
        "Enter the context length (in tokens):", options=context_windows.keys()
    )

    # task_ranks = st.selectbox("Enter the task rank (1-10):", options=task_rank.keys())

    if st.button("Get Recommendation"):
        result = get_hardware_recommendation(
            parameters_b=parameters_b,
            quant_bits=quant_bits,
            context_length=context_windows[context_length_tokens],
            model_file_size_gb=model_file_size_gb,
        )
        render_hardware_result(result)


with tab2:
    st.header("Find the Best LLMs for Your PC")
    user_vram = st.selectbox(
        "Your GPU VRAM (GB)",
        [0.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 48.0, 80.0],
        index=2,
    )
    cpu = st.selectbox(
        "Your CPU",
        [
            "AMD EPYC 9654",
            "AMD EPYC 7763",
            "Intel Xeon w7-2495X",
            "Intel Core i9-14900K",
            "Intel Core i9-13900K",
            "Intel Core i7-14700K",
            "Intel Core i7-13700K",
            "Apple M3 Max (14-core)",
            "AMD Ryzen 9 5950X",
            "Apple M4 Pro (12-core)",
            "AMD Ryzen 7 7700X",
            "Intel Core i7-12700K",
            "Apple M2 Pro (10-core)",
            "Intel Core i7-13700H",
            "Intel Core i5-12500H",
            "Intel Core i5-11400H",
            "AMD Ryzen 5 5600H",
        ],
    )

    gpu = st.selectbox(
        "Your GPU",
        [
            "GeForce GTX 1650",
            "GeForce RTX 3050 4GB",
            "GeForce RTX 4050 Laptop",
            "GeForce RTX 3050 6GB",
            "GeForce RTX 4050 Desktop",
            "Apple M2 Pro GPU (Unified)",
            "GeForce RTX 3060 12GB",
            "Apple M4 Pro GPU (Unified)",
            "GeForce RTX 4060 8GB",
            "GeForce RTX 4060 Ti 16GB",
            "Apple M3 Max GPU (Unified)",
            "GeForce RTX 4070 12GB",
            "GeForce RTX 3090 24GB",
            "GeForce RTX 4080 16GB",
            "GeForce RTX 4090 24GB",
            "RTX 6000 Ada 48GB",
            "NVIDIA A100 80GB PCIe",
            "NVIDIA H100 80GB SXM5",
        ],
    )
    ram = st.selectbox("Your RAM", [2, 4, 8, 16, 32, 64, 128, 256])

    if st.button("Recommend Models"):
        result = get_llm_recommendation(cpu, gpu, ram, user_vram)
        render_model_result(result)

with tab4:
    st.header("About RigFinder")
    st.caption("A simpler way to plan local AI hardware and find models that fit.")

    with st.container(border=True):
        profile, introduction = st.columns([1, 2.5])
        with profile:
            st.image("my_photo.jpeg", width=170)
            st.caption("Prathamesh Sapkal · PVPIT Budhgaon")
        with introduction:
            st.subheader("Make local AI easier to plan")
            st.write(
                "RigFinder helps you explore whether your computer can run a "
                "local language model, or what hardware may suit a model you "
                "want to use. It was created by Prathamesh Sapkal, a TY (AIDS) "
                "student at PVPIT Budhgaon."
            )

    st.subheader("What you can do")
    model_card, hardware_card = st.columns(2)
    with model_card:
        with st.container(border=True):
            st.markdown("#### :material/psychology: Start with a model")
            st.write(
                "Enter a model's size, quantization, context length, and file "
                "size to estimate the CPU, GPU, RAM, and VRAM you may need."
            )
    with hardware_card:
        with st.container(border=True):
            st.markdown("#### :material/computer: Start with your hardware")
            st.write(
                "Enter your CPU, GPU, memory, and VRAM to see which local "
                "language models may be a good fit."
            )

    with st.expander("How it works"):
        st.write(
            "RigFinder uses machine-learning models trained on hardware and "
            "language-model data to estimate matches in both directions. "
            "You can also describe your needs in natural language in the "
            "Non-Technical user tab."
        )
        st.caption(
            "Recommendations are estimates, not performance guarantees. "
            "Check the model and hardware requirements before making a purchase."
        )

with tab3:
    st.write("Get recommendation for your hardware or llm model in natural language.")
    user_ip = st.text_input(
        "Describe about your uasage and profession and what you want to do with llm model or hardware specifications",
        key="user_input",
    )

    if st.button("Get recommendation"):
        if not user_ip.strip():
            st.warning("Please enter your requirements.")
        else:
            try:
                # NLP_layer returns one complete response instead of a stream.
                content = parse_groq_json(get_groq_response(user_ip))

                if "parameters_b" in content:
                    result = get_hardware_recommendation(
                        content["parameters_b"],
                        content["quant_bits"],
                        content["context_length"],
                        content["model_file_size_gb"],
                    )
                    render_hardware_result(result, "Your hardware recommendation")

                elif "cpu" in content:
                    result = get_llm_recommendation(
                        content["cpu"],
                        content["gpu"],
                        content["ram_gb"],
                        content["vram_gb"],
                    )
                    render_model_result(result)

                else:
                    st.error("Groq returned an unsupported response format.")

            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                st.error(f"Could not process the recommendation: {error}")
            except Exception as error:
                st.error(f"Groq request failed: {error}")
