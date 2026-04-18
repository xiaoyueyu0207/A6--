import math
import os
import re
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from nltk.corpus.reader import PlaintextCorpusReader
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline


st.set_page_config(
    page_title="语言模型训练与对比分析平台",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)


DEFAULT_NGRAM_CORPUS = """
Language models estimate how likely a sentence is by studying patterns in data.
Simple statistical models count how often words appear together in context.
Neural networks learn distributed representations and can generalize better to new sequences.
Pretrained transformers are powerful because they learn from large corpora before task-specific use.
""".strip()

DEFAULT_RNN_CORPUS = """
Two roads diverged in a yellow wood,
And sorry I could not travel both
And be one traveler, long I stood
And looked down one as far as I could.
""".strip()

DEFAULT_BERT_TEXT = "The man went to the [MASK] to buy some milk."
DEFAULT_GPT_PROMPT = "Artificial intelligence helps students"
DEFAULT_PPL_TEXT = """The cat sat on the mat.
Language models can estimate uncertainty.
This sentence is deliberately strange and improbable."""
DEFAULT_BERT_MODEL = os.getenv("BERT_MODEL_ID", "bert-base-uncased")
DEFAULT_GPT_MODEL = os.getenv("GPT_MODEL_ID", "gpt2")

NAV_ITEMS = [
    "模块 1：n-gram 与平滑",
    "模块 2：从零训练 RNN-LM",
    "模块 3：BERT vs. GPT-2",
    "模块 4：GPT-2 困惑度",
]

LOCAL_REUTERS_DIR = Path(__file__).resolve().parent / "data" / "reuters_local"


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+SC:wght@400;500;600;700&family=Space+Grotesk:wght@500;700&display=swap');

        :root {
            --bg-soft: #f7fbff;
            --bg-card: rgba(255, 255, 255, 0.76);
            --bg-card-strong: rgba(248, 252, 255, 0.92);
            --bg-accent: #e9f4ff;
            --bg-accent-2: #d7ebff;
            --line-soft: rgba(102, 157, 220, 0.20);
            --line-strong: rgba(120, 174, 232, 0.34);
            --text-main: #17365f;
            --text-soft: #6b85a6;
            --text-accent: #4f7db7;
            --shadow-soft: 0 22px 50px rgba(111, 154, 204, 0.14);
        }

        html, body, [class*="css"] {
            font-family: "Noto Sans SC", sans-serif;
        }

        .stApp {
            background:
                radial-gradient(circle at 8% 10%, rgba(173, 214, 255, 0.42), transparent 26%),
                radial-gradient(circle at 92% 8%, rgba(207, 234, 255, 0.58), transparent 24%),
                radial-gradient(circle at 25% 90%, rgba(225, 241, 255, 0.76), transparent 26%),
                linear-gradient(180deg, #fafdff 0%, #f4f9ff 42%, #eef6ff 100%);
            color: var(--text-main);
        }

        [data-testid="stAppViewContainer"] > .main {
            background:
                linear-gradient(135deg, rgba(255,255,255,0.24), rgba(255,255,255,0.06));
        }

        [data-testid="stSidebar"] {
            background:
                linear-gradient(180deg, rgba(241, 248, 255, 0.96) 0%, rgba(227, 240, 255, 0.92) 100%);
            border-right: 1px solid rgba(116, 170, 226, 0.18);
            box-shadow: 8px 0 28px rgba(121, 160, 205, 0.10);
        }

        [data-testid="stSidebar"] * {
            color: var(--text-main) !important;
        }

        [data-testid="stSidebar"] .stRadio > div {
            gap: 0.5rem;
        }

        [data-testid="stSidebar"] .stRadio label {
            background: rgba(255,255,255,0.70);
            border: 1px solid rgba(129, 179, 232, 0.24);
            padding: 0.75rem 0.9rem;
            border-radius: 18px;
            backdrop-filter: blur(10px);
            box-shadow: 0 8px 18px rgba(112, 154, 199, 0.10);
        }

        [data-testid="stSidebar"] .stAlert {
            background: rgba(255,255,255,0.65);
            border: 1px solid rgba(129, 179, 232, 0.24);
        }

        .hero-card {
            position: relative;
            background:
                linear-gradient(135deg, rgba(255,255,255,0.76) 0%, rgba(234,245,255,0.92) 58%, rgba(223,239,255,0.96) 100%);
            border: 1px solid rgba(145, 191, 239, 0.24);
            border-radius: 30px;
            padding: 1.75rem 1.85rem;
            box-shadow: 0 24px 54px rgba(115, 158, 209, 0.16);
            color: var(--text-main);
            margin-bottom: 1.25rem;
            overflow: hidden;
        }

        .hero-card::before {
            content: "";
            position: absolute;
            inset: 0;
            background:
                radial-gradient(circle at top right, rgba(153, 208, 255, 0.44), transparent 24%),
                radial-gradient(circle at bottom left, rgba(214, 239, 255, 0.78), transparent 30%);
            pointer-events: none;
        }

        .hero-title {
            position: relative;
            font-family: "Space Grotesk", "Noto Sans SC", sans-serif;
            font-size: 2rem;
            font-weight: 700;
            margin-bottom: 0.45rem;
            letter-spacing: 0.02em;
        }

        .hero-subtitle {
            position: relative;
            font-size: 0.98rem;
            line-height: 1.7;
            color: var(--text-accent);
        }

        .panel-card {
            background: var(--bg-card);
            border: 1px solid var(--line-soft);
            border-radius: 24px;
            padding: 1.15rem 1.2rem;
            box-shadow: var(--shadow-soft);
            backdrop-filter: blur(14px);
            margin-bottom: 1rem;
        }

        .section-tag {
            display: inline-block;
            padding: 0.32rem 0.75rem;
            border-radius: 999px;
            background: linear-gradient(135deg, #f3f9ff 0%, #ddeeff 100%);
            color: #5c84b3;
            font-size: 0.84rem;
            font-weight: 700;
            margin-bottom: 0.65rem;
            border: 1px solid rgba(141, 186, 234, 0.26);
        }

        .section-title {
            font-family: "Space Grotesk", "Noto Sans SC", sans-serif;
            font-size: 1.42rem;
            font-weight: 700;
            color: var(--text-main);
            margin-bottom: 0.35rem;
        }

        .section-desc {
            color: var(--text-soft);
            line-height: 1.7;
            margin-bottom: 0;
        }

        .tip-card {
            background: linear-gradient(180deg, rgba(244, 250, 255, 0.92) 0%, rgba(255,255,255,0.88) 100%);
            border: 1px solid rgba(134, 184, 236, 0.22);
            border-radius: 18px;
            padding: 0.95rem 1rem;
            color: #55779f;
            margin-bottom: 1rem;
            box-shadow: 0 10px 26px rgba(113, 156, 205, 0.08);
        }

        .stButton > button {
            background: linear-gradient(135deg, #edf6ff 0%, #dcedff 100%);
            color: #2d5f9f;
            border: 1px solid rgba(121, 175, 232, 0.32);
            border-radius: 14px;
            font-weight: 700;
            padding: 0.62rem 1.05rem;
            box-shadow: 0 12px 24px rgba(118, 159, 206, 0.12);
        }

        .stButton > button:hover {
            background: linear-gradient(135deg, #e2f0ff 0%, #d0e6ff 100%);
            color: #214f8b;
            border-color: rgba(111, 166, 225, 0.42);
        }

        .stTextArea textarea,
        .stTextInput input {
            border-radius: 16px !important;
            border: 1px solid rgba(132, 183, 234, 0.22) !important;
            background: rgba(255, 255, 255, 0.88) !important;
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.8) !important;
        }

        .stSelectbox div[data-baseweb="select"],
        .stNumberInput input {
            border-radius: 14px !important;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
        }

        .stMetric {
            background: rgba(255,255,255,0.74);
            border: 1px solid rgba(132, 183, 234, 0.22);
            border-radius: 20px;
            padding: 0.9rem 1rem;
            box-shadow: 0 14px 28px rgba(116, 159, 207, 0.10);
        }

        .stDataFrame, .stTable {
            border-radius: 20px;
            overflow: hidden;
        }

        .stProgress > div > div > div > div {
            background: linear-gradient(90deg, #cbe6ff 0%, #8ec7ff 100%);
        }

        [data-testid="stMarkdownContainer"] p {
            color: var(--text-main);
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 1280px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-title">{title}</div>
            <div class="hero-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(tag: str, title: str, desc: str) -> None:
    st.markdown(
        f"""
        <div class="panel-card">
            <div class="section-tag">{tag}</div>
            <div class="section-title">{title}</div>
            <p class="section-desc">{desc}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_tip(text: str) -> None:
    st.markdown(f'<div class="tip-card">{text}</div>', unsafe_allow_html=True)


def tokenize_words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z']+|[.,!?;]", text.lower())


def split_sentences(text: str) -> list[str]:
    candidates = re.split(r"[.!?\n]+", text)
    return [sent.strip() for sent in candidates if sent.strip()]


def safe_exp(log_value: float) -> float:
    if log_value < -745:
        return 0.0
    if log_value > 709:
        return float("inf")
    return math.exp(log_value)


def build_trigram_model(text: str, n: int = 3) -> dict:
    sentences = split_sentences(text)
    tokenized_sentences = [tokenize_words(sentence) for sentence in sentences if tokenize_words(sentence)]

    ngram_counts = Counter()
    context_counts = Counter()
    word_counts = Counter()
    vocab = set()

    for tokens in tokenized_sentences:
        word_counts.update(tokens)
        vocab.update(tokens)

        padded = ["<s>"] * (n - 1) + tokens + ["</s>"]
        for idx in range(len(padded) - n + 1):
            gram = tuple(padded[idx : idx + n])
            context = gram[:-1]
            ngram_counts[gram] += 1
            context_counts[context] += 1

    vocab.add("</s>")
    return {
        "n": n,
        "sentences": tokenized_sentences,
        "ngram_counts": ngram_counts,
        "context_counts": context_counts,
        "word_counts": word_counts,
        "vocab": vocab,
        "vocab_size": len(vocab),
    }


def sentence_probability(sentence: str, model_data: dict, use_smoothing: bool) -> dict:
    n = model_data["n"]
    tokens = tokenize_words(sentence)
    if not tokens:
        return {
            "joint_probability": 0.0,
            "log_probability": float("-inf"),
            "steps": [],
            "has_zero": True,
        }

    padded = ["<s>"] * (n - 1) + tokens + ["</s>"]
    steps = []
    log_probability = 0.0
    has_zero = False

    for idx in range(len(padded) - n + 1):
        gram = tuple(padded[idx : idx + n])
        context = gram[:-1]

        gram_count = model_data["ngram_counts"].get(gram, 0)
        context_count = model_data["context_counts"].get(context, 0)

        if use_smoothing:
            probability = (gram_count + 1) / (context_count + model_data["vocab_size"])
        else:
            probability = gram_count / context_count if context_count else 0.0

        if probability == 0.0:
            has_zero = True
            log_probability = float("-inf")
        elif log_probability != float("-inf"):
            log_probability += math.log(probability)

        steps.append(
            {
                "上下文": " ".join(context),
                "预测词": gram[-1],
                "count(context,word)": gram_count,
                "count(context)": context_count,
                "条件概率": probability,
            }
        )

    joint_probability = 0.0 if log_probability == float("-inf") else safe_exp(log_probability)
    return {
        "joint_probability": joint_probability,
        "log_probability": log_probability,
        "steps": steps,
        "has_zero": has_zero,
    }


def format_probability(value: float) -> str:
    if value == float("inf"):
        return "inf"
    return f"{value:.6e}"


@st.cache_data(show_spinner=False)
def load_reuters_sample() -> tuple[str, bool]:
    try:
        if not LOCAL_REUTERS_DIR.exists():
            return DEFAULT_NGRAM_CORPUS, False

        reader = PlaintextCorpusReader(str(LOCAL_REUTERS_DIR), r".*\.txt")
        file_ids = reader.fileids()
        if not file_ids:
            return DEFAULT_NGRAM_CORPUS, False

        sample_text = "\n".join(reader.raw(file_id) for file_id in file_ids).strip()
        return sample_text, True
    except Exception:
        return DEFAULT_NGRAM_CORPUS, False


class CharRNNLanguageModel(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.rnn = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden=None):
        embedded = self.embedding(x)
        out, hidden = self.rnn(embedded, hidden)
        logits = self.output(out)
        return logits, hidden


def build_char_dataset(text: str, seq_len: int = 24):
    unique_chars = sorted(set(text))
    stoi = {ch: idx for idx, ch in enumerate(unique_chars)}
    itos = {idx: ch for ch, idx in stoi.items()}
    encoded = [stoi[ch] for ch in text]

    if len(encoded) <= seq_len:
        raise ValueError("训练语料太短，请至少输入 25 个字符。")

    xs = []
    ys = []
    for idx in range(len(encoded) - seq_len):
        xs.append(encoded[idx : idx + seq_len])
        ys.append(encoded[idx + 1 : idx + seq_len + 1])

    x_tensor = torch.tensor(xs, dtype=torch.long)
    y_tensor = torch.tensor(ys, dtype=torch.long)
    dataset = TensorDataset(x_tensor, y_tensor)
    return dataset, stoi, itos


def train_char_model(text: str, hidden_size: int, epochs: int, learning_rate: float):
    dataset, stoi, itos = build_char_dataset(text)
    loader = DataLoader(dataset, batch_size=min(32, len(dataset)), shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CharRNNLanguageModel(vocab_size=len(stoi), hidden_size=hidden_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()

    chart_placeholder = st.empty()
    status_placeholder = st.empty()
    progress_bar = st.progress(0)
    loss_history = []

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            logits, _ = model(batch_x)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), batch_y.reshape(-1))
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        avg_loss = running_loss / len(loader)
        loss_history.append(avg_loss)
        chart_placeholder.line_chart(
            pd.DataFrame({"Loss": loss_history}),
            color="#1a73e8",
        )
        status_placeholder.caption(
            f"Epoch {epoch + 1}/{epochs} | Loss: {avg_loss:.4f} | Device: {device.type}"
        )
        progress_bar.progress((epoch + 1) / epochs)

    return {
        "model": model,
        "stoi": stoi,
        "itos": itos,
        "device": device,
        "loss_history": loss_history,
        "training_text": text,
        "hidden_size": hidden_size,
    }


def generate_text(bundle: dict, seed_text: str, generate_length: int = 50, temperature: float = 0.9) -> str:
    model = bundle["model"]
    stoi = bundle["stoi"]
    itos = bundle["itos"]
    device = bundle["device"]

    if not seed_text:
        seed_text = next(iter(stoi.keys()))

    normalized_seed = "".join(ch for ch in seed_text if ch in stoi)
    if not normalized_seed:
        normalized_seed = next(iter(stoi.keys()))

    model.eval()
    generated = normalized_seed
    hidden = None

    with torch.no_grad():
        for ch in normalized_seed[:-1]:
            x = torch.tensor([[stoi[ch]]], dtype=torch.long, device=device)
            _, hidden = model(x, hidden)

        current = normalized_seed[-1]
        for _ in range(generate_length):
            x = torch.tensor([[stoi[current]]], dtype=torch.long, device=device)
            logits, hidden = model(x, hidden)
            next_logits = logits[:, -1, :] / max(temperature, 1e-6)
            probabilities = torch.softmax(next_logits, dim=-1)
            next_idx = torch.multinomial(probabilities, num_samples=1).item()
            current = itos[next_idx]
            generated += current

    return generated


@st.cache_resource(show_spinner=False)
def load_bert_fill_mask():
    return pipeline("fill-mask", model=DEFAULT_BERT_MODEL, top_k=5)


@st.cache_resource(show_spinner=False)
def load_gpt2_bundle():
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_GPT_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(DEFAULT_GPT_MODEL)
    model.config.pad_token_id = tokenizer.eos_token_id

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    text_generator = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device=0 if device.type == "cuda" else -1,
    )
    return tokenizer, model, text_generator


def compute_sentence_ppl(sentence: str, tokenizer, model) -> tuple[float, float]:
    device = next(model.parameters()).device
    encoded = tokenizer(sentence, return_tensors="pt", truncation=True)
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
        loss = float(outputs.loss.item())

    ppl = math.exp(loss) if loss < 709 else float("inf")
    return loss, ppl


def render_sidebar():
    st.sidebar.title("功能目录")
    st.sidebar.caption("蓝白交互式语言模型实验平台")
    selected = st.sidebar.radio("选择模块", NAV_ITEMS, label_visibility="collapsed")
    st.sidebar.markdown("---")
    st.sidebar.info("推荐体验顺序：统计模型 → RNN 训练 → 预训练模型对比 → 困惑度评估")
    st.sidebar.markdown(
        """
        <div style="margin-top:0.8rem;padding:0.9rem 0.95rem;border-radius:16px;
        background:rgba(255,255,255,0.11);border:1px solid rgba(255,255,255,0.16);font-size:0.92rem;line-height:1.7;">
        亮点：<br>
        1. 支持平滑前后概率对比<br>
        2. 支持从零训练字符级 RNN<br>
        3. 支持 BERT / GPT-2 对比与 PPL 评估
        </div>
        """,
        unsafe_allow_html=True,
    )
    return selected


def render_ngram_module():
    render_hero(
        "模块 1 · n-gram 与数据平滑",
        "用统计语言模型观察词共现规律，计算句子联合概率，并直观看到零概率事件在加一平滑前后的变化。",
    )
    render_section_header(
        "Statistical LM",
        "构建 Trigram 模型",
        "输入英文语料后，系统会统计词频、上下文频次和 trigram 组合，再对目标句子做逐步概率分解。",
    )

    corpus_source = st.radio("语料来源", ["手动输入短文", "使用本地 Reuters 示例"], horizontal=True)
    reuters_text, has_reuters = load_reuters_sample()
    default_text = DEFAULT_NGRAM_CORPUS if corpus_source == "手动输入短文" else reuters_text

    if corpus_source == "使用本地 Reuters 示例":
        if has_reuters:
            render_tip("当前已加载项目内置的本地 Reuters 风格新闻语料，读取方式基于 nltk 的语料读取器，适合直接用于 n-gram 与平滑测试。")
        else:
            render_tip("当前未找到项目内置的本地 Reuters 语料文件，已自动回退到内置英文样例。你可以检查 data/reuters_local 目录是否存在。")

    corpus_text = st.text_area("训练语料", value=default_text, height=220)
    sentence_input = st.text_input("输入待评估句子", value="language models learn from data")
    use_smoothing = st.checkbox("启用加一平滑（Laplace Smoothing）", value=False)

    if st.button("计算句子概率", key="ngram_prob"):
        model_data = build_trigram_model(corpus_text, n=3)
        raw_result = sentence_probability(sentence_input, model_data, use_smoothing=False)
        smooth_result = sentence_probability(sentence_input, model_data, use_smoothing=True)
        active_result = smooth_result if use_smoothing else raw_result

        col1, col2, col3 = st.columns(3)
        col1.metric("词汇表大小", model_data["vocab_size"])
        col2.metric("Trigram 种类数", len(model_data["ngram_counts"]))
        col3.metric("当前联合概率", format_probability(active_result["joint_probability"]))

        if active_result["log_probability"] != float("-inf"):
            st.caption(f"对数联合概率：{active_result['log_probability']:.4f}")
        else:
            st.caption("对数联合概率：-inf（存在零概率路径）")

        if raw_result["has_zero"]:
            st.warning("检测到未在语料中出现的 trigram，未平滑时联合概率为 0。")
            compare_df = pd.DataFrame(
                {
                    "设置": ["未平滑", "加一平滑"],
                    "联合概率": [
                        format_probability(raw_result["joint_probability"]),
                        format_probability(smooth_result["joint_probability"]),
                    ],
                    "对数联合概率": [
                        "-inf" if raw_result["log_probability"] == float("-inf") else f"{raw_result['log_probability']:.4f}",
                        f"{smooth_result['log_probability']:.4f}",
                    ],
                }
            )
            st.dataframe(compare_df, use_container_width=True)

        top_words = pd.DataFrame(model_data["word_counts"].most_common(15), columns=["Word", "Frequency"])
        step_df = pd.DataFrame(active_result["steps"])
        if not step_df.empty:
            step_df["条件概率"] = step_df["条件概率"].map(lambda x: f"{x:.6f}")

        left, right = st.columns([1, 2])
        with left:
            st.markdown('<div class="panel-card">', unsafe_allow_html=True)
            st.subheader("高频词统计")
            st.dataframe(top_words, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        with right:
            st.markdown('<div class="panel-card">', unsafe_allow_html=True)
            st.subheader("逐步概率分解")
            st.dataframe(step_df, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)


def render_rnn_module():
    render_hero(
        "模块 2 · 从零训练 RNN 语言模型",
        "输入一段自定义短语料，训练字符级 LSTM，并观察 Loss 曲线如何逐步下降，再用 Seed 字符生成连续文本。",
    )
    render_section_header(
        "Neural LM",
        "训练你的字符级语言模型",
        "为了兼顾实验演示速度与效果，这里采用字符级建模。你可以调节隐藏层、训练轮数和学习率。",
    )

    corpus_text = st.text_area("输入训练语料", value=DEFAULT_RNN_CORPUS, height=180)
    render_tip("如果你想更快看到生成效果，可以输入一小段重复性更强的英文诗句、歌词片段或名言。")

    col1, col2, col3 = st.columns(3)
    hidden_size = col1.slider("Hidden Size", min_value=16, max_value=128, value=64, step=16)
    epochs = col2.slider("Epochs", min_value=10, max_value=200, value=50, step=10)
    learning_rate = col3.slider("Learning Rate", min_value=0.001, max_value=0.100, value=0.010, step=0.001)

    if st.button("开始训练", key="train_rnn"):
        try:
            bundle = train_char_model(
                text=corpus_text,
                hidden_size=hidden_size,
                epochs=epochs,
                learning_rate=learning_rate,
            )
            st.session_state["rnn_bundle"] = bundle
            st.success("训练完成，现在可以在下面输入 Seed 文本生成新序列。")
        except ValueError as exc:
            st.error(str(exc))

    if "rnn_bundle" in st.session_state:
        bundle = st.session_state["rnn_bundle"]
        st.markdown("---")
        st.subheader("训练结果与文本生成")

        metric_col1, metric_col2, metric_col3 = st.columns(3)
        metric_col1.metric("字符表大小", len(bundle["stoi"]))
        metric_col2.metric("最终 Loss", f"{bundle['loss_history'][-1]:.4f}")
        metric_col3.metric("训练文本长度", len(bundle["training_text"]))

        seed_text = st.text_input("起始字符（Seed）", value="And ")
        if st.button("生成 50 个字符", key="generate_rnn"):
            generated = generate_text(bundle, seed_text=seed_text, generate_length=50)
            st.text_area("模型生成结果", value=generated, height=140)


def render_pretrained_compare():
    render_hero(
        "模块 3 · 预训练架构对比",
        "把 BERT 的 Masked Language Modeling 和 GPT-2 的 Causal Language Modeling 放在同一页面里观察，体会双向补词和自回归续写的差异。",
    )
    render_section_header(
        "Transformer",
        "BERT vs. GPT-2",
        "左侧用于预测 [MASK] 候选词，右侧用于根据 Prompt 继续生成文本。首次加载时模型会下载，之后会使用缓存。",
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.subheader(f"BERT：Masked Language Modeling ({DEFAULT_BERT_MODEL})")
        bert_text = st.text_input("输入带 [MASK] 的句子", value=DEFAULT_BERT_TEXT)
        if st.button("预测 Mask 词", key="bert_mask"):
            if "[MASK]" not in bert_text:
                st.error("请输入包含 [MASK] 标记的句子。")
            else:
                try:
                    with st.spinner(f"正在加载 {DEFAULT_BERT_MODEL} 并预测..."):
                        fill_mask = load_bert_fill_mask()
                        predictions = fill_mask(bert_text)

                    bert_df = pd.DataFrame(
                        [
                            {
                                "排名": idx + 1,
                                "候选词": item["token_str"].strip(),
                                "概率": f"{item['score']:.4f}",
                            }
                            for idx, item in enumerate(predictions)
                        ]
                    )
                    st.dataframe(bert_df, use_container_width=True)
                except Exception as exc:
                    st.error(f"{DEFAULT_BERT_MODEL} 加载或推理失败：{exc}")
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.subheader(f"GPT-2：Causal Language Modeling ({DEFAULT_GPT_MODEL})")
        gpt_prompt = st.text_area("输入前缀 Prompt", value=DEFAULT_GPT_PROMPT, height=120)
        if st.button("生成后续文本", key="gpt_generate"):
            try:
                with st.spinner(f"正在加载 {DEFAULT_GPT_MODEL} 并生成文本..."):
                    tokenizer, _, generator = load_gpt2_bundle()
                    outputs = generator(
                        gpt_prompt,
                        max_new_tokens=30,
                        do_sample=True,
                        temperature=0.9,
                        top_k=50,
                        top_p=0.95,
                        num_return_sequences=1,
                        pad_token_id=tokenizer.eos_token_id,
                    )

                generated_text = outputs[0]["generated_text"]
                continuation = generated_text[len(gpt_prompt) :].strip() if generated_text.startswith(gpt_prompt) else generated_text
                continuation_20_words = " ".join(continuation.split()[:20])
                full_display = f"{gpt_prompt} {continuation_20_words}".strip()

                st.text_area("生成结果（约 20 个词）", value=full_display, height=180)
            except Exception as exc:
                st.error(f"{DEFAULT_GPT_MODEL} 加载或生成失败：{exc}")
        st.markdown("</div>", unsafe_allow_html=True)


def render_ppl_module():
    render_hero(
        "模块 4 · GPT-2 困惑度评估",
        "输入多条测试句子，计算交叉熵损失和困惑度 PPL。PPL 越低，通常表示模型越认为该句子自然、可预测。",
    )
    render_section_header(
        "Evaluation",
        "计算 Perplexity",
        "这里直接复用 GPT-2 与对应 tokenizer，对每个句子单独求 loss，再根据 PPL = exp(loss) 输出评估结果。",
    )

    input_text = st.text_area("每行输入一个测试句子", value=DEFAULT_PPL_TEXT, height=200)

    if st.button("计算困惑度", key="ppl_compute"):
        sentences = [line.strip() for line in input_text.splitlines() if line.strip()]
        if not sentences:
            st.warning("请至少输入一行测试句子。")
            return

        try:
            with st.spinner(f"正在加载 {DEFAULT_GPT_MODEL} 并计算困惑度..."):
                tokenizer, model, _ = load_gpt2_bundle()
                results = []
                for sentence in sentences:
                    loss, ppl = compute_sentence_ppl(sentence, tokenizer, model)
                    results.append(
                        {
                            "Sentence": sentence,
                            "Cross-Entropy Loss": round(loss, 4),
                            "Perplexity (PPL)": round(ppl, 4) if math.isfinite(ppl) else "inf",
                        }
                    )

            st.dataframe(pd.DataFrame(results), use_container_width=True)
            render_tip("PPL 越低，说明 GPT-2 越容易根据上下文预测这个句子；越高则通常意味着句子更罕见或更不自然。")
        except Exception as exc:
            st.error(f"困惑度计算失败：{exc}")


def main():
    inject_styles()
    selected = render_sidebar()

    if selected == NAV_ITEMS[0]:
        render_ngram_module()
    elif selected == NAV_ITEMS[1]:
        render_rnn_module()
    elif selected == NAV_ITEMS[2]:
        render_pretrained_compare()
    else:
        render_ppl_module()


if __name__ == "__main__":
    main()
