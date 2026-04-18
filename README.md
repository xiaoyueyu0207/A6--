# 语言模型训练与对比分析平台

A Streamlit-based NLP course project for exploring statistical language models, RNN language modeling, and pretrained transformer behavior.

## 项目简介

这是一个面向课程实验展示的交互式 NLP 小项目，使用 `Streamlit` 搭建可视化界面，围绕语言模型的几种典型思路展开对比：

- `n-gram` 统计语言模型与加一平滑
- 从零训练字符级 `RNN/LSTM` 语言模型
- `BERT` 与 `GPT-2` 的生成机制对比
- 使用 `GPT-2` 计算句子困惑度 `Perplexity`

项目适合用于课程作业展示、课堂演示，以及帮助初学者理解不同语言模型之间的差异。

## 功能模块

### 1. n-gram 与平滑

- 支持手动输入英文语料，或使用项目内置的本地 Reuters 风格样例文本
- 自动构建 `trigram` 模型
- 计算目标句子的联合概率与对数联合概率
- 对比未平滑与 `Laplace Smoothing` 后的效果

### 2. 从零训练 RNN 语言模型

- 基于自定义短文本训练字符级 `LSTM`
- 可调节隐藏层大小、训练轮数、学习率
- 展示训练后的损失结果
- 根据 `Seed` 文本继续生成字符序列

### 3. BERT vs. GPT-2

- 使用 `bert-base-uncased` 进行 `[MASK]` 补词预测
- 使用 `gpt2` 进行自回归文本续写
- 在同一页面中直观对比两类预训练任务

### 4. GPT-2 困惑度评估

- 输入多条测试句子
- 计算交叉熵损失与 `Perplexity (PPL)`
- 对比不同句子的自然程度与可预测性

## 项目结构

```text
A6实验/
├─ app.py
├─ requirements.txt
├─ README.md
├─ .gitignore
├─ .gitattributes
└─ data/
   ├─ README.md
   └─ reuters_local/
      ├─ company_news.txt
      └─ market_report.txt
```

## 运行方式

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 启动项目

```bash
streamlit run app.py
```

启动后浏览器会自动打开本地页面，默认可在 `http://localhost:8501` 访问。

说明：

- 项目的 Streamlit 入口文件就是 `app.py`
- 文件底部已经包含 `if __name__ == "__main__": main()`，本地运行和云端部署都会走这个入口
- 在 Streamlit Community Cloud 上部署时，`Entrypoint file` 直接填写 `app.py` 即可

## 依赖说明

项目核心依赖如下：

- `streamlit`
- `pandas`
- `nltk`
- `torch`
- `transformers`

首次运行 `BERT` 或 `GPT-2` 模块时，程序会从 Hugging Face 下载对应模型文件，因此需要保持网络可用。

如果你希望在云端降低资源占用，也可以通过环境变量切换模型：

```bash
BERT_MODEL_ID=bert-base-uncased
GPT_MODEL_ID=gpt2
```

默认使用的就是上面这两个模型。

在 Streamlit Community Cloud 中，可以把这些键值放进部署页面 `Advanced settings` 的 `Secrets` 区域；根据 Streamlit 官方文档，根级 secrets 也可以作为环境变量被应用读取。

## 数据说明

- `data/reuters_local/` 中包含用于 `n-gram` 演示的本地英文新闻样例
- 这些文本用于帮助展示词频统计、条件概率和加一平滑效果

详细说明见 [data/README.md](./data/README.md)。

## 适用场景

- `NLP` 课程实验展示
- 语言模型基础原理讲解
- 统计语言模型与神经网络语言模型对比学习
- 预训练模型行为观察与简单评估

## 发布到 GitHub 时的建议

- 仓库首页建议直接使用本 `README`
- 如需展示效果，可以补充项目截图后放入 `assets/` 目录
- 如需开源发布，建议再补充一个 `LICENSE` 文件

## 部署到 Streamlit Community Cloud

### 1. 推送到 GitHub

先把当前项目上传到 GitHub 仓库，例如：

```bash
git add .
git commit -m "Prepare project for GitHub and Streamlit deployment"
git remote add origin <你的 GitHub 仓库地址>
git push -u origin main
```

### 2. 在 Streamlit Cloud 创建应用

打开 Streamlit Community Cloud：

- 部署入口: https://share.streamlit.io/
- 官方部署说明: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

然后按下面填写：

- Repository: 选择你的 GitHub 仓库
- Branch: `main`
- Entrypoint file: `app.py`
- App URL: 自定义一个你想要的子域名

### 3. 选择 Python 版本

这个项目当前在本地以 `Python 3.13.7` 做过检查。根据 Streamlit 官方文档，Community Cloud 默认使用 `Python 3.12`，也可以在部署时通过 `Advanced settings` 选择其它受支持版本。

如果部署页面提供 `Python 3.13`，建议优先选择与本地更接近的版本；如果没有，就使用默认版本并保持当前 `requirements.txt`。

### 4. 等待首次构建

首次部署时，平台会：

- 安装 `requirements.txt` 里的 Python 依赖
- 下载 `bert-base-uncased` 和 `gpt2` 模型
- 启动你的 `app.py`

首次启动可能会比较慢，这是正常现象。

### 5. 获得公开访问 URL

部署成功后，你会得到一个公开地址，格式通常类似：

```text
https://your-app-name.streamlit.app/
```

任何拿到这个 URL 的人都可以直接在浏览器中访问你的项目。

## 作者说明

本项目当前整理为适合课程作业展示与 GitHub 发布的结构，保留了实验代码、示例数据与运行说明，便于他人复现。
