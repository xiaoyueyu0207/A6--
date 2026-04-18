# 数据目录说明

`data/reuters_local/` 中保存的是本项目用于演示 `n-gram` 统计语言模型的本地英文新闻样例文本。

当前包含：

- `company_news.txt`
- `market_report.txt`

这些文件会在 `app.py` 中通过 `nltk.corpus.reader.PlaintextCorpusReader` 读取，用于：

- 构建 `trigram` 语言模型
- 统计词频与上下文频次
- 演示未平滑与加一平滑下的句子概率变化

如果你想替换实验语料，可以直接在该目录下新增或替换 `.txt` 文件。
