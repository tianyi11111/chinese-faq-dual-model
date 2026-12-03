# 中文 FAQ 双模型智能问答

本地 Gradio 前端、FastAPI 后端和 PyTorch 模型。项目包含 500 条中文 FAQ、两个原始模型及页面运行所需的数据。

## 课堂演示

在 Windows x64 上下载并解压演示包，双击 `Start-Demo.cmd`。就绪后浏览器会打开完整前端。演示包包含 Python、本地依赖、两份模型权重和 500 条 FAQ。[下载 Windows 演示包](https://github.com/tianyi11111/chinese-faq-dual-model/releases/latest)

## 从源码启动

准备 64 位 Python 3.13，将现有部署配套的 `wheelhouse/` 复制到项目根目录。在 PowerShell 运行以下命令，依赖从本地安装包读取。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip --isolated --disable-pip-version-check install --no-index --find-links .\wheelhouse --require-hashes -r requirements-offline-win-amd64-py313.txt
.\.venv\Scripts\python.exe start_local.py
```

启动后打开本机界面。使用 Ctrl+C 停止两个服务。[打开管理平台](http://127.0.0.1:7861/)

需要分别启动时，在两个窗口进入本目录，一个运行 `.\.venv\Scripts\python.exe start_backend.py`，另一个运行 `.\.venv\Scripts\python.exe start_frontend.py`。

## 功能入口

| 页面 | 可检查的功能 |
| --- | --- |
| 数据管理 | FAQ 目录、数据统计、CSV／Excel 导入清洗、可选 Quora 本地导入、保存划分和中文增强 |
| 模型配置 | BiLSTM、BiGRU 结构和参数对比 |
| 训练管理 | 单模型或双模型训练、曲线、暂停续训和真实评估 |
| 模型管理 | 登记、切换、导出权重和恢复原版 |
| 智能问答 | TF-IDF 与双模型排序、RRF 融合、候选详情和本机历史 |

可输入「社保缴费档次选高的还是低的？」验证默认权重的问答结果，预期推荐 FAQ-0001。后端健康检查显示 500 条 FAQ 和两路模型。[本地后端接口](http://127.0.0.1:8000/docs)

前端监听 7861，后端监听 8000，地址均为 127.0.0.1。两份原始权重在 `models/`，词表和编码配置在项目根目录。`processed/` 提供原训练划分，`evaluation/` 提供界面读取的检索评估数据。导入记录、训练结果和历史写入解压后的 `runtime/`。
