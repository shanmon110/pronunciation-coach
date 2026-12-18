# 发音教练 · Pronunciation Coach

给香港粤语母语学习者用的英语发音练习网页。它只指出**影响别人听懂**的发音问题（例如 ship 读成 sheep、night 读成 light），不把香港口音本身当作错误。界面是繁体中文（香港用语），练习句子是英文。

*An English pronunciation practice web app for Cantonese-speaking learners in Hong Kong. It focuses on intelligibility (e.g. ship vs sheep, night vs light) rather than accent reduction. Everything runs on your own machine with open models; no audio is sent to third-party services.*

> ⚠️ 这是研究原型。机器判断目前只用合成语音测试过，**尚未用香港学习者的真人录音验证**，可能听错或漏听，请把结果当作参考。

![首页](eval/ux_round2/screens/after-01-home-first-visit.jpg)

## 功能

- **试读一句（约 30 秒）**：听示范 → 录音 → 看回馈（「目標 sit /ɪ/ · 聽似 seat /iː/」和一条建议）→ 听自己 → 再录一次比较 → 试试新词（迁移练习）。
- **只听不说**：8 题听辨，不需要麦克风；错题合并显示，只重练错的那几组。
- **完整诊断 · 12 句**：约 3 分钟，找出最值得练的两三个音；可以跳过、中途离开后接着读。
- **自由练习**：输入任何英文句子来练。
- **我的档案**：上次练习、下一步建议、各个目标音的记录。只保存统计数字，连到浏览器里的匿名编号，可随时删除。

## 一键安装和启动

**需要**：Linux（推荐 Ubuntu 22.04 / 24.04）、Python 3.10 或更新、NVIDIA 显卡；可以连网下载模型。

```bash
git clone <本仓库地址> pronunciation-coach
cd pronunciation-coach
bash start.sh
```

第一次运行会自动：安装 espeak-ng → 建立 Python 虚拟环境 → 下载模型 → 启动服务。之后每次运行 `bash start.sh` 只是启动。看到 `Uvicorn running on http://127.0.0.1:6006` 后，用**同一台电脑**的浏览器打开 <http://localhost:6006/>。

所有东西都装在仓库里的 `runtime/` 目录；删掉它就是完全卸载。下载中断了，重新运行会接着下载。

### 两个版本

| | 完整版（默认） | 精简版 |
|---|---|---|
| 启动命令 | `bash start.sh` | `PRON_PROFILE=basic bash start.sh` |
| 显存 | 约 24 GB 以上 | 约 8 GB |
| 下载量 | 约 25 GB | 约 5 GB |
| 发音判断 | 相同 | 相同 |
| 教练的话 | 由 Qwen3-Omni 改写得更自然 | 固定句式 |
| 证据不足时 | 让 Qwen3-Omni 再听一次做二选一复核 | 直接显示「暫時無法判斷」 |

没有 NVIDIA 显卡时会自动改用精简版，在 CPU 上也能跑，但每次分析要慢很多。

### 国内网络

脚本会先试 Hugging Face，连不上就自动改用国内镜像（ModelScope、阿里云 PyPI、清华 conda-forge）。也可以手动指定：`PRON_MIRROR=cn bash start.sh`。

## 给别人用（远程访问）

浏览器**只在 HTTPS 或 localhost 下才允许网页使用麦克风**。所以：

- **自己在另一台电脑上用**：用 SSH 隧道，`ssh -L 6006:127.0.0.1:6006 用户@服务器`，然后在自己电脑打开 <http://localhost:6006/>。
- **给学生或老师用**：`HOST=0.0.0.0 bash start.sh`，再在前面放一个 HTTPS 反向代理（例如 Caddy、Nginx，或云平台自带的 HTTPS 端口映射）。

> 服务**没有登录**，拿到网址的人都能使用并占用显卡。服务端有每分钟请求总数上限（`PRON_MAX_REQUESTS_PER_MINUTE`，默认 120）。

## 常用选项

| 环境变量 | 作用 |
|---|---|
| `PRON_PROFILE=basic` | 精简版，不装大语言模型 |
| `PRON_MIRROR=hf` / `cn` | 指定下载来源 |
| `HOST`, `PORT` | 监听地址和端口（默认 `127.0.0.1:6006`） |
| `PRON_HOME` | 环境和模型放在哪里（默认 `./runtime`） |
| `PRON_LISTENER=wav2vec2` | 朗读诊断改用 wav2vec2（默认 POWSM-CTC） |
| `PRON_CHAT=none` | 已装完整版但临时不用大语言模型 |
| `PYTHON` | 用哪个 Python 建环境 |

## 隐私

- 录音只在内存中分析，分析完即丢弃，不写入磁盘，不发往任何第三方服务。
- 服务器只保存统计数字（例如「/n/ 有 10 次机会，3 次有问题」）和预设题目的名称，不保存录音，也不保存用户自己输入的句子。
- 身份只是浏览器里随机生成的匿名编号，「我的檔案」里可以一键删除全部记录。
- 练习时的回听录音只在当前网页的内存里，换句、刷新或关闭页面就清除。

## 使用的开源模型

| 用途 | 模型 | 许可 |
|---|---|---|
| 朗读诊断：听出实际发了哪些音 | [espnet/powsm_ctc](https://huggingface.co/espnet/powsm_ctc) | CC BY 4.0 |
| 听辨课判断、后备听音 | [facebook/wav2vec2-lv-60-espeak-cv-ft](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft) | Apache-2.0 |
| 语音识别 | [OpenMOSS-Team/MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize) | Apache-2.0 |
| 教练措辞、证据不足时复核（完整版） | [Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct)（[GGUF](https://huggingface.co/ggml-org/Qwen3-Omni-30B-A3B-Instruct-GGUF)，经 [llama.cpp](https://github.com/ggml-org/llama.cpp) 运行） | Apache-2.0 |
| 英文转音素 | [espeak-ng](https://github.com/espeak-ng/espeak-ng)（作为独立程序调用） | GPL-3.0 |

示范发音用的是浏览器自带的合成语音。

## 项目结构

```
start.sh              一键安装并启动
scripts/setup.sh      安装环境和下载模型（可重复运行）
scripts/run.sh        启动服务；scripts/run_omni.sh 启动 Qwen3-Omni
server/               后端（FastAPI）：app.py 接口，coach.py 教练逻辑，diagnose.py 发音诊断，rules.py 判断规则，items.py 题库
web/                  前端：index.html 主程序，lesson.html 听辨课
tests/                逻辑测试、浏览器测试工具、生成合成测试录音的脚本
eval/                 评测记录和截图（eval/ux_round2/RESULTS.md 是最近一轮验收）
third_party/          torchaudio 占位模块（没有和当前 PyTorch 配套的 torchaudio 时让 espnet 能载入）
```

## 测试

```bash
runtime/venv/bin/python tests/test_logic.py              # 逻辑测试，不需要模型和显卡
bash tests/make_tts_clips.sh                             # 用 macOS 系统语音生成合成测试录音（只能在 Mac 上运行）
runtime/venv/bin/python scripts/regression_vowels.py     # 元音对立回归（服务需在运行；录音放在 runtime/data/vowels）
```

## 已知限制

- 只用合成语音测试过，没有用香港学习者的真人录音验证；判断阈值也还没有用真实数据校准。
- 只在桌面浏览器里模拟过手机尺寸，未在真实手机上做完整测试。
- 完整诊断读到一半的进度只保存在服务器内存里，服务重启后要重新开始。
- 没有登录和用户管理，不适合直接公开部署。
