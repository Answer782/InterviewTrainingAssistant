# Windows 便携包的第三方组件

本次预览版的项目自有内容以[个人学习许可](../LICENSE)提供。既有 MIT 授权继续按[历史 MIT 许可](licenses/legacy-application-MIT.txt)行使。第三方文件适用各自的声明和许可。

`notices/runtime-dependencies.json` 记录已收集文件对应的顶层 wheel 及 PyInstaller 版本。`notices/runtime-setuptools-vendored-dependencies.json` 记录同一构建中从 `setuptools` 内嵌目录收集的依赖，这些依赖的许可文件位于 `notices/setuptools-vendored/`。两份清单各自保留对应来源和版本，同名包可以出现在两份清单中。`notices/native-runtime.json` 记录随包原生组件的路径、文件版本、SHA-256 及能匹配到的 wheel 文件。

| 组件 | 随包材料 |
| --- | --- |
| CPython 3.11.9 | `notices/Python/LICENSE.txt` |
| NumPy、ONNX Runtime | `notices/` 中相应 wheel 的许可和第三方声明 |
| Qt 6.8.3、PySide6 6.8.3、Shiboken 6.8.3 | [LGPL v3 全文](licenses/qt/LGPL-3.0-only.txt) · [GPL v3 全文](licenses/qt/GPL-3.0-only.txt) |
| MathJax 3.2.2 | [MathJax 及其 TeX 字形](https://github.com/mathjax/MathJax-src/tree/3.2.2) 由 MathJax Consortium 提供。本包抽取 TeX、AMS 和 SVG 等模块，加入本地公式宏与输入限制，合并压缩为 `tex_svg.js`。[Apache 2.0 许可全文](licenses/mathjax-3.2.2-LICENSE.txt) |
| PyInstaller | `notices/` 中相应 wheel 附带的许可文本及 bootloader 分发例外 |
| Tokenizers 0.23.2 | 来自上游 `v0.23.2` 的 [Apache 许可全文](licenses/tokenizers-0.23.2-LICENSE.txt) |
| PyWinRT | 指定窗口截图所用，`notices/` 中相应 wheel 的许可和声明。[上游源码](https://github.com/pywinrt/pywinrt) |
| BGE small zh v1.5 | 完整便携包使用 Xenova 的 ONNX 转换版本作旧索引兼容。 [模型原始许可](https://huggingface.co/BAAI/bge-small-zh-v1.5) · [ONNX 来源](https://huggingface.co/Xenova/bge-small-zh-v1.5) · [MIT 许可全文](licenses/flagembedding-MIT.txt) |
| GTE multilingual base | 完整便携包使用 ONNX Community 转换的 INT8 模型作本地正文检索。 [模型原始许可](https://huggingface.co/Alibaba-NLP/gte-multilingual-base) · [ONNX 来源](https://huggingface.co/onnx-community/gte-multilingual-base/tree/2edbf5e672aab465f9ed4c154a8b61791c082c69) · [Apache 2.0 许可全文](licenses/tokenizers-0.23.2-LICENSE.txt) |

## Qt、PySide6 与 Shiboken

便携候选使用 Qt LGPL v3 路线准备分发资料。应用通过 PySide6 使用 Qt Core、Gui、Widgets、Network、Qml 和 Svg，以 DLL 和 Pyd 动态加载。Qt 的告知和许可义务适用于 DLL、Pyd 和冻结进去的 PySide6／Shiboken Python 代码。 [Qt 6.8 许可](https://doc.qt.io/qt-6.8/licensing.html) · [Qt for Python 6.8](https://doc.qt.io/qtforpython-6.8/) · [Qt 的 LGPL 义务说明](https://www.qt.io/development/open-source-lgpl-obligations)

| 组件 | `_internal` 下的路径 |
| --- | --- |
| Qt Core、Gui 和 Widgets | `PySide6/Qt6Core.dll`、`PySide6/Qt6Gui.dll`、`PySide6/Qt6Widgets.dll` |
| 公式排版和绘制所需的 Qt 模块 | `PySide6/Qt6Qml.dll`、`PySide6/Qt6Network.dll`、`PySide6/Qt6Svg.dll` |
| Windows 平台和现代样式 | `PySide6/plugins/platforms/qwindows.dll`、`PySide6/plugins/styles/qmodernwindowsstyle.dll` |
| PySide6 | `PySide6/pyside6.abi3.dll`、`PySide6/QtCore.pyd`、`PySide6/QtGui.pyd`、`PySide6/QtWidgets.pyd`、`PySide6/pyside6qml.abi3.dll`、`PySide6/QtQml.pyd`、`PySide6/QtNetwork.pyd`、`PySide6/QtSvg.pyd` |
| Shiboken | `shiboken6/shiboken6.abi3.dll`、`shiboken6/Shiboken.pyd` |

应用使用 Windows 上的 Qt Widgets 光栅渲染，构建清单保留 Windows 平台和样式插件。其他平台插件、软件 OpenGL 光栅器 `opengl32sw.dll`、Qt Quick 和整套 QML 插件不进入新候选。Qt Qml 提供本地脚本引擎，Qt Network 是其运行依赖，公式排版本身不请求互联网。该变更随最终包验证桌面启动与截图。 [Qt Windows 分发文件](https://doc.qt.io/qt-6.8/windows-deployment.html) · [Qt Windows 图形加速](https://doc.qt.io/qt-6.8/windows-graphics.html)

### 源码位置与版本

| 对应组件 | 上游 6.8.3 源码与 SHA-256 |
| --- | --- |
| Qt Core、Gui、Widgets、Network 以及两个插件 | [qtbase-everywhere-src-6.8.3.tar.xz](https://download.qt.io/archive/qt/6.8/6.8.3/submodules/qtbase-everywhere-src-6.8.3.tar.xz) · `56001b905601bb9023d399f3ba780d7fa940f3e4861e496a7c490331f49e0b80` |
| Qt Qml | [qtdeclarative-everywhere-src-6.8.3.tar.xz](https://download.qt.io/archive/qt/6.8/6.8.3/submodules/qtdeclarative-everywhere-src-6.8.3.tar.xz) · [上游校验值](https://download.qt.io/archive/qt/6.8/6.8.3/submodules/qtdeclarative-everywhere-src-6.8.3.tar.xz.mirrorlist) |
| Qt Svg | [qtsvg-everywhere-src-6.8.3.tar.xz](https://download.qt.io/archive/qt/6.8/6.8.3/submodules/qtsvg-everywhere-src-6.8.3.tar.xz) · [上游校验值](https://download.qt.io/archive/qt/6.8/6.8.3/submodules/qtsvg-everywhere-src-6.8.3.tar.xz.mirrorlist) |
| PySide6 与 Shiboken | [pyside-setup-everywhere-src-6.8.3.tar.xz](https://download.qt.io/official_releases/QtForPython/pyside6/PySide6-6.8.3-src/pyside-setup-everywhere-src-6.8.3.tar.xz) · `d2c896f7f1a6a7ea4c9f98cfe317272fd139703ddf612b86999f09e48aeef0e6` |

构建锁定 `PySide6`、`PySide6-Essentials` 和 `shiboken6` 的 Windows x64 wheel，版本均为 `6.8.3`。此工程从上游 wheel 提取所列文件，构建时未对 Qt 或绑定源码打补丁。完整 GPL／LGPL 文本直接取自 PySide 上游 `v6.8.3` 对应的提交 `3ae6c97953d563c33ff630f259716b01b81aa531`。原 wheel 附带的商业许可引用文件作为上游声明原样保留。 [Qt 源码校验值](https://download.qt.io/archive/qt/6.8/6.8.3/submodules/qtbase-everywhere-src-6.8.3.tar.xz.mirrorlist) · [PySide 源码校验值](https://download.qt.io/official_releases/QtForPython/pyside6/PySide6-6.8.3-src/pyside-setup-everywhere-src-6.8.3.tar.xz.mirrorlist)

[下载与本版对应的 Qt 6.8.3 源码和构建资料](https://github.com/Answer782/InterviewTrainingAssistant/tree/qt-6.8.3-source)。上表列出上游索引中的源码版本和校验值。 [LGPL v3 第 4 条](licenses/qt/LGPL-3.0-only.txt) · [GPL v3 第 6 条](licenses/qt/GPL-3.0-only.txt) · [Qt 第三方许可及 SBOM](https://doc.qt.io/qt-6.8/licensing.html)

### 替换和重建

用户可为调试所作库修改而进行逆向工程，并可运行使用兼容修改版本库的应用。打包目录保留 DLL 和 Pyd 的独立文件，启动时不会校验这些文件的散列。

1. 解压一个独立副本并退出该副本的进程。使用 Windows x64 的 MSVC 2022 和 Qt 6.8.3 源码构建共享 Qt。官方说明给出了 `configure`、CMake 构建和安装步骤。 [Qt 6.8 Windows 源码构建](https://doc.qt.io/qt-6.8/windows-building.html)
2. 只修改 Qt 时，在副本的原路径换入同一 ABI 的 `Qt6Core.dll`、`Qt6Gui.dll`、`Qt6Widgets.dll`、`Qt6Qml.dll`、`Qt6Network.dll`、`Qt6Svg.dll` 及同一 Qt 构建的两个插件，启动同一个 EXE。在副本确认窗口、设置和完全退出。以后更换架构、编译器 ABI 或 Qt 版本时，同时重建绑定。
3. 修改 PySide6、Shiboken 或其 Python 层时，在 CPython 3.11 x64 环境使用 PySide 6.8.3 源码和相匹配的 Qt `qtpaths.exe`。按官方 Windows 指南执行 `setup.py build` 和 `create_wheels.py`，将生成的同版 wheel 装入应用的构建虚拟环境。在与这份包对应的应用源码目录执行 `python -B -s maintenance/build_portable.py --output <新目录>`，再用生成的 ZIP 测试。这样能同步重新冻结绑定的 Python 代码。 [PySide 6.8 Windows 源码构建](https://doc.qt.io/qtforpython-6.8/building_from_source/windows.html)

## Microsoft Visual C++ 运行库

**公开 ZIP 从系统加载 Microsoft Visual C++ v14 x64 运行库，包内不附带该运行库。** 启动前请从 [Microsoft 官方下载页](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist/) 安装或更新 x64 版。Windows API set 与 UCRT 使用操作系统提供的版本。

公开 ZIP 使用针对标准 CRT 名称重制的 NumPy 2.4.6 wheel。开发环境按 `requirements.lock` 获取的上游 wheel 可能含有改名的 DLL。两种构建的二进制内容和摘要会有差别。以下是开发包中涉及的文件及来源，供自行构建时核对。 [Microsoft 确定要再分发的 DLL](https://learn.microsoft.com/en-us/cpp/windows/determining-which-dlls-to-redistribute) · [Visual Studio 2022 可再分发清单](https://learn.microsoft.com/en-us/visualstudio/releases/2022/redistribution)

| 文件 | 核对结果 |
| --- | --- |
| `msvcp140.dll`、`MSVCP140_1.dll`、`MSVCP140_2.dll`、`vcruntime140.dll`、`vcruntime140_1.dll` | 开发包中的 14.39.33520.0 来自 PySide6／Shiboken 的锁定 wheel，签名显示 The Qt Company Oy。Microsoft 的公开清单以许可及所列来源目录为条件。 |
| `msvcp140-a4c2229bdc2a2a630acdc095b4d86008.dll` | NumPy 2.4.6 wheel 的 `numpy.libs` 内为 14.40.33810.0，签名显示 Microsoft Windows Hardware Compatibility Publisher。NumPy 的 `_pocketfft_umath` 和 `_multiarray_umath` 按该改名导入。官方 x64 安装包提供标准名称的运行库，当前记录没有该改名文件的再分发依据。 |

语义模型、用户资料、设置、密钥、手机令牌和诊断由用户另行管理。另行引入模型时，以所选模型自身的许可和模型卡为准。

## 可选 4B 安装包

独立安装包使用 Qwen 官方发布的 Qwen3-Embedding-4B Q4_K_M GGUF，许可为 Apache-2.0。随包的 llama.cpp Windows Vulkan 运行组件来自 b13043，许可为 MIT。ZIP 内附两份许可和运行组件原附的 LLVM OpenMP 许可。模型与运行组件的来源及 SHA-256 写入安装包回执。 [Qwen GGUF 模型卡](https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF/tree/f4602530db1d980e16da9d7d3a70294cf5c190be) · [llama.cpp b13043](https://github.com/ggml-org/llama.cpp/releases/tag/b13043)
