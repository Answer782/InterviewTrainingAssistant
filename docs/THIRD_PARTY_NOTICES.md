# Windows 便携包的第三方组件

本次预览版的项目自有内容以[个人学习许可](../LICENSE)提供。既有 MIT 授权继续按[历史 MIT 许可](licenses/legacy-application-MIT.txt)行使。便携候选包含 Python 及其依赖的第三方运行时，第三方文件适用各自的声明和许可。`notices/runtime-dependencies.json` 记录已收集文件对应的顶层 wheel 及 PyInstaller 版本。`notices/runtime-setuptools-vendored-dependencies.json` 记录同一构建中从 `setuptools` 内嵌目录收集的依赖，这些依赖的许可文件位于 `notices/setuptools-vendored/`。两份清单各自保留对应来源和版本，同名包可以出现在两份清单中。`notices/native-runtime.json` 记录 Qt、PySide6、Shiboken 和 Visual C++ 运行库在 ZIP 中的路径、文件版本、SHA-256 及能匹配到的 wheel 文件。 [应用许可](../LICENSE)

| 组件 | 随包材料 |
| --- | --- |
| CPython 3.11.9 | `notices/Python/LICENSE.txt` |
| NumPy、ONNX Runtime | `notices/` 中相应 wheel 的许可和第三方声明 |
| Qt 6.8.3、PySide6 6.8.3、Shiboken 6.8.3 | [LGPL v3 全文](licenses/qt/LGPL-3.0-only.txt) · [GPL v3 全文](licenses/qt/GPL-3.0-only.txt) |
| PyInstaller | `notices/` 中相应 wheel 附带的许可文本及 bootloader 分发例外 |
| Tokenizers 0.23.2 | 来自上游 `v0.23.2` 的 [Apache 许可全文](licenses/tokenizers-0.23.2-LICENSE.txt) |
| PyWinRT | 指定窗口截图所用，`notices/` 中相应 wheel 的许可和声明。[上游源码](https://github.com/pywinrt/pywinrt) |
| BGE small zh v1.5 | 完整便携包使用 Xenova 的 ONNX 转换版本作旧索引兼容。 [模型原始许可](https://huggingface.co/BAAI/bge-small-zh-v1.5) · [ONNX 来源](https://huggingface.co/Xenova/bge-small-zh-v1.5) · [MIT 许可全文](licenses/flagembedding-MIT.txt) |
| GTE multilingual base | 完整便携包使用 ONNX Community 转换的 INT8 模型作本地正文检索。 [模型原始许可](https://huggingface.co/Alibaba-NLP/gte-multilingual-base) · [ONNX 来源](https://huggingface.co/onnx-community/gte-multilingual-base/tree/2edbf5e672aab465f9ed4c154a8b61791c082c69) · [Apache 2.0 许可全文](licenses/tokenizers-0.23.2-LICENSE.txt) |

## Qt、PySide6 与 Shiboken

便携候选使用 Qt LGPL v3 路线准备分发资料。应用通过 PySide6 使用 Qt Core、Gui 和 Widgets，以 DLL 和 Pyd 动态加载。Qt 的告知和许可义务适用于 DLL、Pyd 和冻结进去的 PySide6／Shiboken Python 代码。 [Qt 6.8 许可](https://doc.qt.io/qt-6.8/licensing.html) · [Qt for Python 6.8](https://doc.qt.io/qtforpython-6.8/) · [Qt 的 LGPL 义务说明](https://www.qt.io/development/open-source-lgpl-obligations)

| 组件 | `_internal` 下的路径 |
| --- | --- |
| Qt Core、Gui 和 Widgets | `PySide6/Qt6Core.dll`、`PySide6/Qt6Gui.dll`、`PySide6/Qt6Widgets.dll` |
| Windows 平台和现代样式 | `PySide6/plugins/platforms/qwindows.dll`、`PySide6/plugins/styles/qmodernwindowsstyle.dll` |
| PySide6 | `PySide6/pyside6.abi3.dll`、`PySide6/QtCore.pyd`、`PySide6/QtGui.pyd`、`PySide6/QtWidgets.pyd` |
| Shiboken | `shiboken6/shiboken6.abi3.dll`、`shiboken6/Shiboken.pyd` |

应用使用 Windows 上的 Qt Widgets 光栅渲染，构建清单保留 Windows 平台和样式插件。其他平台插件、软件 OpenGL 光栅器 `opengl32sw.dll`、Qt Quick 和 QML 不进入新候选。该变更随最终包验证桌面启动与截图。 [Qt Windows 分发文件](https://doc.qt.io/qt-6.8/windows-deployment.html) · [Qt Windows 图形加速](https://doc.qt.io/qt-6.8/windows-graphics.html)

### 源码位置与版本

| 对应组件 | 上游 6.8.3 源码与 SHA-256 |
| --- | --- |
| Qt Core、Gui、Widgets 以及两个插件 | [qtbase-everywhere-src-6.8.3.tar.xz](https://download.qt.io/archive/qt/6.8/6.8.3/submodules/qtbase-everywhere-src-6.8.3.tar.xz) · `56001b905601bb9023d399f3ba780d7fa940f3e4861e496a7c490331f49e0b80` |
| PySide6 与 Shiboken | [pyside-setup-everywhere-src-6.8.3.tar.xz](https://download.qt.io/official_releases/QtForPython/pyside6/PySide6-6.8.3-src/pyside-setup-everywhere-src-6.8.3.tar.xz) · `d2c896f7f1a6a7ea4c9f98cfe317272fd139703ddf612b86999f09e48aeef0e6` |

构建锁定 `PySide6`、`PySide6-Essentials` 和 `shiboken6` 的 Windows x64 wheel，版本均为 `6.8.3`。此工程从上游 wheel 提取所列文件，构建时未对 Qt 或绑定源码打补丁。完整 GPL／LGPL 文本直接取自 PySide 上游 `v6.8.3` 对应的提交 `3ae6c97953d563c33ff630f259716b01b81aa531`。原 wheel 附带的商业许可引用文件作为上游声明原样保留。 [Qt 源码校验值](https://download.qt.io/archive/qt/6.8/6.8.3/submodules/qtbase-everywhere-src-6.8.3.tar.xz.mirrorlist) · [PySide 源码校验值](https://download.qt.io/official_releases/QtForPython/pyside6/PySide6-6.8.3-src/pyside-setup-everywhere-src-6.8.3.tar.xz.mirrorlist)

公开提供二进制前，需随同一发布记录提供相应完整源码和构建脚本的等价下载，核对实际 wheel 构建所用的配置、任何上游补丁和 QtBase 内嵌第三方声明。上表提供经上游索引核实的源码版本和校验值，实际 wheel 的完整构建输入仍待确认。 [LGPL v3 第 4 条](licenses/qt/LGPL-3.0-only.txt) · [GPL v3 第 6 条](licenses/qt/GPL-3.0-only.txt) · [Qt 第三方许可及 SBOM](https://doc.qt.io/qt-6.8/licensing.html)

### 替换和重建

用户可为调试所作库修改而进行逆向工程，并可运行使用兼容修改版本库的应用。打包目录保留 DLL 和 Pyd 的独立文件，启动时不会校验这些文件的散列。

1. 解压一个独立副本并退出该副本的进程。使用 Windows x64 的 MSVC 2022 和 Qt 6.8.3 源码构建共享 Qt。官方说明给出了 `configure`、CMake 构建和安装步骤。 [Qt 6.8 Windows 源码构建](https://doc.qt.io/qt-6.8/windows-building.html)
2. 只修改 Qt 时，在副本的原路径换入同一 ABI 的 `Qt6Core.dll`、`Qt6Gui.dll`、`Qt6Widgets.dll` 及同一 Qt 构建的两个插件，启动同一个 EXE。在副本确认窗口、设置和完全退出。以后更换架构、编译器 ABI 或 Qt 版本时，同时重建绑定。
3. 修改 PySide6、Shiboken 或其 Python 层时，在 CPython 3.11 x64 环境使用 PySide 6.8.3 源码和相匹配的 Qt `qtpaths.exe`。按官方 Windows 指南执行 `setup.py build` 和 `create_wheels.py`，将生成的同版 wheel 装入应用的构建虚拟环境。在与这份包对应的应用源码目录执行 `python -B -s maintenance/build_portable.py --output <新目录>`，再用生成的 ZIP 测试。这样能同步重新冻结绑定的 Python 代码。 [PySide 6.8 Windows 源码构建](https://doc.qt.io/qtforpython-6.8/building_from_source/windows.html)

## Microsoft Visual C++ 运行库

Windows 公开包使用 Windows 系统安装的 Microsoft Visual C++ v14 x64 运行库。首次使用或遇到运行库缺失时，请[从微软官方下载页](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist/)安装或更新 x64 版本。

公开包的 NumPy 2.4.6 从官方同版本源码构建，使用标准系统 DLL 名称。Qt 6.8.3、PySide6 与 Shiboken 的对应源码、公开构建脚本与版本校验随同发布提供。从锁定的官方 Python wheel 自行构建的是本地构建产物，软件的公开 Windows 包以发布页校验为准。
