# EWUI（Ewok UI）

EWUI 是 EwokOS 的独立 GUI 扩展工具包项目（`projects/ewuikit`）。系统原有的
`system/xwin/libs/widget++` 保持与上游 master 完全一致、不做任何修改；EWUI 的
全部工作都在本项目内，以扩展方式提供：

- **EWUI 核心工具包**（`libs/ewuikit`）：在 Widget++ 设计之上的完整扩展实现
  （扩展版 `Widget`/`Container`/`RootWidget` 等核心、`Style` Tailwind 样式引擎、
  `Ewui.h` 声明式构建器、扩展控件、`ScrollView`、`Markdown`、`MarkdownMath`、基于 libewebview 的 `WebView`），
  命名空间保持 `Ewok`，头文件统一位于 `include/ewui/`（`#include <ewui/...>`），
  编译为自包含的 `libewuikit.a`（不依赖系统 `libwidget++`）。
- **EWUI Kit**（`Kit.h`）：59 个 Tailwind 风格的扩展组件（基础 / 表单 / 布局 / 高级）。
- **Demo**（`apps/`）：9 个展示应用（含五子棋、俄罗斯方块、贪吃蛇 3 个原生游戏，以及 HTML/CSS/JS/Markdown 的 `webviewDemo`），全部只链接 `libewuikit.a`（`webviewDemo` 额外链接 ewebview）；其中 EWUI Kit 的 6 个 demo 归入 `apps/ewuikit_demos/`，安装到 `/apps/ewuikit_demos/<app>`。

## 目录结构

```
projects/ewuikit/
├── Makefile                 # 顶层入口：libs -> apps
├── README.md                # 本文件
├── libs/
│   ├── Makefile
│   └── ewuikit/             # EWUI 工具包库源码（自包含，编译为 libewuikit.a）
│       ├── Makefile         # 编译 src/*.cc 并安装 include/ewui/*.h 到 SDK
│       ├── include/
│       │   └── ewui/        # 全部公共头文件（<ewui/...>）
│       │       ├── Widget.h / Container.h / RootWidget.h / WidgetWin.h / ...
│       │       ├── Style.h / ControlUtil.h / Ewui.h
│       │       ├── ScrollView.h / Markdown.h / WebView.h
│       │       ├── Accordion.h / Avatar.h / Checkbox.h / ...（扩展控件）
│       │       └── Kit.h    # 59 个 EWUI Kit 组件声明（含 KitIcon）
│       ├── src/             # 对应实现（Widget.cc、Container.cc、Style.cc、
│       │                    #   Markdown.cc、MarkdownMath.cc、KitBasic.cc、
│       │                    #   KitForm.cc、KitLayout.cc、KitInternal.h、KitChoice.h 等）
│       └── tests/style.cc   # 主机端 Tailwind 解析测试（test-style）
├── docs/
│   ├── README.md            # EWUI Kit 组件总览、使用方式与约定
│   └── ewui-core.md         # EWUI 核心工具包：Tailwind 样式、EWUI 构建器、核心控件、Markdown
└── apps/
    ├── Makefile             # 构建全部 demo（DIRS）
    ├── demo.mk              # 各 demo 共用的构建规则（make.inc/链接/安装）
    ├── ewuikit_demos/       # EWUI Kit demo 分组（安装到 /apps/ewuikit_demos/<app>）
    │   ├── Makefile         # 构建 6 个 EWUI Kit demo
    │   ├── tailwindDemo/    # Tailwind + EWUI 最小示例（EWUI 核心）
    │   ├── widgetGallery/   # 核心控件总览（EWUI 核心）
    │   ├── widgetLab/       # 22 个核心控件交互参考 + 开发教程（EWUI 核心）
    │   ├── markdownDemo/    # Markdown 控件完整演示（EWUI 核心）
    │   ├── ewuiKitDemo/     # 59 个 EWUI Kit 组件四分类展示（链接 libewuikit.a）
    │   └── webviewDemo/     # WebView：HTML/CSS/JavaScript/Markdown 展示（链接 ewebview）
    ├── gameCommon.h         # 游戏共用绘制辅助（文本、渐变圆角、阴影）
    ├── gomoku/              # 五子棋（Jade & Wood Edition，AI 对战）
    ├── tetris/              # 俄罗斯方块（Neon Edition）
    └── snake/               # 贪吃蛇（Neon Garden Edition）
```

## Demo 应用

| 应用 | 路径 | 说明 | 依赖 |
| --- | --- | --- | --- |
| `tailwindDemo` | `apps/ewuikit_demos/tailwindDemo/` | Tailwind + EWUI 最小示例 | `libewuikit.a` |
| `widgetGallery` | `apps/ewuikit_demos/widgetGallery/` | 核心控件总览 | `libewuikit.a` |
| `widgetLab` | `apps/ewuikit_demos/widgetLab/` | 22 个核心控件交互参考（预览 + 代码 + 属性/样式/事件/组合说明） | `libewuikit.a` |
| `markdownDemo` | `apps/ewuikit_demos/markdownDemo/` | Markdown 控件完整演示 | `libewuikit.a` |
| `ewuiKitDemo` | `apps/ewuikit_demos/ewuiKitDemo/` | 59 个 EWUI Kit 组件四分类展示 | `libewuikit.a` |
| `webviewDemo` | `apps/ewuikit_demos/webviewDemo/` | WebView HTML/CSS/JS/Markdown 三标签页演示 | `libewuikit.a` + ewebview |
| `gomoku` | `apps/gomoku/` | 五子棋：木纹棋盘、三档 AI、悔棋/提示/先后手切换 | `libewuikit.a` |
| `tetris` | `apps/tetris/` | 俄罗斯方块 Neon 版：渐变发光方块、HOLD/NEXT、幽灵落点、7-bag | `libewuikit.a` |
| `snake` | `apps/snake/` | 贪吃蛇 Neon Garden 版：渐变蛇身、表情蛇头、苹果光晕、速度条 | `libewuikit.a` |

所有 demo 使用同一套 `apps/demo.mk` 构建规则，统一链接 `libewuikit.a`（不链接
系统 `libwidget++`），安装到 `$(SDK_DIR)/rootfs/apps/<app>/<app>`；EWUI Kit 的
6 个 demo 通过 `APP_SUBDIR = ewuikit_demos` 安装到
`$(SDK_DIR)/rootfs/apps/ewuikit_demos/<app>/<app>`。`webviewDemo` 额外链接
ewebview 引擎库。

## 依赖

- EWUI 工具包自包含于 `libs/ewuikit`，`libewuikit.a` 已包含 Widget++ 核心的全部
  扩展实现，不链接系统 `libwidget++.a`；
- **WebView 可选依赖**：复用 `projects/browser/libs/ewebview` 构建的 ewebview 引擎
  （`libewebview.a`、`liblitehtml.a`、`libmario_jsn.a`、`libeasm.a`、`libwebp.a`、
  `libtinyhttpsc.a`）；`make -C projects/ewuikit` 会自动先构建
  `projects/browser/libs/ewebview`（已构建时为 no-op），也可手动执行
  `make -C projects/browser/libs/ewebview OS_TYPE=ewokos ARCH=aarch64 HW=virt`。
  不使用 WebView 的 demo 不会被链接 ewebview 符号。
- EwokOS SDK 库：`libx++`/`libx`、`libfont`（仅使用公共字体 API）、`libgraph`、
  `libewokstl`、`libtinyjson`、`libclipboard` 等；粗体 / 斜体字形合成由 EWUI 自身
  的 `ewui/FontDraw.h` 实现。

系统原版 `system/xwin/libs/widget++` 与 master 保持一致，本项目的源码、头文件、
构建与 demo 均不修改它。

## 构建

先构建系统库（若尚未构建）：

```sh
make -C porting.qemu/system ARCH=aarch64 x -j8
```

再构建 EWUI Kit 与 demo：

```sh
make -C projects/ewuikit ARCH=aarch64 HW=virt
```

或走项目集成入口：

```sh
make -C porting.qemu/system ARCH=aarch64 projs ewuikit
```

构建产物：

- `system/build_aarch64/virt/lib/libewuikit.a`
- `system/build_aarch64/virt/include/ewui/*.h`（`Kit.h`、`Ewui.h`、`Style.h` 等全部头文件）
- `system/build_aarch64/virt/rootfs/apps/ewuikit_demos/{tailwindDemo,widgetGallery,widgetLab,markdownDemo,ewuiKitDemo,webviewDemo}/<app>`（EWUI Kit demo，经 xapps 显示在 `ewuikit_demos` 分组文件夹下）
- `system/build_aarch64/virt/rootfs/apps/{gomoku,tetris,snake}/<app>`（3 个游戏）

## 使用

应用只需链接 `libewuikit.a`（并链接 `-lx++ -lx -ltinyjson -lclipboard -lewokstl`，
不链接 `-lwidget++`，参考 `apps/demo.mk`），并：

```cpp
#include <ewui/Ewui.h>
#include <ewui/Kit.h>
#include <ewui/ScrollView.h>

using namespace Ewok;

Badge* badge = new Badge("New");
badge->setClass("w-16 h-6 rounded-full bg-indigo-500 text-white text-xs");

Select* sel = new Select("Pick one");
std::vector<std::string> opts;
opts.push_back("Apple");
opts.push_back("Banana");
sel->setOptions(opts);
sel->setOnChange([](int idx) { /* ... */ });
```

完整组件清单、API 约定见 [`docs/README.md`](docs/README.md)、核心工具包说明
[`docs/ewui-core.md`](docs/ewui-core.md) 与
[`apps/ewuikit_demos/ewuiKitDemo/README.md`](apps/ewuikit_demos/ewuiKitDemo/README.md)、WebView 说明
[`apps/ewuikit_demos/webviewDemo/README.md`](apps/ewuikit_demos/webviewDemo/README.md)，开发教程见 wiki：

- 中文：[docs/wiki/36-ewui-kit.zh.md](../../docs/wiki/36-ewui-kit.zh.md)
- English: [docs/wiki/36-ewui-kit.md](../../docs/wiki/36-ewui-kit.md)
- 核心 Widget++ 与 EWUI 构建器：[docs/wiki/35-widget-tailwind.zh.md](../../docs/wiki/35-widget-tailwind.zh.md)

## 运行 Demo

QEMU X 桌面启动后，从 `xapps` 打开，或在 `xterm` 中运行：

```sh
/apps/ewuikit_demos/tailwindDemo/tailwindDemo      # Tailwind + EWUI 最小示例
/apps/ewuikit_demos/widgetGallery/widgetGallery    # 核心控件总览
/apps/ewuikit_demos/widgetLab/widgetLab            # 22 个核心控件交互参考与教程
/apps/ewuikit_demos/markdownDemo/markdownDemo      # Markdown 控件完整演示
/apps/ewuikit_demos/ewuiKitDemo/ewuiKitDemo        # 59 个 EWUI Kit 组件展示
/apps/ewuikit_demos/webviewDemo/webviewDemo        # WebView：HTML/CSS/JS/Markdown 展示
/apps/gomoku/gomoku                  # 五子棋（AI 对战）
/apps/tetris/tetris                  # 俄罗斯方块 Neon 版
/apps/snake/snake                    # 贪吃蛇 Neon Garden 版
```

`ewuiKitDemo` 左侧 `Sidebar` 切换 Basics / Forms / Layout / Advanced 四类页面，
右侧 `ScrollView` 展示各组件卡片；详见 [`apps/ewuikit_demos/ewuiKitDemo/README.md`](apps/ewuikit_demos/ewuiKitDemo/README.md)。

## 说明

- `projects/` 是主仓库的 `ewokos.projects` 子模块；本项目的提交与推送在子模块
  仓库中进行，主仓库通过子模块指针引用。
- 组件 API 位于 `Ewok` 命名空间（`KitIcon`、`KitAlertVariant` 枚举及 59 个控件类），
  内部辅助位于 `Ewok::Kit` 命名空间。
