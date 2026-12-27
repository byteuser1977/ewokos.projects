# webviewDemo —— EWUI WebView（HTML / CSS / JavaScript / Markdown）

展示 EWUI 新增的 `WebView` 控件：把项目已有的 **libewebview** HTML/CSS/JS
引擎封装成标准 EWUI 控件（继承 `Scrollable`，支持鼠标、滚轮/拖动滚动、键盘输入、
HiDPI 和零拷贝帧 blit），同时复用 EWUI `Markdown` 解析器把 Markdown 转成
带样式的 HTML 交给 ewebview 渲染。

三个标签页由同一 `WebView` 驱动：

| 标签页 | 内容 |
| --- | --- |
| **HTML** | 富文本 HTML/CSS：渐变 Hero、卡片、表格、引用、内联 SVG、`data:` PNG 图片、`<input>` / `<button>` 表单控件 |
| **Markdown** | 标题、强调、删除线、行内代码、链接、任务列表、表格、代码块、内联 SVG、由 MarkdownMath 排版为 PNG 图片的行内/块级数学公式 |
| **JavaScript** | 实时 JavaScript：DOM 计数器（点击 +1 / +5 / Reset）、`setInterval` 时钟、Canvas 2D 柱状动画；工具栏 **Eval JS +10** 演示 C++ `evalJS()` 调用页面函数 |

## 构建与运行

`WebView` 复用 `projects/browser/libs/ewebview` 生成的 `libewebview.a` 等库。
`projects/ewuikit` 的构建规则会自动先构建 ewebview（已构建时为 no-op），也可以手动执行：

```sh
make -C porting.qemu/system ARCH=aarch64 x -j8
make -C projects/ewuikit ARCH=aarch64 HW=virt
# 等价于先构建 projects/browser/libs/ewebview，再构建 ewuikit 的 libs 与 demo
```

启动 QEMU X 桌面后从 `xapps` 打开 **webviewDemo**，或在 `xterm` 中运行：

```sh
/apps/ewuikit_demos/webviewDemo/webviewDemo
```

## WebView 控件用法

头文件：`<ewui/WebView.h>`，并已包含进 `<ewui/Ewui.h>`（可直接用 `webview()` 构建器）。

```cpp
#include <ewui/Ewui.h>
using namespace Ewok;

WebView* web = new WebView();          // dpr<=0 时跟随 X HiDPI 比例

// 1. 导航到 URL（http/https/file/res/data）
web->loadUrl("https://example.com/");
// 2. 直接加载 HTML 片段或完整文档
web->loadHtml("<html><body><h1>Hello WebView</h1></body></html>");
// 3. 加载 Markdown（EWUI Markdown 解析器 -> HTML -> ewebview）
web->loadMarkdown("# 标题\n\n**粗体** 与 `code`");
// 4. 从 C++ 执行页面 JavaScript
web->evalJS("document.title = 'changed';");
// 5. 控制 JavaScript 与默认样式
web->setJSEnabled(true);
web->setDefaultCSS("res://html/default.css");   // 可选：覆盖内置 UA 样式
web->setBasePath("/home/root/docs");            // Markdown 相对资源基路径
```

事件回调（均在 UI 线程由 `onTimer()` 内的 `ewebview_tick()` 触发）：

```cpp
web->onUrlChanged   = [](const std::string& url) { ... };
web->onTitleChanged = [](const std::string& title) { ... };
web->onBuildStatus  = [](const std::string& text, int progress) { ... };
web->onStatusChanged= [](const std::string& text) { ... };
web->onDialog       = [](const std::string& text) { ... };
web->onTaskStart / onTaskEnd / onTaskFailed / onTasksEnd
```

其它接口：`getCurrentUrl()`、`getTitle()`、`getStatus()`、`getProgress()`、
`isBuilding()`、`isIdle()`、`stopLoading()`、`reload()`、`getDpr()`、
`setAttr("url"/"html"/"markdown"/"basePath")`。

窗口/父控件需要开启定时器，例如：

```cpp
win.setTimer(30);   // 30fps 驱动 WebView::onTimer() -> ewebview_tick()
```

## 实现要点（复用已有代码）

- **前端包装**：移植自已有的 `projects/browser/libs/widget++/src/WidgetWebview/WidgetWebview.cc`，
  改成 EWUI `WebView : Scrollable`，保留零拷贝 blit、HiDPI、滚动、鼠标转发、构建进度
  遮罩等逻辑；额外增加键盘输入转发（`onIM` → `ewebview_post_key()`）。
- **引擎**：直接链接 `projects/browser` 构建的 `libewebview.a`、`liblitehtml.a`、
  `libmario_jsn.a`、`libeasm.a`、`libwebp.a`、`libtinyhttpsc.a`、`libsocket.a`；
  不修改 ewebview 源码。
- **默认 UA 样式**：ewebview/litehtml 默认不带 UA CSS（head/title 会显示、块级元素
  不换行），WebView 内置一份精简 HTML5 UA 样式表并通过 `data:text/css;...` 设置为
  default CSS，保证开箱可用；用户可通过 `setDefaultCSS()` 覆盖。
- **Markdown → HTML**：在 `Markdown.cc` 中复用现有的块级/行内解析器（`parseBlocks` /
  `parseInline`），新增公开函数 `markdownToHtml()`；给 `Inline` 增加 `href` 字段保留
  链接地址。`WebView::loadMarkdown()` 用内置 CSS 包装成完整 HTML 文档后通过
  `data:text/html,...` 加载（ewebview 自带 `data:` URL 解码）。
- **HTML 标题**：ewebview 的 `on_title` 只在 JS 修改 `document.title` 时触发，
  `loadHtml()` 额外提取 `<title>` 并触发 `onTitleChanged`。
- **图片/资源**：支持内联 `<svg>`、`data:` 图片（PNG 等）和 ewebview 原生支持的
  网络/`res://` 资源；`file://` 资源由 ewebview EwokOS port 提供。
- **atoll 兼容**：ewebview 的 `js_dom.c` 调用的 `atoll` 已由系统 libc
  （`libgloss/compat.c`，基于 `strtoll`）提供；`WebView.cc` 中原有的兼容 shim
  已移除，避免与 libc 重复定义导致链接失败。

## 已知限制

- 依赖 ewebview（mario JS VM + litehtml/Gumbo），二进制体积约 5 MB。
- 页面布局/CSS 遵循 litehtml 支持范围；内联 SVG 由 plutovg 光栅化，SVG `<text>` 不保证渲染。
- ewebview 的默认文档标题事件不覆盖静态 `<title>`，WebView 已自行提取；通过
  `document.title` 动态修改仍会触发 `onTitleChanged`。

## 源码

| 文件 | 说明 |
| --- | --- |
| `../../../libs/ewuikit/include/ewui/WebView.h` | WebView 公共接口 |
| `../../../libs/ewuikit/src/WebView.cc` | ewebview 封装、UA CSS、输入/绘制/回调 |
| `../../../libs/ewuikit/src/Markdown.cc` | `markdownToHtml()` 导出器（复用既有解析器） |
| `webviewDemo.cc` | 三标签页展示应用 |
| `res/icon.png` | 应用图标 |

更多请见 [`projects/ewuikit`](../../../README.md)。
