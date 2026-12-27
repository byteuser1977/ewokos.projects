# EWUI Kit 组件参考

EWUI Kit 是 [projects/ewuikit](../README.md) 独立项目提供的 59 个 Tailwind CSS
风格扩展组件。组件声明在
[`libs/ewuikit/include/ewui/Kit.h`](../libs/ewuikit/include/ewui/Kit.h)，
包含方式为 `#include <ewui/Kit.h>`（核心工具包头文件同样位于 `include/ewui/`）。

构建（在系统 SDK 已构建后）：

```sh
make -C projects/ewuikit ARCH=aarch64 HW=virt
```

库产物为 `system/build_aarch64/virt/lib/libewuikit.a`（自包含 EWUI 核心工具包 +
EWUI Kit），头文件安装到 `system/build_aarch64/virt/include/ewui/*.h`；demo 安装到
rootfs 的 `/apps/ewuikit_demos/ewuiKitDemo/ewuiKitDemo`。

逐组件的完整开发教程（含每个组件的代码示例）见：

- 中文：[docs/wiki/36-ewui-kit.zh.md](../../../docs/wiki/36-ewui-kit.zh.md)
- English: [docs/wiki/36-ewui-kit.md](../../../docs/wiki/36-ewui-kit.md)

---

组件按类别分为基础显示、表单、布局与高级组件，全部以 Tailwind CSS 工具类驱动样式，
并保持与 Widget++ 相同的 `setClass()` / 回调约定。组件声明在
`libs/ewuikit/include/ewui/Kit.h`，实现分布在：

| 文件 | 内容 |
| --- | --- |
| `libs/ewuikit/src/KitInternal.h` | 公共配色常量、`system-cn` 字体绘制、圆角填充 / 描边、开关轨道等绘制辅助 |
| `libs/ewuikit/src/KitChoice.h` | `ChoicePopup` / `ChoiceCatcher` / `ChoiceController` 通用的下拉浮层基础设施 |
| `libs/ewuikit/src/KitBasic.cc` | `kitDrawIcon()` 矢量图标库及基础显示组件 |
| `libs/ewuikit/src/KitForm.cc` | 表单类组件 |
| `libs/ewuikit/src/KitLayout.cc` | 布局与高级组件 |

## 组件总览（EWUI Kit → Widget++）

| EWUI Kit 组件 | Widget++ 实现 | 说明 |
| --- | --- | --- |
| Accordion | `Accordion` / `AccordionItem` | 已有控件 |
| AlertDialog | `AlertDialogBox` | 新增，可带图标变体（info / success / warning / error） |
| Alert | `Alert` | 新增，`KitAlertVariant` 四种语义 + 可关闭 |
| Attachment | `Attachment` | 新增，文件名 + 大小 + 可移除 |
| Avatar | `Avatar` / `AvatarGroup` | 已有控件 |
| Badge | `Badge` | 新增，可带状态圆点 |
| Bubble | `Bubble` | 新增，左右对齐聊天气泡 |
| Button | `Button` / `LabelButton` | 已有控件（EWUI `button()`） |
| Calendar | `Calendar` | 新增，月份切换、日期选择 |
| Carousel | `Carousel` | 新增，翻页箭头 / 圆点指示 / `onChange` |
| Chart | `Chart` | 新增，柱状图 / 折线图（`setMode(0/1)`） |
| Checkbox | `Checkbox` | 已有控件 |
| Clipboard | `Clipboard` | 新增，复制按钮 + 已复制状态 |
| Collapsible | `Collapsible` | 已有控件 |
| ColorPicker | `ColorPicker` | 新增，12 色调色板 |
| Combobox | `Combobox` | 新增，可输入过滤的下拉选择（浮层） |
| Command | `CommandPalette` | 新增，搜索过滤 + 高亮 + 回调 |
| DataTable | `DataTable` | 新增，`Table` 的可排序子类 |
| DatePicker | `DatePicker` | 新增，日期显示 + 点击弹出 `Calendar` 浮层 |
| DescriptionList | `DescriptionList` | 新增，键值对列表 |
| Dialog | `DialogBox` | 新增，全窗口模态浮层，带遮罩、确认 / 取消按钮，Esc 关闭 |
| Diff | `DiffView` | 新增，新增行 / 删除行 / 上下文着色 |
| Dock | `Dock` | 新增，标签页容器，切换多个页面 |
| DropdownButton | `DropdownButton` | 新增，点击弹出 `ChoiceController` 菜单 |
| Editor | `Editor` | 新增，深色代码编辑器（只读），轻量语法着色 + 行号 + 滚动 |
| Empty | `Empty` | 新增，图标 + 标题 + 描述 |
| Focus Trap | `FocusTrap` | 新增，Tab 键在子控件间循环焦点 |
| Form | `Form` / `FormItem` | 新增，表单容器 + 标签 / 描述 / 控件宿主 |
| GridLayout | `GridLayout` | 新增，固定列数网格容器 |
| GroupBox | `GroupBox` | 新增，带标题的分组框容器 |
| HoverCard | `HoverCard` | 新增，浮层卡片样式 |
| Icon | `Icon` / `kitDrawIcon()` | 新增，40 个内置矢量图标 |
| Image | `Image` | 已有控件 |
| Input Group | `InputGroup` | 新增，前缀 / 输入框 / 后缀组合 |
| Input | `EditLine` | 已有控件（EWUI `input()`） |
| Kbd | `Kbd` | 新增，键盘按键帽 |
| Label | `Label` | 已有控件 |
| List | `ItemList` / `VirtualList` | 新增，普通列表 / 虚拟滚动列表 |
| Marker | `Marker` | 新增，章节标记 |
| Menu | `MenuList` | 新增，菜单列表（`WidgetEx/Menu` 保留） |
| MessageScroller | `MessageScroller` | 新增，可滚动消息列表 |
| Message | `Message` | 新增，头像气泡消息 |
| Notification | `Notification` | 新增，通知卡片（带变体图标与关闭） |
| NumberInput | `NumberInput` | 已有控件 |
| OtpInput | `OtpInput` | 已有控件 |
| Pagination | `Pagination` | 已有控件 |
| Plot | `Plot` | 新增，散点 / 折线坐标图 |
| Popover | `Popover` | 新增，标题 + 正文浮层卡片 |
| Progress | `Progress` | 已有控件 |
| Questionnaire | `Questionnaire` | 新增，分步问卷 |
| Radio | `Radio` / `RadioGroup` | 已有控件 |
| Rating | `Rating` | 新增，星级评分 |
| Resizable | `Resizable` | 新增，可拖动分隔条的双面板容器 |
| Root View | `RootWidget` | 已有控件（EWUI `root()`） |
| Scrollable | `ScrollView` | 提升为通用控件（`include/ewui/ScrollView.h`） |
| Select | `Select` | 新增，下拉选择（浮层） |
| Settings | `Settings` | 新增，设置行列表（开关 / 值 / 跳转） |
| Sheet | `Sheet` | 新增，右侧滑出面板，带遮罩与关闭回调 |
| Shimmer | `Shimmer` | 新增，扫光占位动画 |
| Sidebar | `Sidebar` | 新增，侧边导航列表 |
| Skeleton | `Skeleton` | 新增，骨架屏占位 |
| Slider | `Slider` | 已有控件 |
| Speech | `SpeechButton` | 新增，录音状态与计时（UI 演示） |
| Spinner | `Spinner` | 新增，旋转加载动画 |
| StatusBar | `StatusBar` | 新增，左 / 中 / 右三段状态栏 |
| Stepper | `Stepper` | 新增，步骤条 |
| Switch | `SwitchButton` | 已有控件（EWUI `switch` 样式） |
| Table | `Table` | 新增，表头 / 列宽 / 排序 / 选中行 |
| Tabs | `Tabs` / `Tab` | 已有控件 |
| Tag | `Tag` | 新增，可关闭标签 |
| TextView | `Markdown` / `Text` | 已有控件 |
| Textarea | `Textarea` | 新增，多行文本编辑 |
| Theme | `ThemeSwitcher` | 新增，切换 `RootWidget::setStyleTheme()` |
| TimeField | `TimeField` | 新增，时 / 分 / 秒调节 |
| TitleBar | `TitleBar` | 已有控件 |
| Toggle | `Toggle` / `ToggleGroup` | 已有控件 |
| Toolbar | `Toolbar` | 已有控件 |
| Tooltip | `Tooltip` | 新增，深色气泡提示 |
| Tree | `TreeView` | 新增，可展开树（`ewui/Tree.h` 保留） |
| VirtualList | `VirtualList` | 新增，仅绘制可见行 |

## 使用方式

```cpp
#include <ewui/Ewui.h>
#include <ewui/Kit.h>
#include <ewui/ScrollView.h>
using namespace Ewok;

/* 直接创建并设置 Tailwind 尺寸 / 外观 */
Badge* badge = new Badge("New");
badge->setClass("w-16 h-6 rounded-full bg-indigo-500 text-white text-xs");

Select* sel = new Select("Pick one");
std::vector<std::string> opts;
opts.push_back("Apple");
opts.push_back("Banana");
sel->setOptions(opts);
sel->setOnChange([](int idx) { /* ... */ });

/* 模态对话框：打开时添加到 RootWidget overlay 之上 */
DialogBox* dlg = new DialogBox("Delete project?", "This cannot be undone.");
dlg->setButtons("Delete", "Cancel");
dlg->setOnConfirm([]() { /* ... */ });
dlg->open(rootWidget);   /* 关闭或析构时自动移除 overlay */
```

通用约定：

- 所有新组件继承 `Widget` / `Container`，`styleType()` 返回对应组件名；
- 默认采用 slate / indigo 配色；若通过 `setClass()` 传入 Tailwind 背景、文字色、
  圆角、边框等，绘制前会先调用 `paintStyle()`；
- 可变状态通过 `setOnChange` / `setOnSelect` / `setOnPick` / `setOnClick` 等回调通知；
- 交互状态通过 `MOUSE_STATE_CLICK`、`MOUSE_STATE_MOVE`（含滚轮）处理；可编辑控件
  通过 `RootWidget::focus()` + `onIM()` 接收键盘输入；
- 下拉 / 日期选择等浮层使用 `Container::addOverlay()` / `removeOverlay()` 挂到
  RootWidget 上，点击空白处的 `ChoiceCatcher` 自动关闭。

完整展示应用、四个分类页面和交互说明见
[`apps/ewuikit_demos/ewuiKitDemo`](../apps/ewuikit_demos/ewuiKitDemo/README.md)。
