# EWUI 核心工具包：Tailwind CSS 与 EWUI 声明式构建器

本文件介绍 `projects/ewuikit/libs/ewuikit` 提供的 EWUI 核心工具包。它在系统原版
`system/xwin/libs/widget++`（保持上游 master 不变）的设计之上，以独立项目的
方式扩展实现：包含扩展后的核心控件树（`Widget`/`Container`/`RootWidget` 等）、
Tailwind 样式引擎（`Style`）、EWUI 声明式构建器（`Ewui.h`）、扩展控件、
`ScrollView` 与 `Markdown` 控件。头文件统一位于 `include/ewui/`，命名空间保持
`Ewok`，编译为自包含的 `libewuikit.a`，应用不需要链接 `libwidget++`，也不需要
QuickJS、HTML 或外部样式表。未设置 `class` 的控件继续使用原有绘制路径。

特点：

- **EWUI 风格的声明式链式 API**（`ewui/Ewui.h`）：`div()`、`label()`、
  `button()`、`input()` 以及 `.flex().flex_col().gap_4().bg("slate-900")`；
  `.hover([](Tw& s) { s.bg("blue-600"); })` 接受样式闭包，和 EWUI 的
  `.hover(|style| ...)` 一致。
- **Tailwind 工具类**：尺寸、间距、flex、grid、颜色（含完整调色板和
  `rgb()`/`rgba()`）、圆角、边框、阴影、渐变、透明度、字号/对齐/粗细。
- **状态与响应式变体**：`hover:`、`active:`、`focus:`、`disabled:`、`dark:`、
  `checked:`、`sm/md/lg/xl/2xl:`，可在闭包中嵌套组合。
- **直接集成到 Widget++ 控件**：`Container`（flex/grid 布局）、`Blank`、
  `RootWidget`、`Label`、`Button`、`LabelButton`、`EditLine`、`SwitchButton`。
- **主题**：`RootWidget::setStyleTheme(true)` 切换深色，并支持 semantic 颜色
  （`surface`、`primary`、`secondary`、`accent`、`on-accent`、`line` 等）和
  自定义 `StyleTheme` 调色板。

## 使用方式

```cpp
#include <ewui/Ewui.h>
using namespace Ewok;

Element view = root().flex().flex_col().size_full().p_8().gap_4()
    .bg("slate-100").dark([](Tw& s) { s.bg("slate-900"); });
RootWidget* rw = static_cast<RootWidget*>(view.widget());

Element counter = label("0").text_6xl().font_bold().text_color("indigo-600");
Label* value = counter.widgetAs<Label>();

Element plus = button("+").px_6().py_2().rounded_xl()
    .bg("indigo-500").text_color("white").font_semibold()
    .hover([](Tw& s) { s.bg("indigo-400"); })
    .active([](Tw& s) { s.bg("indigo-600"); })
    .on_click([value]() { value->setLabel("1"); });

view.child(plus);
win.setRoot(static_cast<RootWidget*>(view.release()));
```

`Element` 负责构建阶段的控件所有权；`child()` 将控件移交给容器，
`release()` 将根节点交给 `WidgetWin`/`RootWidget`。元素对象可作为轻量句柄
复制，同一底层控件被容器接管后不会重复释放。

等价于传统方式的 `setClass()`：

```cpp
root->setClass("flex-col gap-4 p-8 bg-slate-100 dark:bg-slate-900");
button->setClass("px-6 py-2 rounded-xl bg-indigo-500 hover:bg-indigo-400");
```

### 分类构建器（Categorized Builders）

为了便于查找与书写，`StyleOps` 在保留全部原有扁平方法（`flex_col()`、
`p_4()`、`bg()`、`rounded_xl()` 等）的前提下，新增了按 Tailwind 文档分类的
子构建器代理。每个分类方法返回代理自身，可连续调用，也能随时切换到其它分类，
并继续使用 `Element` 的 `child()` / `on_click()` / `hover()` 等原有接口：

```cpp
Element card = div()
    .layout().relative().overflow_hidden()
    .flexbox_grid().flex().flex_col().gap("3")
    .spacing().padding("6").margin_bottom("4")
    .sizing().width("full")
    .typography().font_size("2xl").font_bold().text_color("white")
    .backgrounds().color("slate-900")
    .borders().radius("2xl")
    .effects().shadow_lg()
    .hover([](Tw& s) { s.backgrounds().color("slate-800"); });

Element page = root().flexbox_grid().flex().flex_col()
    .spacing().padding("8")
    .child(card);
```

分类访问器与命名（除特别说明外，参数均为 Tailwind 值字符串）：

| 分类（Tailwind） | 访问器 | 主要方法与示例 |
| --- | --- | --- |
| Layout | `.layout()` | display：`block/inline_block/inline_display/hidden/contents`；定位：`relative/absolute/static_position/inset/inset_x/inset_y/top/right/bottom/left`；溢出：`overflow/overflow_x/overflow_y` 及 `overflow_hidden/clip/auto/scroll/visible` 等 |
| Flexbox & Grid | `.flexbox_grid()` | 显示：`flex/inline_flex/grid/inline_grid`；方向/换行：`flex_row/flex_col/flex_row_reverse/flex_col_reverse/flex_wrap/flex_wrap_reverse/flex_nowrap`；弹性项：`flex_1/flex_auto/flex_none/grow/grow_0/grow_by/shrink/shrink_0/shrink_by/basis/basis_auto/basis_full`；顺序：`order/order_first/order_last/order_none`；Grid：`grid_cols/grid_rows/grid_cols_template/grid_rows_template/col_span/row_span/col_span_full/row_span_full/col_start/row_start/col_end/row_end/grid_flow_*/auto_cols/auto_rows`；对齐：`items_*/justify_*/justify_items_*/justify_self_*/self_*/content_*/place_items_*/place_content_*/place_self_*`；间距：`gap/gap_x/gap_y` |
| Spacing | `.spacing()` | 内边距：`padding/padding_x/padding_y/padding_top/right/bottom/left`（短别名 `p/px/py/pt/pr/pb/pl`）；外边距：`margin/margin_x/margin_y/margin_top/right/bottom/left`（短别名 `m/mx/my/mt/mr/mb/ml`、`margin_auto/margin_x_auto/margin_y_auto`；负数写 `margin("-4")`）；`space_x/space_y/space_x_reverse/space_y_reverse` |
| Sizing | `.sizing()` | `width/height/size/min_width/min_height/max_width/max_height`；快捷：`width_full/height_full/size_full/width_screen/height_screen/width_fit/height_fit/width_auto/height_auto` |
| Typography | `.typography()` | `font_sans/font_serif/font_mono/font_weight/font_thin…font_black`；`font_size/text_size` 及 `text_xs…text_9xl`；`text_left/center/right`、`text_color`（字符串或 `Color`）；`italic/not_italic`、`uppercase/lowercase/capitalize/normal_case`；`underline/overline/line_through/no_underline/decoration/underline_offset/truncate/text_ellipsis/text_clip/whitespace_nowrap/whitespace_normal`；`leading`；`text_shadow/text_shadow_size/text_shadow_none` |
| Backgrounds | `.backgrounds()` | `color`（字符串或 `Color`）/`bg_color`；渐变：`gradient_to_*/linear_45/radial/conic/from/via/to/stop_to`；图片：`image_url/image/image_none`；`size/size_auto/size_cover/size_contain`、`position/position_center/top/bottom/left/right/top_left`、`repeat/no_repeat/repeat_x/repeat_y`、`blend_mode` |
| Borders | `.borders()` | `border/width/width_t/r/b/l/x/y/width_0/1/2/4/8`、`color/color_t/r/b/l/x/y`；圆角：`rounded/radius/radius_t/r/b/l/tl/tr/br/bl/rounded_none/sm/md/lg/xl/2xl/3xl/full`；`outline/outline_none/outline_width/outline_color/outline_offset/outline_style`；`ring/ring_width/ring_color/ring_inset/ring_offset_width/ring_offset_color` |
| Effects | `.effects()` | `shadow/shadow_none/shadow_sm/md/lg/xl/2xl/shadow_size/shadow_color`；`opacity`/`opacity_percent`；`mix_blend_mode`；Mask：`mask_none/mask_image_url/mask_size/mask_position/mask_repeat/mask_no_repeat/mask_repeat_x/mask_repeat_y/mask_mode/mask_type/mask_composite/mask_clip/mask_origin` |
| Filters | `.filters()` | `blur/brightness/contrast/hue_rotate/saturate/grayscale/grayscale_0/sepia/sepia_0/invert/invert_0/drop_shadow/filter_none`；Backdrop：`backdrop_blur/backdrop_brightness/backdrop_contrast/backdrop_hue_rotate/backdrop_saturate/backdrop_grayscale/backdrop_grayscale_0/backdrop_sepia/backdrop_sepia_0/backdrop_invert/backdrop_invert_0/backdrop_opacity/backdrop_none` |
| Tables | `.tables()` | `table/inline_table/caption/cell/row/row_group/header_group/footer_group/column/column_group`；`layout`（`"fixed"`/`"auto"`）；`collapse/separate/spacing/spacing_x/spacing_y`；`caption_top/caption_bottom` |
| Transitions & Animation | `.transitions()` | `transition/transition_none/transition_all/transition_colors/transition_transform/transition_opacity`；`duration/animate/animate_none/animate_spin/animate_ping/animate_pulse/animate_bounce` |
| Transforms | `.transforms()` | `transform_none/transform_gpu/transform_cpu`；`origin/scale/scale_x/scale_y/rotate/rotate_x/rotate_y/rotate_z/translate_x/translate_y/translate_z/skew_x/skew_y`（负值可直接写 `translate_x("-1/2")`）；`perspective/perspective_origin/transform_style/transform_style_flat/transform_style_preserve_3d/backface_hidden/backface_visible` |
| Interactivity | `.interactivity()` | `pointer_events/pointer_events_none/pointer_events_auto`；`cursor`；`select/select_none/select_text/select_all/select_auto`；`resize/resize_none/resize_x/resize_y/resize_both`；`scroll_behavior/scroll_smooth/scroll_auto`；`scroll_margin*/scroll_padding*`；`snap_none/x/y/both/mandatory/proximity/start/end/center/align_none/normal/always`；`scrollbar_auto/thin/gutter_auto/gutter_stable/gutter_both_edges`、`scrollbar_thumb`、`scrollbar_track` |

说明：

- 所有分类代理都继承自 `Element` / `Tw`，方法返回代理自身，因此可以连续调用
  或继续 `child()`、`on_click()`、`hover()` 等；也可以直接赋值给 `Element`。
- 原有扁平方法完全保留（`flex_row()`、`p_4()`、`bg()`、`rounded_xl()` 等），
  两种写法可以自由混用。
- 带 `*` 前缀/后缀的方法中，负数统一通过字符串前导 `-` 传入，例如
  `margin("-4")` 生成 `-m-4`，`translate_x("-1/2")` 生成 `-translate-x-1/2`。
- `gap` 按 Tailwind 文档归入 Flexbox & Grid；若习惯将其视为间距，仍可直接
  使用原扁平方法 `gap_4()`。

## 示例 Demo

完整示例位于 [`../apps/ewuikit_demos/tailwindDemo`](../apps/ewuikit_demos/tailwindDemo)：
一个带计数器、调色板、渐变、阴影、禁用/悬停按钮和深浅主题切换的窗口。
窗口打开后会在 Applications（xapps）的 **ewuikit_demos** 文件夹中以 **tailwindDemo** 图标出现，也可以在
xterm 中运行：

```sh
/apps/ewuikit_demos/tailwindDemo/tailwindDemo
```

构建：

```sh
make -C projects/ewuikit ARCH=aarch64 HW=virt
# 单个 demo：
make -C projects/ewuikit/apps/ewuikit_demos/tailwindDemo ARCH=aarch64 HW=virt
```

或在构建系统 SDK 后走项目集成入口：

```sh
make -C porting.qemu/system ARCH=aarch64 x -j8
make -C porting.qemu/system ARCH=aarch64 projs ewuikit
```

## 支持的样式范围

`Style::resolve()`（`src/Style.cc`）解析常见的 Tailwind 类名：

| 类别 | 示例 |
| --- | --- |
| 尺寸与间距 | `p-4 px-2.5 pt-[7px] m-1 mx-auto -mt-2 gap-2 gap-x-3 gap-y-1 space-x-4 w-full w-screen w-fit h-[31px] w-1/2 w-[50%] max-w-prose min-w-1/3 max-h-full size-5` |
| Flex 排列 | `flex flex-row flex-col flex-row-reverse flex-col-reverse flex-wrap flex-wrap-reverse flex-1 flex-auto flex-none grow grow-0 shrink shrink-0 basis-auto basis-1/2 basis-full` |
| Flex 对齐 | `items-center justify-between self-center content-around place-items-center place-content-between place-self-end` |
| Grid 排列 | `grid grid-cols-3 grid-rows-2 col-span-2 row-span-full col-start-2 row-start-3 justify-items-center justify-self-end` |
| 定位 | `relative absolute static inset-0 inset-x-2 inset-y-1/2 top-4 -bottom-2 left-full top-1/2 overflow-hidden overflow-x-clip` |
| 显示 | `hidden block inline-block inline flex inline-flex grid inline-grid` |
| 顺序 | `order-first order-last order-none order-3` |
| 颜色 | `bg-slate-900 text-white border-slate-700 bg-neutral-500 text-stone-500 bg-current bg-(--color-blue-500) bg-[var(--color-accent)] bg-[#505050ff] bg-black/50` |
| 绘制 | `rounded-2xl rounded-tl-2xl border border-2 border-t-red-500 shadow-lg shadow-black/20 opacity-40 outline-2 outline-offset-2 outline-blue-500 ring-2 ring-blue-500 ring-offset-2 ring-offset-white` |
| 排版 | `text-xs … text-9xl text-left/center/right font-sans/mono/serif font-thin … font-black italic uppercase underline decoration-2 decoration-red-500 underline-offset-4 leading-none/tight/snug/normal/relaxed/loose truncate text-ellipsis whitespace-nowrap` |
| 背景 | `bg-[url('/usr/system/icons/ewok.png')] bg-contain bg-cover bg-center bg-top-left bg-no-repeat bg-repeat-x bg-gradient-to-r from-indigo-500 via-violet-500 to-sky-500` |
| 过渡动画 | `transition transition-all transition-colors transition-transform transition-opacity duration-300 animate-spin animate-ping animate-pulse animate-bounce` |
| 变体 | `hover:bg-blue-600 active:bg-blue-700 focus:border-2 disabled:opacity-40 dark:bg-slate-800 md:flex-row` |

样式在控件绘制和布局时按当前状态（指针悬停、按下、焦点、禁用、深色、
视口宽度）解析，因此无需重建控件树即可切换主题或响应状态。

### Tailwind 布局能力

`Container::layoutStyled()`（`src/Container.cc`）实现了完整的单行/多行 flex
布局、基础 grid 布局与绝对定位：

- **Flex 方向与换行**：`flex-row` / `flex-col` 及 `-reverse` 变体；`flex-wrap`
  会在主轴空间不足时换行，并支持 `flex-wrap-reverse`；`flex-nowrap` 为默认。
- **弹性分配**：`flex-1` / `flex-<n>` / `flex-auto` / `flex-none`，以及独立的
  `grow` / `grow-0` / `grow-<n>`、`shrink` / `shrink-0` / `shrink-<n>`、
  `basis-*`（`auto`、`full`、间距比例、分数 `1/2`、任意 `[50%]`）。正剩余空间
  按 grow 权重分配，负空间按 `shrink × flex-basis` 收缩并受 `min-*` / `max-*`
  约束。默认 `flex-shrink: 1`（与 CSS 一致），固定尺寸子项溢出时也会收缩，
  需要禁止收缩请使用 `shrink-0`。
- **间距与排序**：`gap-*`、`gap-x-*`、`gap-y-*`（支持百分比/分数）；`order-first`、
  `order-last`、`order-none`、`order-<n>`。
- **多行对齐**：`items-*`（交叉轴对齐）、`justify-*`（主轴分布）、`self-*`（单
  项覆盖）、`content-*` / `place-content-*`（多行之间分布与拉伸）。
- **Grid**：`grid-cols-1..32`、`grid-rows-1..32`、`col-span-*` / `row-span-*`
  （含 `full`）、`col-start-*` / `row-start-*`、`justify-items-*` /
  `justify-self-*`、以及 `items-*` / `self-*` 控制单元格内对齐。轨道等分容器
  内容区并支持 `gap-x` / `gap-y`。
- **定位**：`relative` 子项通过 `top/right/bottom/left/inset-*` 相对自身原位置
  偏移；`absolute` 子项脱离文档流，以父容器 padding box 为包含块，支持
  `inset-*`、`inset-x-*`、`inset-y-*`、`top/right/bottom/left-*`（数值、负数、
  `full`、分数、`auto`、`[50%]`）。同时设置左右（或上下）偏移且未指定尺寸时
  自动拉伸填满，`w/h` 显式尺寸优先。
- **尺寸**：`w-*` / `h-*` / `min-*` / `max-*` / `size-*` 支持原有间距比例、`full`、
  `auto`、任意 `[31px]` / `[50%]` 以及分数（如 `w-1/2`、`h-1/3`）。

### P0 补齐能力

以下常用 Tailwind 能力已经接入布局和绘制：

- **Margin / 间距**：`m-auto`、`mx-auto`、`my-auto`、`mt/mr/mb/ml-auto`；
  负 margin `-m-*`、`-mx-*`、`-my-*`、`-mt/mr/mb/ml-*`；`space-x-*`、
  `space-y-*`、`space-x-reverse`、`space-y-reverse`（作用于后续兄弟控件，
  flex 与 grid 均支持）。auto margin 在 flex 主轴/交叉轴、grid 单元格和
  absolute 子项中都会吸收剩余空间（例如 `mx-auto` 居中、`ml-auto` 靠右）。
- **Overflow**：`overflow-hidden`、`overflow-clip`、`overflow-auto`、
  `overflow-scroll`、`overflow-visible`，以及 `overflow-x-*` / `overflow-y-*`；
  `Container::repaint()` 会按轴向裁剪子控件绘制区域。
- **Display**：`hidden` 从布局、绘制和事件分发中跳过；`block` 的容器默认按
  纵向流布局；`inline-block`、`inline` 以块级 flex 子项处理（无完整 CSS inline
  行盒）；`flex`、`inline-flex`、`grid`、`inline-grid` 设置容器布局模式。
- **Sizing**：`w-screen`、`h-screen`、`min-w-screen`、`max-h-screen` 等解析为
  根窗口尺寸；`w-fit`、`h-fit` 使用控件首选尺寸（`Label`、`LabelButton`、
  `RoundLabelButton`、`Image`、`Container` 实现了 `getPreferredSize()`）；
  `max-w-xs/sm/.../7xl`、`max-w-prose`、`max-w-screen-*`、`max-w-fit` 具名尺寸。
- **Typography**：
  - `font-sans` / `font-mono` / `font-serif`：mono 使用 `Hack-Regular`；系统无
    serif 字体时 serif 回退到主题字体；
  - `font-thin`(100) … `font-black`(900)、`font-[550]`；600/700 使用 1px 合成
    加粗，800/900 使用 2px 合成加粗；
  - `italic` / `not-italic`；`uppercase` / `lowercase` / `capitalize` / `normal-case`；
  - `underline` / `overline` / `line-through` / `no-underline`，以及
    `decoration-<color>`、`decoration-0/1/2/4/8`、`underline-offset-*`；
  - `truncate`、`text-ellipsis`、`text-clip`、`whitespace-nowrap`（文本绘制时
    自动测量宽度并加省略号）；
  - `leading-none/tight/snug/normal/relaxed/loose` 与 `leading-<n>`，`Text` 多行
    控件按该行高排版；`text-7xl` / `text-8xl` / `text-9xl`。
- **Borders / Rounded**：`border-t/r/b/l/x/y` 与 `border-t-2`、`border-t-[3px]`、
  `border-x-red-500` 等按边宽度/颜色；容器布局按真实各边边框扣除内容区。
  `rounded-t/r/b/l/tl/tr/br/bl-*` 按角圆角；非对称圆角与按边边框由 `styleBox`
  像素管线绘制。
- **Outline / Ring**：`outline`、`outline-none`、`outline-0/1/2/4/8`、
  `outline-<color>`、`outline-offset-*`、`outline-solid/dashed/dotted/double`；
  `ring`（默认 1px）、`ring-0/1/2/4/8`、`ring-<color>`、`ring-inset`、
  `ring-offset-<width>`、`ring-offset-<color>`。当前 outline 的 dashed/dotted
  样式解析后按实线绘制。
- **Backgrounds**：`bg-none`、`bg-[url('/path')]` 背景图（最近邻采样，支持透明
  混合、圆角/变换裁剪）；`bg-auto/cover/contain`；`bg-center/top/bottom/left/
  right/top-left/...` 位置；`bg-repeat`、`bg-no-repeat`、`bg-repeat-x`、
  `bg-repeat-y`。背景图使用进程内缓存按路径复用。
- **颜色**：新增 `neutral`、`stone` 调色板；支持 `currentColor` / `current`
  （按最终文字颜色解析，无文字色时取主题前景色）以及内置 CSS 变量：
  `bg-(--color-blue-500)`、`bg-[var(--color-blue-500)]`、
  `text-[var(--color-accent)]` 等，支持 `--color-<palette>-<shade>`、
  `--color-white/black` 和 `--color-surface/primary/secondary/accent/on-accent/line`。
- **Transition / Animation**：
  - `transition`、`transition-all`、`transition-colors`、`transition-transform`、
    `transition-opacity`、`transition-none` 与 `duration-<ms>`；
  - `Widget::computedStyle()` 在 hover/active/focus/disabled 等状态切换时记录
    from/target 快照，由定时器推进并按 duration 插值颜色、transform、opacity、
    shadow；
  - `animate-spin`、`animate-ping`、`animate-pulse`、`animate-bounce` 使用
    `Binding::animMs` 时间推进并通过 `Widget::doTimer()` 触发重绘，需要窗口启用
    `setTimer()`；`Style::sample()` 负责计算动画帧。

布局限制（Widget++ 没有 intrinsic content 测量）：

- 未设置宽高、`basis` 或 `flex` 的子项沿用历史行为：在 flex 主轴按权重 1 参与
  剩余空间分配；`flex-none` 且未设置固定尺寸时主轴尺寸为 0，请配合 `w-*` /
  `h-*` 使用。
- `w-fit` / `h-fit` 依赖 `getPreferredSize()`；自定义控件默认返回当前 area，
  可重写该方法提供内容尺寸。
- Grid 支持 `grid-cols-/grid-rows-<n>` 等分轨道，以及 P1 的模板轨道、
  `grid-flow-*`、`auto-cols-/auto-rows-`、`col-end-/row-end-*`；仍未实现
  `auto-fit`/`minmax` 的完整弹性约束与子网格。
- 绝对定位子项以直接父容器作为包含块（不追溯更远的 positioned ancestor）；
  未设置尺寸且无左右/上下约束时使用子项原有尺寸或可用空间填充。
- `inline` / `inline-block` 没有真实 inline formatting context；按块级 flex 子项处理。
- serif 字体在本系统字体集中不存在时回退为主题字体；字重为合成加粗，没有加载
  独立字重字体文件。
- CSS 变量仅支持内置颜色变量，不支持用户自定义 `--*` / `@theme` 配置。
- 过渡只覆盖绘制属性（颜色、transform、opacity、shadow），不包含布局尺寸属性。

### P1 补齐能力

在 P0 基础上进一步对齐 Tailwind 的视觉、Grid、Table 与交互能力：

- **Transforms（3D / origin）**：`scale-x-*` / `scale-y-*`、`rotate-x-*` /
  `rotate-y-*` / `rotate-*`、任意 `scale-[...]`、`translate-x-1/2` /
  `translate-y-full` 等百分比平移、`origin-*` / `origin-[x_y]`（默认中心）、
  `perspective-*`、`perspective-origin-*`、`transform-style-flat/preserve-3d`、
  `backface-hidden/visible`；`styleBox` 按变换原点/透视/轴缩放与 3D 近似渲染，
  `paintCaption` 支持各向异性缩放。
- **Grid P1**：
  - `grid-cols-[...]` / `grid-rows-[...]` 任意模板（`px`、`%`、`fr`、`auto`、
    `minmax()`、`repeat(n, ...)`）；
  - `col-end-*` / `row-end-*` 与 `col-start`/`row-start` 组合确定网格区域；
  - `grid-flow-row/col/dense/row-dense/col-dense`，列优先自动放置；
  - `auto-cols-*` / `auto-rows-*`（px、fr、auto、min-content/max-content 等）；
  - `col-span-full`、列流隐式列增长；auto 轨道按子项 `getPreferredSize()` 估计。
- **Table**：`table` / `inline-table`、`table-row` / `table-row-group` /
  `table-header-group` / `table-footer-group` / `table-cell` / `table-caption`、
  `table-fixed` / `table-auto`、`border-collapse` / `border-separate`、
  `border-spacing-*`、`caption-top` / `caption-bottom`；表格容器计算列宽与行高、
  排列表头/表体/表尾组及 caption。
- **Text shadow / Blend / Masks**：
  - `text-shadow-2xs/xs/sm/md/lg`、`text-shadow-[2px_3px_4px_#ff0000]`、
    `text-shadow-none`；`TextDraw` 以偏移 + 分层近似模糊绘制阴影；
  - `mix-blend-*`（multiply/screen/overlay/darken/lighten/color-dodge/color-burn/
    hard-light/soft-light/difference/exclusion/hue/saturation/color/luminosity）
    与 `bg-blend-*`，按像素 blend 绘制；
  - `mask-[url(...)]` 图片遮罩、`mask-size-*`、`mask-position-*`（含
    `mask-center` 等简写）、`mask-repeat-*`、`mask-alpha/luminance/match`、
    `mask-composite-*`、`mask-clip-*`、`mask-origin-*`、`mask-type-*`、
    `mask-none`。
- **Filters / Backdrop filters**：
  - `blur-*`、`brightness-*`、`contrast-*`、`grayscale`、`sepia`、
    `hue-rotate-*`、`invert`、`saturate-*`、`drop-shadow-*`、`filter-none`；
  - `backdrop-blur-*`、`backdrop-brightness-*`、`backdrop-contrast-*`、
    `backdrop-grayscale`、`backdrop-sepia`、`backdrop-invert`、
    `backdrop-saturate-*`、`backdrop-hue-rotate-*`、`backdrop-opacity-*`、
    `backdrop-filter-none`；
  - 颜色滤镜对文字/装饰与盒体颜色生效；盒体使用临时像素缓冲做可分离盒式模糊，
    drop-shadow 近似为带偏移的投影绘制；backdrop 在绘制内容前处理已绘制背景区域。
- **Interactivity**：
  - `pointer-events-none/auto`：`none` 时鼠标事件穿透（Widget 与 Container 均
    跳过事件分发）；
  - `scroll-smooth/auto`、`scroll-mt/mr/mb/ml/mx/my/m/p-*`、`snap-none/x/y/both`、
    `snap-mandatory/proximity`、`snap-start/end/center/align-none`、
    `snap-normal/always`；`ScrollView::snapScroll()` 在拖动结束时按子项
    `scroll-snap-align`、容器 `scroll-padding-*` 吸附最近位置；
  - `scrollbar-thin/auto`、`scrollbar-gutter-auto/stable/both-edges`、
    `scrollbar-thumb-<color>`、`scrollbar-track-<color>`，`ScrollView` 使用对应
    宽度与颜色绘制滚动条；
  - `cursor-*`、`select-none/text/all/auto`、`resize-none/y/x/both` 解析并存入
    样式（当前 EwokOS X 服务未暴露光标设置接口，光标/选择/缩放样式字段可供
    自定义控件读取）。
- **Variants**：新增 `open`、`closed`、`invalid`、`required`、`read-only`、
  `placeholder(-shown)`、`visited`、`target`、`autofill`、`user-valid`、
  `user-invalid`、`motion-safe`、`motion-reduce`、`print`、`rtl`、`ltr`、
  `forced-colors`、`before`、`after`、`marker`、`selection`、`aria-*` /
  `data-*` 常用与任意属性（`aria-[selected=true]`、`data-[state=open]`）、
  `max-sm/md/lg/xl/2xl` 最大宽度查询，以及 `@sm/@md/...` 容器查询
  （`@container` 标记祖先，`Widget::computedStyle()` 查找最近容器宽度）。
  `Widget` 提供 `styleOpen()` / `styleInvalid()` / `styleRequired()` /
  `styleReadOnly()` / `stylePlaceholderShown()` 等虚钩子；`RootWidget` 新增
  `setStyleReducedMotion()`、`setStyleRtl()`、`setStylePrintMode()`、
  `setStyleForcedColors()` 根开关。
- **新可访问性访问器**：`Container::getChildren()`、`Widget::getArea()` 等供
  自定义滚动/吸附逻辑使用。

P1 已知简化：

- Grid 的 `minmax()` 取最大值作为轨道值；`auto` 轨道按子项首选尺寸估算，不做
  完整的 CSS 最小/最大内容约束求解；
- 表格实现覆盖典型 `table-row`/`table-cell` 结构，不处理 `colspan`/`rowspan`
  与复杂匿名表格盒；
- 滤镜中 `blur` 使用盒式模糊近似高斯，`drop-shadow` 为投影近似；滤镜作用于
  控件自身绘制（含文字），不递归到子控件像素；
- `backdrop-*` 仅处理已绘制像素，不实现真正的分层合成；
- `scroll-smooth` 字段已解析，`ScrollView` 吸附为即时跳转（无缓动动画）；
  `cursor-*`、`resize-*`、`select-*` 仅解析存储，尚未接入 X 服务端行为；
- 容器查询仅基于标记 `@container` 的最近祖先宽度，无 `@container name`、
  样式查询（`@` 容器查询中的范围语法）等完整支持。

### HiDPI 适配

EWUI 与 EWUI Kit 已统一按 HiDPI 逻辑设计尺寸渲染：

- **Style 引擎**：`Style::resolve()` 通过 `Style::setHidpiScale()`（`Widget::computedStyle()`
  自动从 `x_hidpi_ratio()` 刷新）对所有像素长度统一缩放，包括间距/边距、宽高与
  min/max、gap、圆角、边框宽度、outline/ring、阴影、translate/perspective、
  字号/行高、装饰线偏移、文字阴影、滤镜 blur/drop-shadow、网格 auto 轨道 px、
  scroll margin/padding 等；百分比、分数、`full`/`fit`/`screen`、角度、opacity、
  duration 等保持逻辑值不变。缓存随比例切换自动失效。
- **EWUI Kit（59 个组件）**：`KitInternal.h` 新增逻辑坐标绘制层
  （`kitPx()`、`kitLogical()`、`kitLogicalRect()`、`kitFontSize()` 及 graph
  绘制包装函数）。组件内部保持逻辑像素设计常量，`onRepaint` 将控件矩形转为
  逻辑坐标，绘制包装按 `X::hidpiSize()` 放大回设备像素；鼠标事件和命中测试使用
  `kitInsidePos()`/逻辑 `area`；`Kit` 容器布局（Dock/GridLayout/Carousel/
  Resizable）、弹出层（Select/Combobox/DatePicker/CommandPalette/Dialog/Sheet）
  在逻辑与设备坐标之间显式转换。字号仍用高质量矢量渲染，不会先绘制再位图放大。
- **核心控件**：`Checkbox`、`Radio`、`SwitchButton`、`Slider`、`Pagination`、
  `OtpInput`、`Toast`、`Toolbar`、`TitleBar`、`EditLine` 光标、`Scroller`、
  `Scrollable` 拖动步长、`ListBase` 间距、`Tree` 行高/缩进、`Grid` 默认单元、
  `Columns` 标题偏移、`Link` 下划线、`Splitter` 宽度/拖拽步长、`SpriteWin`
  等固定像素常量均通过 `X::hidpiSize()` 缩放；主题字号本身由 xserverd 缩放。
- **滚动/折叠容器**：`AccordionItem::setHeaderHeight()` / `setContentHeight()`、
  `ScrollView::setContentHeight()` 接受逻辑像素并在内部换算；`ScrollView`
  滚动条宽度、内边距、最小滑块高度与滚动步长按 HiDPI 缩放。
- **Markdown**：基准字号通过 `X::hidpiSize()` 换算为设备像素后参与排版与绘制，
  标题、列表、表格、代码块、数学公式等随之缩放。
- **Demo**：窗口尺寸与 `widgetLab` 的 Slider 固定尺寸使用 `X::hidpiSize()`；
  其余布局均由 Tailwind 样式或 EWUI Kit 逻辑尺寸自动适配。

在默认 `x.json`（`"hidpi": 1, "hidpi_scale": 2.0`）下已通过 QEMU 截图验证：
`ewuiKitDemo`（Basics/Forms/Layout/Advanced、Select 弹层、滚动）、
`tailwindDemo`、`widgetLab`（ScrollView 滚动）、`markdownDemo`。

## 测试

主机端样式解析器测试：

```sh
make -C projects/ewuikit/libs/ewuikit ARCH=aarch64 HW=virt test-style
```

输出 `WIDGET_STYLE_OK` 表示解析器检查通过。完整界面行为可通过构建
`tailwindDemo` 并在 QEMU 的 X 桌面中交互验证。

## 对齐 NSH 元素参考的控件

参考 <https://nsh.dev/zh-CN/elements/> 后新增或完善了以下原生控件（头文件位于
`include/ewui/`）：

| 控件 | 说明 | 主要 API |
| --- | --- | --- |
| `Checkbox` | 勾选 / 未勾选 / 半选，支持禁用和标签 | `setChecked()`、`setIndeterminate()`、`setOnChange()` |
| `Radio`、`RadioGroup` | 单选按钮与单分组，支持方向键切换 | `setChecked()`、`RadioGroup::setSelected()`、`setAxis()` |
| `Toggle`、`ToggleGroup` | 开 / 关可按压按钮，支持互斥组 | `setPressed()`、`setExclusive()`、`setOnChange()` |
| `Progress` | 0–100 线性进度条或不确定状态 | `setValue()`、`setIndeterminate()`、`setIndicatorClass()` |
| `Collapsible` | 可展开内容区（header 子控件 + content） | `setOpen()`、`setContent()`、`setOnChange()` |
| `Accordion`、`AccordionItem` | 单项 / 多项手风琴分区 | `setMultiple()`、`setExpanded()`、`setTitle()` |
| `Tabs`、`Tab` | 标签列表，支持选中状态和方向键切换 | `Tabs::setSelected()`、`Tab::setOnPress()` |
| `Avatar`、`AvatarGroup` | 图片 / 首字母头像及带数量限制的头像组 | `setSrc()`、`setName()`、`setLimit()`、`setOverflowText()` |
| `Link` | 可点击文字链接，支持 `href` / `onOpen` | `setHref()`、`setOnOpen()`、`setOnPress()` |
| `Canvas` | 自定义绘制回调画布 | `setPainter()` |
| `NumberInput` | 加减按钮 + 文本输入的数字框 | `setValue()`、`setRange()`、`setOnChange()` |
| `OtpInput` | 固定位数验证码输入框 | `setCount()`、`setValue()`、`setOnChange()` |
| `Pagination` | 上一页 / 页码 / 下一页 | `setPages()`、`setPage()`、`setOnChange()` |
| `Toolbar`、`ToolbarGroup`、`ToolbarSeparator` | 工具栏容器、分组和分隔线 | 容器/分隔控件 |
| `TitleBar` | 应用自绘标题栏（标题 + 副标题） | `setTitle()`、`setSubtitle()` |
| `Toast`、`ToastStack` | 可关闭 / 定时消失的提示栈 | `ToastStack::push()`、`Toast::dismiss()` |

已有控件同步完善：

- `EditLine`：增加 `placeholder`、`readonly`、`masked`、`maxLength`、
  `onChange`、`onSubmit`，点击时获取焦点；`styleType()` 对应参考的 `Input`。
- `Button` / `LabelButton`：增加 `selected`、`busy`、`expanded`、`hasPopup`
  状态及 `selected:` / `aria-expanded:` 样式解析。
- 样式状态扩展：`indeterminate:`、`selected:`、`expanded:` / `aria-expanded:`、
  `pressed:` / `aria-pressed:`、`focus-visible:`、`focus-within:`。
- `Widget` 增加 `computedState()`、`resolveStyle()`、`setVisible()` 与
  `setOnClick()`，新的状态样式按参考的 `AccessibilityState` 语义解析。

EWUI 风格工厂也已补齐：`checkbox()`、`radio()`、`radioGroup()`、`toggle()`、
`toggleGroup()`、`progress()`、`collapsible()`、`accordion()`、
`accordionItem()`、`tabs()`、`tab()`、`avatar()`、`link()`、`numberInput()`、
`otpInput()`、`pagination()`、`toolbar()`、`toolbarGroup()`、
`toolbarSeparator()`、`titleBar()`、`toast()`、`toastStack()`、`canvas()`。

控件总览示例位于 [`projects/ewuikit/apps/ewuikit_demos/widgetGallery`](../apps/ewuikit_demos/widgetGallery) 。

带有控件列表、实时预览、C++ 代码、中文开发教程以及多控件组合工作台案例的
完整示例与教程见 [`projects/ewuikit/apps/ewuikit_demos/widgetLab`](../apps/ewuikit_demos/widgetLab/README.md)
（其中 `Markdown` 页展示 Markdown 控件并附使用说明）。

裁剪扩展：`Container::setClipChildren(bool)` 会在重绘时把子控件绘制裁剪到容器自身矩形，
`Widget` 内部通过 `paintClip`/`hasPaintClip` 沿容器树传递该裁剪；可用来实现滚动视口
（`ScrollView` 已提升为通用控件，见 `include/ewui/ScrollView.h`）。

## Markdown 控件

`Markdown`（`include/ewui/Markdown.h`，实现于 `src/Markdown.cc`）是原生
C++ Markdown 渲染控件，基于 FreeType / graph 与 Tailwind 样式；数学公式由自研
TeX 排版模块 `MarkdownMath`（`src/MarkdownMath.*`）完成，SVG 由
`libsvg`（plutosvg/plutovg）渲染。

支持的语法：

| 类别 | 支持内容 |
| --- | --- |
| 块级 | ATX / setext 标题、段落、引用、有序 / 无序 / 任务（复选框）/ 嵌套列表、围栏与缩进代码块（语言标签）、GFM 表格（表头、对齐、斑马纹）、分隔线 |
| 行内 | `**粗体**`、`*斜体*`、`***粗斜体***`、`~~删除线~~`、`` `行内代码` ``、链接、图片、自动链接、`<br>`、反斜杠转义 |
| 数学 | 行内 `$...$` / `\(...\)`，块级 `$$...$$` / `\[...\]` / ```` ```math ````；分数、根号、上下标、撇号、`\sum`/`\prod`/`\int`/`\lim` 上下限、`\left...\right` 自动缩放括号、矩阵（matrix/pmatrix/bmatrix/Bmatrix/vmatrix）、`\vec`/`\bar`/`\hat`/`\tilde`/`\dot` 等重音、希腊字母与常用运算符 |
| 图片与 SVG | `![alt](path)` 自动加载 PNG/JPEG/GIF/SVG；```` ```svg ```` 围栏块与 `<svg>...</svg>` 原始块直接渲染 SVG 流程图 |
| 滚动 | 鼠标滚轮、拖拽页面、内置滚动条、聚焦后方向键 / 空格 / Home / End |

用法：

```cpp
#include <ewui/Ewui.h>
#include <ewui/Markdown.h>
using namespace Ewok;

Element mdEl = markdown(doc).flex_1().w_full().bg("white").rounded_2xl().p_6();
Markdown* md = mdEl.widgetAs<Markdown>();
md->setBasePath(resDir);        // 相对图片 / SVG 路径的基准目录
md->setFontSize(15);           // 正文字号（默认 15）
md->setTextColor(0xff1e293b);  // 可选；否则取样式 color 或直接用 slate-800
md->setMarkdown(newDoc);       // 重新解析、布局并回到顶部
```

- 正文使用 `system-cn`（覆盖 Latin、中文、希腊字母与常用数学符号），代码使用
  `Hack-Regular`；粗体、斜体由 EWUI 的 `ewui/FontDraw.h`（`FontDraw.cc`，基于
  libfont 公共 API，1px 重绘 + 斜切字形位图）合成，不需要额外字体文件；
- 背景、圆角、内边距与文字颜色可由 `setClass()`/EWUI 的 Tailwind 工具类控制
  （`bg-white p-6 rounded-2xl` 等）；
- 图片路径解析顺序：绝对路径 → `setBasePath()` 目录 → 当前目录 → 应用 `res/`；
- 完整示例见 [`../apps/ewuikit_demos/markdownDemo`](../apps/ewuikit_demos/markdownDemo/README.md)。



## WebView 控件（HTML / CSS / JavaScript / Markdown）

`<ewui/WebView.h>`（已包含在 `<ewui/Ewui.h>` 中，可用 `webview()` 构建器创建）
把 `projects/browser/libs/ewebview` 的嵌入式 Web 引擎封装为标准 EWUI 控件，继承
`Scrollable`，支持鼠标点击、滚轮/拖动滚动、键盘输入、HiDPI 与零拷贝帧 blit。

```cpp
#include <ewui/Ewui.h>
using namespace Ewok;

WebView* web = new WebView();          // dpr<=0 时跟随 X HiDPI 比例
web->onUrlChanged = [](const std::string& url) { ... };
web->onTitleChanged = [](const std::string& title) { ... };
web->onBuildStatus = [](const std::string& text, int progress) { ... };

web->loadUrl("https://example.com/");                    // http/https/file/res/data
web->loadHtml("<html><body><h1>Hello</h1></body></html>"); // 直接 HTML
web->loadMarkdown("# 标题\n\n**粗体** 与 `code`");       // Markdown -> HTML -> ewebview
web->evalJS("document.title = 'changed';");              // C++ 调用页面 JS
web->setJSEnabled(true);
web->setDefaultCSS("res://html/default.css");            // 可覆盖内置 UA 样式
web->setBasePath("/home/root/docs");                     // Markdown 相对资源基路径
win.setTimer(30);                                       // 驱动 onTimer -> ewebview_tick
```

关键实现：

- **复用 ewebview**：链接 `libewebview.a` 等已有库，不改 ewebview 源码；EWUI
  构建规则会自动先构建 `projects/browser/libs/ewebview`。
- **移植原有前端**：在已有 `WidgetWebview` 的基础上移植为 EWUI `WebView`，并新增
  键盘事件转发（`onIM` → `ewebview_post_key`）。
- **内置 UA 样式表**：ewebview/litehtml 默认没有 UA CSS，WebView 内置精简 HTML5
  默认样式（`div/h1-h6/p/table/ul/ol/...` 的 display 与基础排版）并经
  `data:text/css;...` 设置，避免 head/title 文本漏出、表格错位；可用
  `setDefaultCSS()` 替换。
- **Markdown 转换**：`Markdown.cc` 复用既有 CommonMark/GFM 解析器新增
  `markdownToHtml()` 导出器；`loadMarkdown()` 用内置排版 CSS 包装为完整 HTML，
  经 ewebview 的 `data:` URL 加载。支持标题、强调、删除线、行内代码、链接、列表、
  任务列表、表格、代码块、引用、内联 SVG；行内/块级数学公式复用 `MarkdownMath`
  排版引擎光栅化为 2x PNG（`data:image/png;base64`）内嵌显示，失败时回退为样式化
  TeX 源码。
- **图片**：支持内联 `<svg>`、`data:` URI 图片、`res://`/网络资源；ewebview EwokOS
  port 也提供 `file://` 读取。

完整演示见 [`apps/ewuikit_demos/webviewDemo/`](../apps/ewuikit_demos/webviewDemo/README.md)。

## EWUI Kit（同一项目）

59 个 EWUI Kit 组件源码位于 `libs/ewuikit/src/Kit*.cc`，声明在
`libs/ewuikit/include/ewui/Kit.h`（`#include <ewui/Kit.h>`），与核心工具包一起
编译进 `libewuikit.a`：

- 组件参考：[`README.md`](README.md)
- Demo：[`../apps/ewuikit_demos/ewuiKitDemo`](../apps/ewuikit_demos/ewuiKitDemo/README.md)
- Wiki 教程：[中文](../../../docs/wiki/36-ewui-kit.zh.md) / [English](../../../docs/wiki/36-ewui-kit.md)
- 构建：`make -C projects/ewuikit ARCH=aarch64 HW=virt`

应用只需链接 `libewuikit.a`（不链接 `libwidget++`，参考 `apps/demo.mk`）并包含
`<ewui/Ewui.h>`、`<ewui/Kit.h>`、`<ewui/ScrollView.h>`。
