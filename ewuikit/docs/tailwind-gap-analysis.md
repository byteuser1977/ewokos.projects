# EWUI Tailwind CSS 能力差距分析

对照 Tailwind CSS v4 文档 <https://tailwindcss.com/docs/styling-with-utility-classes>
（及其导航中的 Layout、Flexbox & Grid、Spacing、Sizing、Typography、
Backgrounds、Borders、Effects、Filters、Tables、Transitions & Animation、
Transforms、Interactivity 等分类），检查 `projects/ewuikit/libs/ewuikit`
中的原生样式引擎 `Style.{h,cc}`、布局引擎 `Container.cc` 与绘制代码
`Widget.cc`。

> 范围：本文对比的是 **EWUI 原生控件的 Tailwind 工具类支持**，不包含
> `WebView` 内部 ewebview/litehtml 的 HTML CSS 引擎，也不把 EWUI Kit 的
> 自定义组件（如 `Table`/`DataTable`）等同于 Tailwind CSS 表格工具类。

图例：

- ✅ 已实现并接入渲染/布局
- ⚠️ 部分实现，或仅解析但语义有限
- ❌ 未实现

## 1. Layout

| 能力 | 状态 | 说明 |
| --- | --- | --- |
| `relative` / `absolute` / `static` | ✅ | 绝对定位包含块为直接父容器 padding box |
| `inset-*` / `inset-x/y-*` / `top/right/bottom/left-*` | ✅ ⚠️ | 支持像素、负数 px、`full`、分数、百分比；缺少负百分比和逻辑方向 `start-*`/`end-*` |
| `overflow-hidden/visible` | ⚠️ | 仅解析字段，未实际裁剪；无 `overflow-auto/scroll/clip` 与 x/y 轴 |
| `flex` / `grid` / `inline-flex` | ⚠️ | 布局 core 支持；inline formatting context 不支持 |
| `display` 系列 | ❌ | 缺 `block`、`inline`、`inline-block`、`hidden`、`table*`、`contents` 等 |
| `position: fixed/sticky` | ❌ | 未实现 |
| `z-index` | ❌ | 无绘制层级排序 |
| `visibility` | ❌ | 无 `visible/invisible/collapse` |
| `float` / `clear` | ❌ | 未实现 |
| `isolation` | ❌ | 未实现 |
| `aspect-ratio` | ❌ | 未实现 |
| `columns-*`（CSS 多列） | ❌ | 现有 `Style::columns` 是 grid 列数 |
| `break-after/before/inside` | ❌ | 未实现 |
| `box-decoration-break` | ❌ | 未实现 |
| `box-sizing` | ⚠️ | 布局固定 border-box 语义，未解析工具类 |
| `object-fit` / `object-position` | ❌ | Image 控件无 Tailwind 类 |
| `overscroll-behavior` | ❌ | 未实现 |

## 2. Flexbox & Grid

已实现：

- ✅ `flex-basis`、`flex-direction`（含 reverse）、`flex-wrap`（含 wrap-reverse）
- ✅ `flex` / `flex-grow` / `flex-shrink` / `order`
- ✅ `gap` / `gap-x` / `gap-y`
- ✅ `justify-content` / `justify-items` / `justify-self`
- ✅ `align-content` / `align-items` / `align-self`
- ✅ `place-content` / `place-items` / `place-self`（部分 stretch 语义）
- ✅ `grid-cols-1..32` / `grid-rows-1..32`
- ✅ `col-span-*` / `row-span-*`（含 `full`）
- ✅ `col-start-*` / `row-start-*`

未对齐/受限：

- ❌ `grid-template-columns` 任意模板（`[...]`、`repeat()`、`minmax()`、`subgrid`）
- ❌ `grid-column` / `grid-row` 的 `col-end-*`、`row-end-*`、负数线、任意值
- ❌ `grid-auto-flow`、`grid-auto-columns`、`grid-auto-rows`
- ❌ `items-baseline`、`self-baseline`、`content-baseline`
- ❌ `justify-normal` 完整语义
- ⚠️ 无 intrinsic content 测量：未设置尺寸的控件不按内容宽度计算
- ⚠️ Grid 为等分轨道简化模型

## 3. Spacing

已支持：

- ✅ `p-*` / `px/py/pt/pr/pb/pl-*`
- ✅ `m-*` / `mx/my/mt/mr/mb/ml-*`
- ✅ `gap-*` / `gap-x-*` / `gap-y-*`
- ✅ 数值 scale 与 `[Npx]` 任意值

缺失：

- ❌ `m-auto` / `mx-auto` / `my-auto` / `mt-auto` 等 auto margin
- ❌ 负 margin（`-m-*`、`-mx-*`、`-mt-*` 等）
- ❌ `space-x-*` / `space-y-*` / `space-*-reverse`
- ❌ 逻辑方向 `ps/pe/ms/me-*`
- ❌ padding/margin 的任意百分比 `p-[10%]`

## 4. Sizing

已支持：

- ✅ `w/h/min-w/min-h/max-w/max-h-*`
- ✅ 数值 scale、`full`、`auto`、分数（`w-1/2`）、`[31px]`、`[50%]`
- ✅ `size-*`

缺失：

- ❌ `w-screen` / `h-screen`
- ❌ viewport 单位：`w-dvw`、`h-svh`、`h-lvh` 等
- ❌ `w-fit` / `w-min` / `w-max` / `h-fit` 等内容关键字
- ❌ 具名 `max-w-*`：`max-w-xs/sm/md/lg/xl/2xl/3xl/prose/screen-*`
- ❌ logical sizing：`inline-size-*`、`block-size-*` 及其 min/max

## 5. Typography

已支持：

- ✅ `text-xs` … `text-6xl`、`text-[Npx]`
- ✅ `font-normal/medium/semibold/bold/extrabold`（折叠为正常/粗体两档）
- ✅ `text-left/center/right`
- ✅ 文字颜色（palette、hex/rgba、`/透明度`）
- ⚠️ `leading-*` 仅解析到字段，渲染未使用

缺失：

- ❌ `text-7xl/8xl/9xl`
- ❌ `font-family`：`font-sans/serif/mono`
- ❌ 完整 font-weight 刻度（thin/extralight/light/medium/semibold/extrabold/black、`font-[500]`）
- ❌ `font-style`：`italic` / `not-italic`
- ❌ `font-smoothing`、`font-stretch`、`font-variant-numeric`、`font-feature-settings`
- ❌ `letter-spacing`（`tracking-*`）
- ❌ `line-height` 具名值：`leading-none/tight/snug/relaxed/loose`、`text-sm/6`
- ❌ `line-clamp-*`
- ❌ `list-style-image/position/type`
- ❌ `text-decoration-*`（line/color/style/thickness/underline-offset）
- ❌ `text-transform`：uppercase/lowercase/capitalize
- ❌ `text-overflow`、`truncate`
- ❌ `text-wrap`、`text-indent`、`tab-size`、`vertical-align`
- ❌ `white-space`、`word-break`、`overflow-wrap`、`hyphens`
- ❌ `content-*`
- ❌ `text-shadow`（v4）
- ❌ `text-justify/start/end`
- ❌ `text-current`、`text-inherit`、CSS 变量、`oklch()`/`hsl()` 等

## 6. Backgrounds

已支持：

- ✅ `bg-*` 颜色（20 套 palette + hex/rgba + `/透明度`）
- ✅ `bg-gradient-to-*` / `bg-linear-to-*` / `bg-linear-45` / `bg-radial` / `bg-conic`
- ✅ `from-*` / `via-*` / `to-*` 颜色与 `to-N%` 停靠点

缺失：

- ❌ 调色板 `neutral`、`stone`
- ❌ `bg-none`、`bg-[url(...)]` 背景图
- ❌ `bg-cover` / `bg-contain` / `bg-auto` / 任意 background-size
- ❌ `bg-position`（`bg-center`、`bg-top` 等）
- ❌ `bg-repeat` / `bg-no-repeat` / `bg-repeat-x/y`
- ❌ `bg-fixed/local/scroll`
- ❌ `bg-clip-border/padding/content/text`
- ❌ `bg-origin-*`
- ❌ `background-blend-mode`
- ⚠️ 渐变角度仅预设方向及 `linear-45`，无任意角度/插值色彩空间
- ⚠️ 无 `bg-clip-text` 文字渐变

## 7. Borders

已支持：

- ✅ `border` / `border-0/1/2/4/8` / `[Npx]`
- ✅ `border-<color>`（含 `/透明度`）
- ✅ 统一 `rounded-*` 圆角（none/sm/md/lg/xl/2xl/3xl/full、`[Npx]`）
- ✅ `shadow-*` box-shadow 基础、颜色、部分 inset-shadow
- ❌ 按边 border：`border-t/r/b/l/x/y-*`（宽度/颜色）
- ❌ 按角 rounded：`rounded-t/r/b/l/tl/tr/bl/br-*`
- ❌ border-style：`border-solid/dashed/dotted/double/none`
- ❌ outline 全系列：`outline-width/color/style/offset`、`outline-none`
- ❌ ring 全系列：`ring-*`、`ring-inset`、`ring-offset-*`
- ❌ `divide-*`
- ❌ `shadow-2xs/xs` 等新尺寸

## 8. Effects

已支持：

- ✅ `opacity-0..100`
- ✅ 基础 box-shadow（部分 inset）
- ✅ 背景渐变

缺失：

- ❌ `text-shadow-*`
- ❌ `mix-blend-mode`
- ❌ `background-blend-mode`
- ❌ `mask-*` 全家族
- ❌ `opacity-[.35]` 小数任意值
- ⚠️ 无隔离/合成层支持

## 9. Filters

全部缺失 ❌：

- `filter` / `filter-none`
- `blur-*`、`brightness-*`、`contrast-*`、`drop-shadow-*`、`grayscale-*`、`hue-rotate-*`、`invert-*`、`saturate-*`、`sepia-*`
- `backdrop-filter` 及其全部分支

## 10. Tables

Tailwind 表格样式工具全部缺失 ❌：

- `border-collapse` / `border-separate`
- `border-spacing-*`
- `table-auto` / `table-fixed`
- `caption-top` / `caption-bottom`
- CSS table display 系列

EWUI Kit 的 `Table` / `DataTable` 是 C++ 控件绘制，不是 Tailwind CSS 表格工具类。

## 11. Transitions & Animation

样式解析层只有：

- `animate-spin/ping/pulse/bounce/none`
- `transition` / `transition-all` / `transition-colors` / `transition-transform` / `transition-opacity` / `transition-none`
- `duration-<n>`

实际运行状态：

- ⚠️ `Widget::paintStyle()`/`paintCaption()` 调用 `Style::sample(0, ...)`，没有时间推进与定时重绘
- ⚠️ `Style::mix()` 未被使用，无状态切换颜色插值
- ❌ `transition-behavior`、`duration-[...]`、`ease-*`、`delay-*`
- ❌ 更多 transition-property（shadow、height 等）
- ❌ animation-delay、direction、fill-mode、iteration-count、play-state、keyframes、任意动画

## 12. Transforms

已支持：

- ✅ `rotate-<deg>` / `-rotate-*`
- ✅ `scale-<n>` / `scale-[1.5]`
- ✅ `translate-x/y-<n>`（数值 px 与负值）
- ✅ `skew-x/y-<n>`
- ⚠️ 文字仅应用 scale/translate，未应用 rotate/skew

缺失：

- ❌ 百分比/full 平移：`-translate-x-1/2`、`translate-y-full`
- ❌ `translate-z-*`、综合 `translate`
- ❌ `scale-x/y-*`、`rotate-x/y/z-*`
- ❌ 任意角度 `rotate-[45deg]`、任意 skew
- ❌ `transform-none` / `transform-gpu/cpu`
- ❌ `transform-origin-*`、`transform-style-*`
- ❌ `perspective-*`、`perspective-origin-*`
- ❌ `backface-visibility-*`、`zoom-*`

## 13. Interactivity

全部缺失 ❌：

- `accent-*`、`appearance-*`、`caret-*`、`color-scheme-*`
- `cursor-*`、`field-sizing-*`
- `pointer-events-*`、`resize-*`
- `scroll-behavior-*`、`scrollbar-color/width/gutter`
- `scroll-margin-*`、`scroll-padding-*`
- `scroll-snap-align/stop/type`
- `touch-action-*`、`user-select-*`、`will-change-*`

## 横切差距

### 颜色

- 缺少 `neutral`、`stone` 调色板
- 不支持 `currentColor`、`inherit`
- 不支持 `hsl()`/`oklch()`/`color-mix()` 等现代颜色语法
- 不支持 Tailwind v4 `--color-*` 主题变量、`@theme`、`@utility` 等配置体系

### 变体

已支持：`dark`、`hover`、`active`、`focus`、`focus-visible`、`focus-within`、
`disabled`、`first`、`last`、`odd`、`even`、`group-hover/active/focus`、
`peer-hover/active/focus/disabled`、`checked`、`peer-checked`、`indeterminate`、
`selected`、`expanded/aria-expanded`、`pressed/aria-pressed`、`only`。

缺失：`visited`、`target`、`open`、`placeholder`、`file`、`invalid`、`required`、
`before/after`、`first-line/letter`、`marker`、`selection`、`backdrop`、
`aria-*` 任意值、`data-*`、`supports-*`、`has-*`、`not-*`、`motion-safe/reduce`、
`print`、`forced-colors`、`rtl/ltr`、`max-*`/任意断点、容器查询等。

### 任意值与语法

支持有限的 `[Npx]`、`[N%]`、`[#hex]`、`[rgba(...)]`、特定 shadow 语法；
不支持任意 CSS 属性、`calc()`/`var()`/`clamp()`、任意单位、
Tailwind v4 `@theme`/`@apply` 等指令。

## P0 实施清单

首批可落地的常用能力：

1. `m-auto` / `mx-auto` 等 auto margin，以及负 margin
2. `overflow-*` 实际裁剪（含 x/y 轴）
3. `hidden` / `block` / `inline-block` 等 display 基础
4. `space-x-*` / `space-y-*`
5. `w-screen` / `h-screen` / `w-fit` 及常用 `max-w-*` 具名尺寸
6. `font-family`、完整字重、italic、text-transform、text-decoration、truncate、line-height
7. `outline-*` / `ring-*` 焦点样式
8. 按边 border、按角 rounded
9. `bg-size` / `bg-position` / `bg-repeat` / `bg-image`
10. 补齐 `neutral` / `stone` 调色板，支持 `currentColor` 与内置 CSS 颜色变量
11. `transition` + `duration` 真正驱动定时重绘与状态插值
12. `animate-*` 时间推进动画


## P0 实现记录（2026-12-26）

以下 P0 项已在 `libs/ewuikit` 落地（详见 `docs/ewui-core.md` 的
「P0 补齐能力」章节）：

- [x] auto margin（`m-auto` / `mx-auto` 等）与负 margin
- [x] `overflow-*` 实际裁剪（含 x/y 轴）
- [x] `hidden` / `block` / `inline-block` / `inline` / `flex` / `grid` 等 display 基础
- [x] `space-x-*` / `space-y-*` / reverse
- [x] `w-screen` / `h-screen` / `w-fit` / `h-fit` 与具名 `max-w-*`
- [x] `font-family`、完整字重、italic、text-transform、text-decoration、
      truncate/ellipsis、leading 行高
- [x] `outline-*` / `ring-*` 焦点样式
- [x] 按边 border、按角 rounded
- [x] `bg-size` / `bg-position` / `bg-repeat` / `bg-image`
- [x] `neutral` / `stone` 调色板，`currentColor` 与内置 CSS 颜色变量
- [x] `transition` + `duration` 状态插值（定时器驱动重绘）
- [x] `animate-*` 时间推进（`Widget::doTimer()` + `Binding::animMs`）

同时遗留的已知简化：

- serif 字体回退主题字体；字重为合成加粗；
- `inline` / `inline-block` 无真实 inline 行盒布局；
- outline 的 dashed/dotted/double 样式解析后按实线绘制；
- CSS 变量只支持内置 `--color-*`；
- 过渡/动画仅作用于绘制属性，不驱动布局尺寸变化；
- 容器查询、Filters、Masks、完整 Grid 模板、Interactivity 等 P1/P2 项仍未实现。


## P1 实现记录（2026-12-26）

P1 项已全部在 `libs/ewuikit` 落地（详见 `docs/ewui-core.md` 的「P1 补齐能力」章节）：

- [x] Transforms：`scale-x/y`、`rotate-x/y`、百分比平移、`origin-*`、
      `perspective-*`、`transform-style-*`、`backface-*`
- [x] Grid：任意模板 `grid-cols-[...]`/`grid-rows-[...]`（px/%/fr/auto/minmax/repeat）、
      `col-end`/`row-end`、`grid-flow-row/col/dense`、`auto-cols/auto-rows`
- [x] Tables：`table`/`inline-table`、行/单元格/行列组/caption 布局、
      `table-fixed/auto`、`border-collapse/separate`、`border-spacing-*`
- [x] Text shadow、`mix-blend-*` / `bg-blend-*`、图片 Masks（size/position/repeat/
      composite/clip/origin/type）
- [x] Filters / backdrop-filter：blur/brightness/contrast/grayscale/sepia/
      hue-rotate/invert/saturate/drop-shadow/backdrop-opacity
- [x] Interactivity：`pointer-events-none/auto` 实际穿透、`ScrollView` 的
      `snap-*`/`scroll-padding`/`scrollbar-thin`/`scrollbar-thumb/track`；
      `cursor-*`/`resize-*`/`select-*`/`scroll-smooth` 解析存储
- [x] Variants：`open/closed/invalid/required/read-only/placeholder-shown/
      visited/target/autofill/user-valid/user-invalid/motion-safe/motion-reduce/
      print/rtl/ltr/forced-colors/before/after/marker/selection`、aria/data
      常用与任意属性、`max-*` 最大宽度、`@sm/md/...` 容器查询
- [x] Parser/渲染主机测试 `WIDGET_STYLE_OK`，QEMU 探针视觉验证
      （grid 模板 / 列流 / table / text-shadow / filter / mask / blend）

P1 实施后的主要限制记录在 `docs/ewui-core.md` 的「P1 已知简化」中。
