# tetris —— 俄罗斯方块（Neon Edition）

在 EWUI 工具包上重新实现的俄罗斯方块，并升级为霓虹视觉风格：深蓝渐变棋盘、
带渐变高光/描边/投影的圆角发光方块、幽灵落点提示、HOLD / NEXT 预览、玻璃质感
侧栏与键帽操作提示。界面由 `<ewui/Ewui.h>` 构建器 + Tailwind CSS 编写，
使用 EWUI Kit `Kbd` 控件展示按键，主棋盘和预览块为自定义 EWUI 画布。

## 构建与运行

```sh
make -C porting.qemu/system ARCH=aarch64 x -j8
make -C projects/ewuikit ARCH=aarch64 HW=virt
```

启动 QEMU X 桌面后从 `xapps` 打开 **tetris**，或在 `xterm` 中运行：

```sh
/apps/tetris/tetris
```

## 游戏规则

10×20 经典棋盘，7 种方块（I/O/T/S/Z/J/L），7-bag 随机，3 个 NEXT 预览，
HOLD 暂存，幽灵落点，简易墙踢，锁定延迟，软/硬降加分，消行计分与随等级
提升的下落速度。一次消 1/2/3/4 行分别得 `100/300/500/800 × 等级` 分。

## 操作方式

| 按键 | 功能 |
| --- | --- |
| `Left` / `Right` | 左右移动 |
| `Up` / `X` | 顺时针旋转 |
| `Z` | 逆时针旋转 |
| `Down` | 软降（每格 +1 分） |
| `Space` | 硬降（每格 +2 分） |
| `C` | HOLD 暂存 / 交换 |
| `P` | 暂停 / 继续（也可点击 Pause 按钮） |
| `R` | 重新开始（也可点击 Restart 按钮；Game Over 时 `Enter` / `Space` / `R` 均可重开） |

## 界面与实现

- 棋盘绘制：`TetrisGameWidget` 负责规则、渲染与键盘输入；背景、网格、方块、
  幽灵块及暂停/结束遮罩全部在自定义画布中绘制。每个方块使用垂直渐变、
  顶部高光条、亮点、深色描边与柔和投影，活动块额外带外发光描边。
- 预览：`PiecePreview` 复用同一套方块绘制逻辑，在 HOLD / NEXT 卡片中按形状
  包围盒居中显示。
- 右侧 HUD：渐变标题卡、SCORE / LINES / LEVEL 卡片、HOLD 卡片、NEXT 三格
  预览、Pause / Restart 按钮、`CONTROLS` 卡片（EWUI Kit `Kbd` 键帽 + 说明）。
- 状态同步：`onSync` 回调在每次移动/旋转/锁定/暂停/结束时更新 HUD 标签与
  预览，避免无谓重绘。
- 视觉尺寸与布局完全用 Tailwind 工具类表达（`w-[270px]`、`h-[156px]`、
  `gap-3`、`rounded-2xl`、`bg-gradient-to-r` 等）。

## 源码

| 文件 | 说明 |
| --- | --- |
| `tetris.cc` | 游戏逻辑、绘制与 EWUI 界面 |
| `../gameCommon.h` | 游戏共用的文本、渐变圆角、阴影绘制辅助 |
| `res/icon.png` | 应用图标 |

共享绘制辅助与其它示例见 [`projects/ewuikit`](../../README.md)。
