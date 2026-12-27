# gomoku —— 五子棋（Jade & Wood Edition）

使用 EWUI 工具包原生重写的五子棋游戏：15×15 原木棋盘、立体棋子、内置三档 AI，
界面由 `<ewui/Ewui.h>` 构建器 + Tailwind CSS 工具类组装，木纹棋盘是自定义
EWUI 画布，右侧使用 EWUI Kit `Badge` 等组件；棋局引擎沿用经过验证的
`Game.h/.cc`（三档 AI、悔棋、提示、先后手切换、胜负判定）。

## 构建与运行

```sh
make -C porting.qemu/system ARCH=aarch64 x -j8
make -C projects/ewuikit ARCH=aarch64 HW=virt
```

启动 QEMU X 桌面后从 `xapps` 打开 **gomoku**，或在 `xterm` 中运行：

```sh
/apps/gomoku/gomoku
```

## 玩法与功能

- 点击空交叉点落子；黑棋先行。
- **AI DIFFICULTY**：Easy / Medium / Hard 三档难度。
- **PLAY AS**：选择执黑或执白；切换先后手或重开时若已有落子会先进入
  `Restart game?` 确认状态，点击 `Confirm restart` 确认、`Cancel` 取消。
- **Undo**：撤销到自己的回合（无棋可撤时禁用）。
- **Hint / Hide hint**：显示 / 隐藏当前推荐落点（青色靶心标记）。
- **New game**：新开一局（已有落子时同样先确认）。
- 当前落子、最后一手与获胜五连均有高亮标记。

## 界面与实现

- 木纹棋盘：自定义 `BoardView`（`onRepaint` + `BoardView::onMouse`），
  渐变木纹、纹理线、星位、棋盘刻度、立体棋子与高亮都使用
  `gameCommon.h` 中的 `libgraph` + `FontDraw` 辅助绘制。
- 右侧 HUD：EWUI Element 构建器 + Tailwind 类（状态横幅颜色随局面变化、
  选项按钮选中态、禁用态动态切换）；使用 `libewuikit` 的 `Badge` 组件。
- 根控件 `GomokuRoot` 继承 `RootWidget`，在其 `onTimer` 中调度 AI 应手。

## 源码

| 文件 | 说明 |
| --- | --- |
| `gomoku.cc` | EWUI 界面、棋盘绘制、事件与同步逻辑 |
| `Game.h` / `Game.cc` | 五子棋规则与 AI 引擎 |
| `../gameCommon.h` | 游戏共用的文本、渐变圆角、阴影绘制辅助 |
| `res/icon.png` | 应用图标 |

共享绘制辅助与其它示例见 [`projects/ewuikit`](../../README.md)。
