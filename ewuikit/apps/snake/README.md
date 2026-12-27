# snake —— 贪吃蛇（Neon Garden Edition）

把原 txiki.js Canvas 版贪吃蛇重构为原生 EWUI 应用，并对画面做了全面美化：
深翡翠色霓虹棋盘、渐变高光蛇身、表情蛇头、带光晕和叶子的苹果、悬停计分
面板与速度进度条。界面由 `<ewui/Ewui.h>` 构建器 + Tailwind CSS 编写，HUD 使用
EWUI `Progress` 控件与 EWUI Kit `Badge` 组件。

## 构建与运行

```sh
make -C porting.qemu/system ARCH=aarch64 x -j8
make -C projects/ewuikit ARCH=aarch64 HW=virt
```

启动 QEMU X 桌面后从 `xapps` 打开 **snake**，或在 `xterm` 中运行：

```sh
/apps/snake/snake
```

## 操作方式

| 按键 | 功能 |
| --- | --- |
| 方向键 / `W` `A` `S` `D` | 转向；Ready 状态下按任意方向键开始游戏 |
| `P` | 暂停 / 继续 |
| `R` | 重新开始 |
| `Enter` / `Space` | 游戏结束后重新开始并立即出发 |

规则：吃到苹果 +10 分并增长一节；每 50 分提升一级速度；撞墙或撞到自己即结束。
面板记录本局得分、历史最佳与蛇身长度；速度条实时反映当前速度等级。

## 界面与实现

- 棋盘：20×22 网格，自适应单元格尺寸；细网格线 + 交叉点、深色渐变底、
  双层霓虹边框和椭圆光晕苹果。
- 蛇：从尾到头渐变（翡翠绿 → 青绿），每节圆角玻璃质感方块，蛇头高光并用
  两只眼睛指示当前方向；食物光晕带呼吸动画。
- 覆盖层：Ready / Paused / Game Over 状态卡（深绿渐变 + 强调色描边）显示
  提示或得分，并随状态切换 HUD 暂停按钮文字。
- 右侧 HUD：标题渐变卡、得分/最佳/长度卡片、SPEED 进度条（`Progress` +
  `indicatorClass`）、Pause/Restart 按钮、`HOW TO PLAY` 卡片（`Kbd` 键帽
  控件）和 EWUI Kit `Badge` 规则条。
- 交互：`SnakeGameWidget` 自定义绘制与键盘处理，`onSync` 回调同步 HUD；
  启动后通过首帧定时器延迟 `top()` 获取窗口焦点。

## 源码

| 文件 | 说明 |
| --- | --- |
| `snake.cc` | 游戏状态机、绘制、键盘事件与 EWUI 界面 |
| `../gameCommon.h` | 游戏共用的文本、渐变圆角、阴影绘制辅助 |
| `res/icon.png` | 应用图标 |

共享绘制辅助与其它示例见 [`projects/ewuikit`](../../README.md)。
