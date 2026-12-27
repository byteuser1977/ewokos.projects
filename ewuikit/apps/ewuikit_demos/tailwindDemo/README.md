# tailwindDemo —— Tailwind CSS + EWUI 最小示例

演示 Widget++ 的 Tailwind 样式引擎与 EWUI 声明式构建器的最小应用：
计数器按钮、调色板、渐变、阴影、hover / active / disabled 状态以及浅色 / 深色主题切换。
界面完全由 `<ewui/Ewui.h>` 的 Element 构建器与 Tailwind 工具类编写。

## 构建与运行

```sh
# 先构建系统 SDK（如尚未构建）
make -C porting.qemu/system ARCH=aarch64 x -j8

# 构建本 demo（或全部 demo：make -C projects/ewuikit ARCH=aarch64 HW=virt）
make -C projects/ewuikit/apps/ewuikit_demos/tailwindDemo ARCH=aarch64 HW=virt
```

启动 QEMU X 桌面后从 `xapps` 的 **ewuikit_demos** 文件夹打开 **tailwindDemo**，或在 `xterm` 中运行：

```sh
/apps/ewuikit_demos/tailwindDemo/tailwindDemo
```

源码：`tailwindDemo.cc`。样式与构建器 API 说明见
[`projects/ewuikit/docs/ewui-core.md`](../../../docs/ewui-core.md)。
