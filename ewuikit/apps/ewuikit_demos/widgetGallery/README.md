# widgetGallery —— 控件总览

Widget++ 基础控件总览示例：以简单页面展示常用控件的外观与基本用法，
是快速浏览 Widget++ 控件集合的入口。

## 构建与运行

```sh
# 先构建系统 SDK（如尚未构建）
make -C porting.qemu/system ARCH=aarch64 x -j8

# 构建本 demo（或全部 demo：make -C projects/ewuikit ARCH=aarch64 HW=virt）
make -C projects/ewuikit/apps/ewuikit_demos/widgetGallery ARCH=aarch64 HW=virt
```

启动 QEMU X 桌面后从 `xapps` 的 **ewuikit_demos** 文件夹打开 **widgetGallery**，或在 `xterm` 中运行：

```sh
/apps/ewuikit_demos/widgetGallery/widgetGallery
```

需要逐个控件的交互式预览、代码示例与属性/样式/事件/组合说明时，请使用
[`../widgetLab`](../widgetLab/README.md)；完整组件说明见
[`projects/ewuikit/docs/ewui-core.md`](../../../docs/ewui-core.md)。
