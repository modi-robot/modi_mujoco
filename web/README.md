# CoArm7 双臂仿真实验室

这是一个**本地手动操作**的 MuJoCo 网页。成品只有一个 `index.html`，双击即可运行。无需 ROS、Python、Node.js、显卡驱动工具包或网络连接。请使用支持 WebGL 2、WebAssembly、import maps 和 DecompressionStream 的新版浏览器，并启用硬件加速。

网页包含本仓库的双臂模型和两个 4C2 夹爪。控制和物理计算都在浏览器内进行。网页没有加载策略或训练数据，不会向真机、ROS 或远程服务发送任何指令。三项功能用于交互和物理验证，不能用来报告策略成功率。

## 第一次上手

在顶部切换场景。右侧点击左臂或右臂，拖动关节滑块，观察实测角度如何跟随目标。L 和 R 以机器人的左右为准。面向机器人观察时，机器人的左手在画面右边。

| 场景 | 怎样操作 | 怎样判定 |
|---|---|---|
| 双臂控制 | 独立控制两臂的 J1–J7 和夹爪。拖动视角检查双臂和支架 | 自由操作，无评分 |
| 双臂到达 Reach | 尝试把左臂 J1 调到约 18°，右臂 J1 调到约 −22°。观察两个目标球和距离 | 两个夹爪工具中心点（TCP）到对应目标的距离同时小于 25 mm，保持 0.5 仿真秒 |
| 方块提起 Cube Lift | 点击「方块特写」。方块起始就放在左爪两指间的支架上。闭合左爪，等实测行程稳定，再缓慢把左臂 J1 调到约 −12° | 同一只夹爪的两指都接触方块，且方块中心比初始位置高至少 80 mm，保持 0.5 仿真秒 |

方块边长 40 mm，质量 35 g，具有自由关节。抬起和掉落由 MuJoCo 接触、摩擦和重力产生。夹爪百分比指主关节在角度范围内的相对行程。夹住方块时，闭合目标可以是 100%，实测只有约 42%。「已达标」记录本轮是否曾满足条件，松开后保留标记，复位清除。

| 操作 | 鼠标、触屏或键盘 |
|---|---|
| 相机 | 左键旋转、右键平移、滚轮缩放。触屏单指旋转，双指缩放和平移。V 恢复全景 |
| 选臂和关节 | L 或 R 选臂，数字 1–7 选关节 |
| 微调 | 左右方向键每次调整 1°，按住 Shift 调整 0.1°。若焦点在夹爪滑块，方向键只调夹爪 |
| 夹爪 | G 切换张开与闭合，或拖动夹爪滑块 |
| 暂停与复位 | 空格暂停或恢复，Home 复位当前场景。暂停时可修改目标，恢复后执行。切换场景会复位并继续仿真 |

## 构建单文件

以下命令在仓库根目录执行。**只有打包者需要 Python 3.10 或更新版本**，仅使用标准库。本目录的 `index.html` 是模板，直接打开请使用构建生成的 `dist/index.html`。

```bash
python3 web/build.py --cache web/.cache --out web/dist
```

首次构建下载固定版本的 MuJoCo、Three.js 及许可文本，逐项校验 SHA-256。缓存可复制到离线构建机。后续运行下面的命令，缺少文件或哈希不符时会报错。

```bash
python3 web/build.py --cache web/.cache --offline --out web/dist
```

分发时仅需复制 `web/dist/index.html`。它可作为普通静态文件托管，不依赖 CDN、额外的 WASM 文件或跨源隔离响应头。双击方式在 Chromium 141 上验证过。若托管环境禁用内嵌脚本、data 模块或 WASM，请改用本地文件打开。不要直接托管含测试和缓存的源码目录。

## 文件和物理实现

- [build.py](build.py) 读取 [robot.xml](../assets/robot.xml)、3 个组件及其引用的 45 个原始网格，将压缩资产、WASM、模块和声明内嵌到单文件。几何或惯量修改后请重新构建。
- [physics.js](physics.js) 在 MuJoCo 虚拟文件系统中加载模型。增加地面、底座及方块场景夹具。保留原始关节限位、重力、碰撞排除、驱动和夹爪耦合。按名验证 16 路驱动，逐步更新 `ctrl`，每个物理步调用 `mj_step`。26 个机器人关节中有 10 个为夹爪从动关节。方块场景额外加入一个自由关节。
- [view.js](view.js) 使用 Three.js 显示编译后网格、关节盖的原始 UV 分区和物理引擎返回的几何位姿。地面网格、目标球、虚线和文字用于显示。
- [app.js](app.js) 处理键盘、触屏、鼠标与反馈。物理步长取自模型，当前为 1 ms。单次绘帧最多追赶 80 ms，隐藏页面时暂停推进，慢机器上仿真时钟会落后于墙钟。
- [index.html](index.html) 和 [style.css](style.css) 提供中文操作台、帮助和开源声明。

## 浏览器回归

测试使用 Node.js 和 Playwright，仅测试机需要安装。运行前先构建 HTML。可以在独立测试目录安装工具，且不改动仓库的依赖。

```bash
repo="$PWD"
mkdir -p web/test-results
cd web/test-results
npm install --no-save --package-lock=false playwright@1.62.1
npx playwright install chromium
node "$repo/web/test.mjs" "$repo/web/dist/index.html" screenshots
```

`CHROME` 可指定本机 Chromium 可执行文件。设置 `VIDEO=1` 可录制桌面回归流程，默认不录制并额外检查窄屏。测试以离线浏览器打开文件，检查无 HTTP 请求、无 JavaScript 错误，验证暂停、复位、切臂、键盘、夹爪、镜头、目标距离、双指接触提起以及松开后掉落。测试只发出界面操作，不写入物理状态。

## 依赖和声明

本项目采用 [Apache-2.0](../LICENSE)，保留[模型来源声明](../NOTICE)。MuJoCo WASM 使用 [@mujoco/mujoco 4.1.0](https://www.npmjs.com/package/@mujoco/mujoco/v/4.1.0)，Three.js 使用 [0.187.0](https://www.npmjs.com/package/three/v/0.187.0)，分别为 Apache-2.0 与 MIT 许可。为在单文件内解析 Three.js，将模块中的相对导入路径替换为 import map 的模块名。打包器还从同版本 MuJoCo Core wheel 中仅提取第三方声明文本，不执行或分发 wheel 中的二进制代码。页面右上角「许可」包含全文。浏览器使用 MuJoCo 4.1.0，桌面仿真的版本可能不同，不能假定接触数值逐步完全一致。
