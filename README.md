# ModelToolbox — 本地模型结构差异分析工作台

本地优先的研发工具：像 Beyond Compare 一样对比 ONNX 模型计算图，保留 Netron 式算子级查看，并把逐层 profile 数据映射为热力图。**无遥测、无上传、离线可用。**

![mode](docs/screenshot-none.png) <!-- 占位：截图见 docs/acceptance_report.md -->

## 功能

- **单模型浏览**：基于 Netron 的算子级计算图查看（缩放/平移/自适应）、模型元信息与解析告警、`⌘/Ctrl+K` 搜索定位、右键画布菜单。
- **双模型对比**：双 Netron 并排视图、多阶段可解释匹配（锚点+拓扑传播，名称只是证据之一）、差异分类（新增/删除/算子/属性/shape/dtype/参数/连接变化）、匹配歧义显式标注、Diff 模式总开关、一致部分透明度可调滑杆、差异导航与字段级变更/匹配依据详情、点击跟随对侧。
- **公共子图折叠/高亮**：基于 `/api/fold` 与高置信度连通分组，在差异摘要抽屉内支持一键高亮边界并淡出折叠组（可逆恢复）。
- **热力图与 Profile 追溯**：标准 JSON/CSV profile 导入（支持 Browse 与 Compare 双侧共享色阶），节点耗时/占比着色；**与 Diff 图层独立开关且双通道共存**（填充=热力，边框/虚线=差异类型）；提供热点算子排行、A/B 配对耗时 Delta 对照及未映射/歧义/融合记录完整追溯面板。
- **PyTorch 层级与 FX 算子图**：子进程隔离加载本地 `nn.Module` 层级，支持 leaf 规则与「模块概览 / FX 算子图详细」切换，FX trace 失败时可读降级回模块树。
- **导出**：diff → JSON/CSV/Markdown/HTML；profile → JSON/CSV/Markdown/HTML（支持单模型及对比模式 A/B）。

## Netron viewer 依赖说明

模型图查看器基于 [Netron](https://github.com/lutzroeder/netron)（MIT License，
Copyright (c) Lutz Roeder）。viewer 前端**不在本仓库中存储**，而是作为 pip 依赖
`netron>=9.3.5,<10` 安装，由 `modeltoolbox/netron_assets.py` 在运行时从
site-packages 读取并提供服务。`backend/modeltoolbox/frontend/netron.patch`
以补丁形式移除 Google Analytics 遥测、ipinfo.io 查询和 cookie 弹窗，保证
**零外发流量**；补丁使用严格上下文匹配，若与已安装版本不匹配会在启动时报错而不是静默失效。

## 安装与启动

### 方式一：从 PyPI 安装（推荐）

```bash
pip install modeltoolbox
modeltoolbox --port 8765          # 启动本地服务
# 浏览器打开 http://127.0.0.1:8765
```

可选 extras：

```bash
pip install "modeltoolbox[torch]"   # 启用 PyTorch 模块层级浏览
```

### 方式二：从源码开发

```bash
git clone https://github.com/Henry-GongZY/ModelToolbox && cd ModelToolbox
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"                # 核心依赖 + pytest
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu  # 可选
.venv/bin/python scripts/make_fixtures.py        # 生成合成示例 fixtures
.venv/bin/python -m modeltoolbox.server --port 8765
```

> 首次启动无需任何文件：欢迎页直接把 `.onnx` 拖进窗口即可；示例 fixtures
> 由 `scripts/make_fixtures.py` / `scripts/make_unet_fixtures.py` 可复现生成。

服务只绑定 `127.0.0.1`。模型/profile 通过**本地路径**或文件选择上传，不会离开本机。

## 运行测试

```bash
.venv/bin/python -m pytest tests/ -v      # 全量 pytest（核心引擎 + API 集成 + 回归测试）
.venv/bin/python scripts/stress_test.py   # 1k/5k 压测（结果写 docs/stress_results.json）
```

## 快速上手路径示例

- 单模型：`fixtures/linear.onnx`
- 对比（算子替换）：A=`fixtures/linear.onnx`，B=`fixtures/op_replaced.onnx`
- 对比（全部改名，拓扑一致）：B=`fixtures/renamed_linear.onnx`
- 对比（匹配歧义）：B=`fixtures/ambiguous_diamond.onnx`（对称分支，显示 `?` 歧义标记）
- Profile：`fixtures/profile_linear.json` 或 `.csv`

## 目录结构

```
backend/modeltoolbox/           # Python 后端（IR/导入/匹配/diff/折叠/profile/导出/Netron 资源与补丁/服务）
backend/modeltoolbox/frontend/  # 随包分发的零构建 vanilla JS 前端（app.js / mtbx-bridge.js / netron.patch）
tests/                          # pytest（单元 + 集成 + API + 回归）
scripts/                        # fixture 生成、压测
docs/                           # PRD/架构/路线图/进度/验收报告/profile 格式说明
fixtures/                       # 合成 ONNX 与 profile 样例
```

## 安全边界

- PyTorch 源码 = 可执行代码：仅在**子进程**中加载（硬超时 + 进程组 kill），**不是沙箱**，只导入你信任的本地项目。
- 大型 initializer 只传元信息，权重数据不进入 IR/前端。
- 不上传任何文件；无网络依赖（除安装依赖时）。

## 已知限制

见 `docs/acceptance_report.md`（真实测试结果与未完成项）。
