# 学生学业成绩预测与预警系统

一个**前后端分离**的完整系统：Vue 3 + Element Plus 前端 → FastAPI 后端 → SQLite 数据库 → LSTM / XGBoost 模型。
基于 **OULAD（Open University Learning Analytics Dataset）** 学习行为点击流，用学生的**周级多变量时间序列**
提前预测「学业困难（挂科 / 退学）」风险，支持单人预测、批量预警名单、实验数据看板。

[![CI](https://github.com/Max-jmon/stu-pre/actions/workflows/ci.yml/badge.svg)](https://github.com/Max-jmon/stu-pre/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Vue](https://img.shields.io/badge/Vue-3-42b883?logo=vuedotjs&logoColor=white)

> 演示数据来自 OULAD 测试集抽样；仓库自带演示库与模型包，`py run.py` 一条命令即可打开页面。

---

## 1. 系统架构

![系统架构](docs/architecture.png)

> 架构图源码见 [`docs/architecture.html`](docs/architecture.html)（HTML/CSS 排版后渲染为 2x PNG，配色与前端一致，改架构时改 HTML 重新截图即可）。

| 层 | 技术 | 说明 |
|---|---|---|
| 前端 | Vue 3 + Vite + Element Plus + ECharts + axios | 10 个页面（含布局）+ 1 个图表组件，路由鉴权（按角色） |
| 后端 | FastAPI + SQLAlchemy + PyJWT + bcrypt | REST API，JWT 登录，角色权限，批次与任务管理 |
| 数据库 | SQLite（轻量版本化迁移） | 用户 / 学生 / 周行为记录 / 预测（带批次号） / 干预记录 |
| 模型 | PyTorch(LSTM) + XGBoost | 由 `src/` 的研究代码训练并导出，启动时后台预热 |
| LLM 解读 | 智谱 GLM `glm-4-flash`（OpenAI 兼容协议） | 预警解读与干预建议；数字校验 + 模板降级 |
| 交付 | Docker 多阶段构建 + docker compose + GitHub Actions | 一条命令起服务；CI 跑数据/训练/建库/34 项测试 + 前端构建 + 镜像构建 |

### 界面预览

<p align="center">
  <img src="docs/screenshots/01-dashboard.png" width="49%" alt="工作台：学生规模、风险分档、高风险 Top8" />
  <img src="docs/screenshots/02-predict.png" width="49%" alt="风险预测：概率、20 周行为曲线、影响因素 Top-8" />
</p>
<p align="center">
  <img src="docs/screenshots/03-alerts-batch.png" width="49%" alt="预警名单：分级筛选、批次历史与对比" />
  <img src="docs/screenshots/05-analytics.png" width="49%" alt="实验看板：模型对比、窗口敏感性、概率校准" />
</p>

<sub>截图来自仓库自带演示库（400 名学生），`py run.py` 后即可复现；不含任何真实个人数据。</sub>

---

## 2. 目录结构

```
student pre/
├── README.md
├── requirements.txt            # 模型层依赖
├── Dockerfile                  # 多阶段构建（node 构建前端 → python 运行镜像）
├── docker-compose.yml          # 一条命令起服务（环境变量 / 健康检查 / 日志格式）
├── .env.example                # 全部配置项与默认值说明
├── .github/workflows/ci.yml    # CI：后端 34 项测试 + 前端构建 + 镜像构建
├── docs/                       # 架构图（architecture.html 源 → architecture.png）与界面截图
├── run.py                      # 本地一键启动（校验依赖与产物 → 起服务 → 开浏览器）
├── src/                        # 模型内核（研究代码）
│   ├── config.py  data.py  models.py  metrics.py  plots.py  experiment.py
│   └── serving.py              # 模型服务化：保存/加载/单样本预测
├── scripts/
│   ├── download_data.py        # 下载 OULAD
│   ├── run_all.py              # 跑实验（对比/小样本/窗口敏感性/误差分析/报告）
│   └── train_for_serving.py    # 训练并导出在线预测模型包 models/bundle
├── backend/                    # 后端
│   ├── requirements.txt
│   ├── seed_db.py              # 初始化数据库（建表+迁移 + 账号 + OULAD 抽样学生与周记录）
│   └── app/
│       ├── main.py             # 启动编排：日志 → 迁移 → 中间件 → 路由 → 模型预热
│       ├── config.py           # 配置收敛（环境变量 > .env > 默认值）
│       ├── logging_conf.py     # 结构化日志（request_id 注入 / text|json）
│       ├── middleware.py       # 请求上下文中间件（X-Request-ID + 耗时）
│       ├── migrations.py       # 轻量版本化迁移（_schema_migrations 表）
│       ├── batch_service.py    # 批量预测服务层：批次号 / 落库 / 汇总 / 对比 / 保留策略
│       ├── jobs.py             # 异步批量任务（内存注册表 + 后台线程 + 幂等）
│       └── db.py models.py schemas.py security.py ml_service.py llm_service.py routers/
├── frontend/                   # 前端（Vue3 + Element Plus）
│   ├── package.json vite.config.js index.html
│   └── src/ (main.js App.vue api.js store.js router/ components/ views/)
├── models/bundle/              # 训练产物（bundle.json / xgb.pkl / lstm.pt / calibrators.pkl）
├── data/                       # raw/oulad（OULAD）· processed/（特征缓存）
├── tests/                      # 34 项回归测试（test_core.py + test_platform.py）
└── results/                    # 实验产物（report.md / *.csv / figures/*.png）
```

---

## 3. 快速开始

**已经训练好、只想看效果**（模型包 / 数据库 / 前端产物都在仓库里）：

```bash
py -3.14 run.py          # 检查依赖与产物 → 起服务 → 自动开浏览器
```

脚本会先校验解释器版本、依赖、`models/bundle`、`backend/app.db`、`frontend/dist`、`results/`，
缺哪项就直接告诉你该跑哪条命令，不会抛一堆 traceback。换端口用 `--port 8080`，不想开浏览器用 `--no-browser`。

> 本机若默认 `python` 是未装依赖的解释器（如 3.13），脚本会明确提示改用 `py -3.14 run.py`。

**Docker 起服务**（不用装 Python/Node，镜像自带演示库与前端产物）：

```bash
cp .env.example .env            # 可选：按需改 APP_SECRET_KEY 等；不改也能跑
docker compose up -d --build    # 首次构建约 3–5 分钟（torch 走 CPU 轮子）
# 打开 http://127.0.0.1:8000
docker compose logs -f app      # JSON 日志，每行带 request_id
docker compose down
```

镜像特征：多阶段构建（前端在 node 阶段构建，运行镜像不含 node）、torch 用
`download.pytorch.org/whl/cpu`（镜像约 1GB 而非 2.5GB）、容器 HEALTHCHECK 打 `/api/health`、
`APP_LOG_FORMAT=json`、`APP_BATCH_RETENTION=20`（每轮批量后自动只留最近 20 批）。
要重建演示数据：`docker compose run --rm app python backend/seed_db.py`。

**从零复现**（含重训模型与重新生成实验产物）：

```bash
# 0) 环境：Python ≥3.10（开发用 3.14.2），Node ≥18（开发用 24）
pip install -r requirements.txt
pip install -r backend/requirements.txt

# 1) 准备数据（约 24MB）
python scripts/download_data.py

# 2) 跑实验（生成 results/，供“实验看板”使用）
python scripts/run_all.py

# 3) 训练并导出在线预测模型包 -> models/bundle/
python scripts/train_for_serving.py

# 4) 初始化数据库（建 3 个账号 + 导入 400 名学生与周行为记录）
python backend/seed_db.py

# 4.5) （可选）启用 AI 预警解读：不配置也能跑，自动降级为规则模板
$env:LLM_API_KEY="你的智谱Key"   # https://open.bigmodel.cn 注册即得，glm-4-flash 免费
python scripts/eval_llm_interpret.py   # （可选）评测生成质量 → results/llm_eval.md

# 5) 前端构建（可选；已构建可直接用 frontend/dist）
cd frontend && npm install && npm run build && cd ..

# 6) 启动（项目根目录）
python -m uvicorn backend.app.main:app --port 8000
# 打开 http://127.0.0.1:8000

# 7) 回归测试（可选）
python -m unittest discover -s tests -v
```

**演示账号**

| 角色 | 账号 | 密码 | 权限 |
|---|---|---|---|
| 管理员 | `admin` | `admin123` | 全部（含删除学生、用户管理） |
| 教师 | `teacher` | `teacher123` | 学生管理、预测、预警、看板 |
| 学生 | `student` | `student123` | 只看自己的学业风险 |

> 开发模式：先起后端 `--port 8000`，再 `cd frontend && npm run dev`（5173，已配 `/api` 代理）。

---

## 4. 功能

- **登录 / 注册 / 用户管理**：JWT 鉴权；公开注册（仅限教师 / 学生角色，不能自助注册管理员）；
  管理员可在「用户管理」页新增用户、改角色、关联学生、重置密码、删除（保护：不能删自己、至少保留一名管理员）。
  前端路由与后端接口**双重按角色拦截**（如学生调用批量预测返回 403）。
- **学生 / 成绩管理（CRUD）**：搜索、按课程筛选、分页、新增 / 编辑 / 删除（管理员）、查看 20 周行为曲线。
- **单人风险预测**：选学生 + 选模型 → 输出风险概率与等级，并展示该生每周点击、累计提交/缺交、平均分；
  同时给出**影响因素 Top-8**（XGBoost 原生贡献值，等价 SHAP，正=推高风险 / 负=降低风险）。
- **批量预警名单**：一键对全体（或指定课程）预测，按风险降序，阈值可调，支持导出 CSV。
  **批量路径为向量化实现**：一次 SQL 取回全部周记录 + 一次矩阵推理（400 名学生 ≈ 0.2s，逐样本循环为 0.7s），
  汇总统计交给 SQL 聚合而非拉全表进内存。
- **异步批量 + 进度轮询**：`POST /api/predict/batch/async` 立即返回 `job_id`，前端轮询
  `GET /api/predict/jobs/{job_id}` 展示「推理中 / 写库中」进度条；长任务不再占住请求连接。
  **幂等**：同一 `Idempotency-Key`（或同参数）在排队/运行期间重复提交会复用同一任务，
  连点两下不会把预测表写两遍。模型包在启动时后台预热，预热后一轮 400 人批量 **0.36s**（未预热 9.3s）。
- **批次管理**：每轮批量（含单次预测）写入 `batch_id`，`GET /api/predict/batches` 列出批次历史
  （人数、达阈值人数、高/中/低、模型、阈值），
  `GET /api/predict/batches/{id}` 给出高风险 Top 与**与上一同规模批次的名单变化**
  （新进 / 解除 / 净变化，两批统一用本批阈值重算，口径才可比）；
  `POST /api/predict/batches/prune?keep=N` 按保留策略清理旧批次，解决「预测表只增不删」。
- **干预闭环**：`POST /api/predict/interventions/{id}` 记录干预措施（电话联系 / 学习计划 / 辅导答疑…）
  并快照「干预前概率」；`GET` 返回每条记录的干预后风险与变化量——
  用自增 `pred_id_before` 定位「之后的第一条预测」（同秒写入不能比时间戳）。
  只做观测对比，不宣称因果（没有对照组）。
- **风险趋势追踪**：`GET /api/predict/history/{id}` 返回该生历次评估的概率序列与首末变化量，
  前端以折线 + 预警阈值参考线呈现，用于判断干预后风险是否真的下降。
- **概率校准**：所有输出概率都经过 **Platt scaling** 校准（在验证集上拟合），并给出 Brier / LogLoss / **ECE** 与**可靠性曲线**，让「预测 0.8」真的约等于「八成会学业困难」。
- **AI 预警解读与干预建议**：`GET /api/predict/interpret/{student_id}` 把风险概率 + 影响因素 Top-5 +
  行为统计组成结构化「证据包」，交智谱 GLM（OpenAI 兼容协议）生成教师可直接执行的解读。
  **防幻觉**：`response_format` 强约束 JSON，且生成文本中的数字必须能在证据包中找到
  （规则校验，不过则带更强约束重试一次）；无 Key / 调用失败 / 校验不过时**自动降级为规则模板**，
  接口永远可用。质量评测：`scripts/eval_llm_interpret.py`（分层抽样，统计成功率/数字忠实率/时延）。
- **实验数据看板**：模型对比、预警窗口敏感性、小样本对照、各课程召回率、**验证集指标**、**概率校准曲线**（直接读 `results/` 的真实实验产物）。

**页面清单**

| 路由 | 页面 | 可见角色 |
|---|---|---|
| `#/login` | 登录 | 所有人 |
| `#/register` | 注册 | 所有人 |
| `#/dashboard` | 工作台 | 所有登录用户 |
| `#/students` | 学生管理 | 管理员 / 教师 |
| `#/predict` | 风险预测 | 管理员 / 教师 |
| `#/alerts` | 预警名单 + 批次历史 | 管理员 / 教师 |
| `#/analytics` | 实验看板 | 所有登录用户 |
| `#/users` | 用户管理 | 管理员 |
| `#/my` | 我的学业风险 | 学生 |

---

## 5. 模型内核说明

**任务**：用课程**前 20 周**的学习行为序列，预测学生最终是否学业困难（`Fail`/`Withdrawn`=1）。

**特征**：动态 27 维 × 20 周（周点击数、活跃天数、访问资源数、19 类活动点击、截至该周的作业到期/提交/缺交/平均分）
＋ 静态 39 维（性别、地区、学历、IMD、年龄、学分、注册时间…one-hot）。

**与参考开源项目 `kotoha-ii/Student-Performance-Prediction` 的关键区别**（已克隆于 `data/raw/_src/` 作为对照）：

| 维度 | 参考项目 | 本项目 |
|---|---|---|
| 时序建模 | 整段聚合成向量后**硬 reshape 成 4 个时间步**（无真实时序含义） | 按周构造**真正的序列 `(T,F)`** |
| 划分 | 随机划分，同一学生可能跨集**泄漏** | 按 `id_student` **分组划分** |
| 标签 | 含 `final_result` 的复合指数当标签，**结果泄漏进特征** | 标签仅来自最终结果 |
| 选模型 | 无明确口径 | **验证集 F1 选模型**，测试集只报告一次（避免测试集泄漏） |
| 实验 | 单点指标 | **小样本曲线 + 窗口敏感性 + 误差分层 + 多随机种子** |

**选模型口径（重要）**：`train → 训练`、`val → 用 F1 选最佳模型`、`test → 只报告一次`。
本项目由 `src/experiment.py` 中的 `best = df_val["f1"].idxmax()` 实现（**不再**用测试集选模型）；
验证集指标单独落盘 `results/val_metrics.csv`，并在前端「实验看板」展示。

**概率校准口径**：**Platt scaling（在验证集上拟合）**，同样不用测试集。测试集上原始 vs 校准后的 ECE：

| 模型 | ECE（原始） | ECE（校准后） |
|---|---|---|
| LogisticRegression | 0.0174 | 0.0094 |
| RandomForest | 0.0396 | 0.0091 |
| XGBoost | 0.0134 | 0.0102 |
| LSTM | 0.0115 | 0.0071 |

> 在线预测服务（`models/bundle/`）同样带 Platt 校准器；可靠性曲线见 `results/figures/calibration_curve.png`。

**可解释性**：`GET /api/predict/explain/{student_id}` 返回该生「影响因素 Top-N」
（XGBoost `pred_contribs` 原生贡献值，即 SHAP 值；特征已映射为中文，如「第 20 周 · 累计缺交作业数」）。

**特征序列对齐**：周记录落到定长 `(T, F)` 矩阵，缺周补 0，**周次基址为 0-based（0..19）**，与 OULAD 原始数据及 `seed_db` 一致。
这一处踩过坑：早期实现按列表顺序填充（缺周即整体错位）；改为固定 `week - 1` 后又把 0-based 数据的首周丢掉、**末周累计特征清零**，
模型因此把 97% 的学生判为高风险（真实困难率仅 18%）。现由 `_to_seq` 按 `max(week)` 自动判别基址，
并由 `tests/test_core.py::TestSequenceAlignment` 的四个用例守住（含"判高风险比例须与真实困难率同量级"）。

---

## 5.1 工程实现要点

| 关注点 | 做法 |
|---|---|
| 批量推理 | `ml_service.predict_many`：1 次 `IN (...)` 查询 + 1 次 `predict_batch`，替代 N+1 查询与 N 次单样本推理 |
| 统计口径 | 「风险分布」「预警名单」统一取**每位学生最新一条**预测，用 `max(id)` 而非时间戳（批量写库同秒会撞车） |
| 风险分档口径 | 「风险分布」「预警名单」的**高/中/低按 prob 以当前阈值实时计算**（SQL `CASE WHEN` 聚合），不读写入时的 `risk_level` 字段——后者是预测时的快照，当最后一次批量用 0.8 阈值写入时会让「中」档在工作台恒为 0，与名单在 0.5 阈值下的分布对不上。存储字段仅留作历史审计 |
| 汇总查询 | 预警名单的分档计数走 SQL `GROUP BY`（`CASE WHEN` 实时分档），不再把整张结果集读进内存 |
| 权限 | 路由级 `require_roles` + 资源级校验（学生只能读自己的预测/趋势/周记录/干预记录） |
| 配置 | 全部配置收敛到 `config.py`：环境变量 > `.env` > 演示默认值；`APP_SECRET_KEY` / `APP_DB_PATH` / `APP_CORS_ORIGINS` / `APP_LOG_*` / `APP_BATCH_RETENTION` / `APP_JOB_KEEP` 均可覆盖，模板见 `.env.example` |
| 迁移 | 轻量版本化迁移（`_schema_migrations` 表 + 按序执行 + 幂等）：`predictions.batch_id` 补列并回填历史 802 行；生产切 PostgreSQL 用 Alembic。`seed_db` 与 `main` 走同一条建表/迁移路径 |
| 可观测性 | 请求上下文中间件生成/透传 `X-Request-ID` 并记录耗时（text 或 JSON 行格式）；业务日志（批量/任务/迁移/预热）全部带 request_id，报错时前端把 ID 报给后端即可定位 |
| 异步任务 | 内存注册表（`OrderedDict` + 锁 + 容量淘汰）+ 后台线程；任务用独立 DB Session，失败写入 `job.error` 而非线程静默死掉；单 worker 约束写在代码注释里 |
| 模型预热 | 启动时后台线程加载模型包：首轮批量 9.3s → **0.36s**（400 人），不影响启动与健康检查 |
| 交付 | 多阶段 `Dockerfile`（node 构建前端 + torch CPU 轮子 + HEALTHCHECK）、`docker-compose.yml`（环境变量 + 日志格式 + 保留策略）、GitHub Actions 三条流水线（后端测试 / 前端构建 / 镜像构建） |
| 回归测试 | `python -m unittest discover -s tests -v`（**34 项**：批量/单样本一致性、序列对齐、统计口径、分档实时口径、分页去重、越权拦截 + 批次汇总/对比/保留策略、异步任务幂等与失败路径、干预前后变化、迁移幂等、`X-Request-ID` 透传） |

---

## 6. 实验结果摘要（测试集）

| 模型 | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| LogisticRegression | 0.9186 | 0.9478 | 0.8940 | 0.9201 | 0.9687 | 0.9777 |
| RandomForest | 0.9124 | 0.9603 | 0.8687 | 0.9123 | 0.9696 | 0.9778 |
| **XGBoost** | **0.9285** | 0.9597 | 0.9015 | **0.9297** | **0.9788** | **0.9844** |
| LSTM | 0.9237 | 0.9689 | 0.8829 | 0.9239 | 0.9741 | 0.9815 |

**预警窗口敏感性（F1 %）**——越早预警越难，这是本系统最诚实的结论：

| 窗口 | 4 周 | 8 周 | 12 周 | 20 周 |
|---|---|---|---|---|
| XGBoost | 76.2 | 80.1 | 83.1 | 93.0 |
| LSTM | 74.7 | 80.1 | 82.7 | 92.4 |

完整报告见 `results/report.md`（含小样本对照、误差分层与局限讨论）。

---

## 7. 数据来源与许可

- Kuzilek J., Hlosta M., Zdrahal Z. **Open University Learning Analytics dataset**, *Scientific Data* 4:170171 (2017).
- 许可：**CC-BY 4.0**；本项目使用其 parquet 镜像 `https://github.com/data-edu/oulad`（内容等价）。
- 演示数据由 OULAD **测试集**抽样而来，姓名等展示字段为程序生成，仅用于演示。

## 8. 局限

1. 20 周窗口信息量大、指标高；真正的早期预警能力应看**短窗口**结果（4 周 F1≈0.75）。
2. LSTM 未取得对树模型的一致优势——本任务信号主要来自行为/成绩的**累计强弱**，而非复杂时序交互。
3. OULAD 为单一机构 2013–2014 数据，**跨机构泛化未验证**。
4. SQLite + JWT 为教学/演示配置，生产需替换为 PostgreSQL 与更强的密钥管理（JWT 仍无法主动失效）。
5. 预测记录保留策略已提供（`batch_id` + `prune` 接口 + `APP_BATCH_RETENTION` 自动清理），但默认关闭自动清理，需要运维决定保留窗口。
6. 异步任务注册表在**进程内存**里：uvicorn 多 worker / 多副本时互不可见，生产要换 Redis 任务状态或直接上 ARQ/Celery；进程重启会丢未完成任务。
7. 迁移是自研的轻量版本化实现（够 SQLite 用），**不是** Alembic，也不支持降级（down）；
8. LLM 解读只有**数字忠实度**的自动校验，干预建议的业务质量未经教师人工评审；干预效果只有观测对比、没有对照组。
9. Docker 镜像与 CI 流水线已写进仓库，但**本机没有 Docker 环境，镜像未在本地实际构建验证**——首次 `docker compose up --build` 与 CI 的 `docker` job 才是它的验证路径。
10. **高危区概率饱和**：演示库高风险学生的概率集中在 0.99 以上（top25 为 99.93%~99.98%），
    名单内按概率排序的区分度很低。展示层用「≥99.5%」避免暗示"必然发生"，但模型侧未针对极端区间加重校准
    （该区间样本少，Platt 是 sigmoid 拉不回来）；生产上更合适的是「风险等级 + 相对排名」而非单一绝对概率。

---

## 9. 许可

- **代码**：[MIT](LICENSE) —— 可自由使用、修改、分发与商用，保留版权声明即可。
- **数据**：OULAD 为 **CC-BY 4.0**，引用 Kuzilek et al. (2017), *Scientific Data* 4:170171。
  仓库不提交原始数据（约 24MB），由 `scripts/download_data.py` 从 parquet 镜像获取。
- **演示库中的人名**（如「王超」）由程序随机生成，与真实个人无关；`final_result` 来自公开数据集，仅用于演示。
