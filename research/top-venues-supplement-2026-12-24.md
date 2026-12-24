# 2026-12-24 顶会补录与正式出版核验

本次聚焦与视频异常检测、异常理解、证据推理直接相关的顶会顶刊工作。跨领域方法单列，不强行纳入视频异常主图。

## 正式出版与新论文

- ACM MM 2026：[官方完整日程](https://2026.acmmm.org/site/program-data.json)筛查 2,143 个去重题名（包含 workshop）。已有 PEER-VAD、Scene-Dependent VAD、S2MGraph-VAD、CAVGE、UPR-VAD、DEAL-VAD、VTO、PRIME-VAD、VIBES、AVAR 十篇补入 ACM 正式 DOI、作者及页码；三个补齐的新原图为 SDVAD、S2MGraph-VAD、AVAR。新收录 [World Models for Embodied Scene Anomaly Detection in Robotic Cleaning](https://doi.org/10.1145/3767308.3835000)，研究机器人清洁中的场景异常。
- NeurIPS 2026：[官方论文列表](https://neurips.cc/Downloads/2026)核对录用、作者、题名和论文资源。SEEK-VAU、CA-Judge、ROAD 补齐作者和方法说明（CA-Judge、ROAD 公开摘要核验，全文原图仍待补）；COPRA、SphereVAD 补开源实现；TAR-Bench 更新测试参考答案与本地评估脚本。新增 [A³Bench](https://arxiv.org/abs/2611.24762)，聚焦攻击性互动中的组合推理。
- ACL 2022–2026：依据 [ACL Anthology](https://aclanthology.org/venues/acl/) 逐年筛查主会 Long Papers 题名（2022：604，2023：912，2024：865，2025：1603，2026：2223）。除已收录的 VALU 外，新增 [CMHKF（ACL 2025）](https://aclanthology.org/2025.acl-long.1524/)，采用音频、视觉和文本知识融合进行弱监督异常检测。Findings 不作为主会论文扩容。
- RSS 2024–2026：依据 [Robotics: Science and Systems 论文集](https://www.roboticsproceedings.org/) 筛查独立的机器人失败检测、异常识别和恢复方向，见[具身异常相关阅读](robotic-anomaly-reading.md)。

## 优先阅读

1. SEEK-VAU：多步主动观察与反事实证据忠实性，最贴近交互过程训练。
2. S2MGraph-VAD：长时序场景到片段的显式连接，适合比较不同粒度的观测策略。
3. CA-Judge：信息量驱动的自适应比较，适合比较训练中的交互选择与成本。
4. ROAD：异常判据依赖规则与环境上下文，而非单纯视觉模式。
5. A³Bench：区分检测行为与理解组合关系，补充复杂推理评估。

会议录用与正式出版分别记录；原始图仅采用可追溯的论文或作者来源。三篇新增均作为补充阅读，维持固定地图画幅和原有 97 站。
