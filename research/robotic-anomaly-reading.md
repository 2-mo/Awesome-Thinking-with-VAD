# 具身异常识别与主动推理（顶会相关阅读）

RSS 等机器人顶会论文中，机器人策略失效、任务异常和工业视觉异常并非同一个任务；以下作为跨领域参考，不替代视频异常理解基准。

| 论文 | 关注的问题 | 优化思路与阅读价值 |
| --- | --- | --- |
| [AESOP（RSS 2024）](https://www.roboticsproceedings.org/rss20/p114.html) | 任务执行中的语义异常与恢复 | 在语言模型嵌入上快速二分类，仅在异常时启动较慢的恢复推理。对快慢决策有参考价值；输入为文本物体观测，非视频检测。 |
| [FAIL-Detect（RSS 2025）](https://www.roboticsproceedings.org/rss21/p073.html) | 仅用成功示范预测机器人策略失败 | 学习策略输入、输出的时序分布，以流模型密度及保形预测判断分布外状态。[代码](https://github.com/CXU-TRI/FAIL-Detect) |
| [AgentChord（RSS 2026）](https://www.roboticsproceedings.org/rss22/p180.html) | 执行任务时如何主动恢复 | 基于任务图与感知/传感监测组织恢复，适合考察动作决策与任务状态的关系。[代码](https://github.com/EDEM-AI/AgentChord) |
| [TAIL-Safe（RSS 2026）](https://www.roboticsproceedings.org/rss22/p207.html) | 操作过程中的感知和抓取安全 | 用数字孪生考察可见性、可辨认性、可抓取性等条件，对物理交互边界有参考意义。 |
| [Sentinel（CoRL 2024）](https://proceedings.mlr.press/v270/agia25a.html) | 从视觉与动作发现机器人策略失败 | 结合视觉语言模型和动作预测的一致性，补充真正的连续机器人任务异常评估。 |

核验：2026-12-24 官方论文集。RSS 2024–2026 未发现以传统监控视频异常检测为核心的直接论文；上述研究作为相邻领域阅读，避免混入主图。
