# 异常理解 · 方法比较

[论文年表](../llm4vad.md) · [数据集与评测](benchmarks.md) · [评估指标](metrics.md) · [阅读路线](reading-guide.md)

[引用导出](citations.md) · [更新记录](../CHANGELOG.md)

点击单元格查看原文依据。横线表示待核验。

比较时核对训练范围、可见帧和数据划分。基准论文按任务记录。

## 表征、对齐与融合

| 论文 | 输出／评测对象 | 训练与适配 | 运行设置 | 未来帧访问 | 验证方式 |
| --- | --- | --- | --- | --- | --- |
| [VadCLIP](<catalog.md#paper-vadclip>) | [粗细粒度异常检测](<https://arxiv.org/abs/2308.11681>) | — | — | — | — |
| [Ex-VAD](<catalog.md#paper-ex-vad>) | [异常解释；细粒度检测](<https://proceedings.mlr.press/v267/huang25ad.html>) | — | — | — | — |
| [HAWK](<catalog.md#paper-hawk>) | [异常描述；问答](<https://arxiv.org/abs/2405.16886>) | [异常描述与问答监督训练](<https://arxiv.org/abs/2405.16886>) | — | — | [描述和问答的 BLEU-1 至 BLEU-4；GPT 评价合理性、细节与一致性](<https://proceedings.neurips.cc/paper_files/paper/2024/file/fca83589e85cb061631b7ebc5db5d6bd-Paper-Conference.pdf#page=8>) |
| [Anomize](<catalog.md#paper-anomize>) | [异常检测；未见类别识别](<https://openaccess.thecvf.com/content/CVPR2025/html/Li_Anomize_Better_Open_Vocabulary_Video_Anomaly_Detection_CVPR_2025_paper.html>) | — | — | — | — |
| [VA-GPT](<catalog.md#paper-va-gpt>) | [异常总结；时间定位](<https://openaccess.thecvf.com/content/ICCV2025/html/Chen_Aligning_Effective_Tokens_with_Video_Anomaly_in_Large_Language_Models_ICCV_2025_paper.html>) | — | — | — | — |
| [Alert-CLIP](<catalog.md#paper-alert-clip>) | [异常检测](<https://openaccess.thecvf.com/content/CVPR2026/html/Zhu_Alert-CLIP_Abnormality-aware_Latent-Enhanced_Representation_Tuning_of_CLIP_for_Video_Anomaly_CVPR_2026_paper.html>) | — | — | — | — |
| [TD-VAD](<catalog.md#paper-td-vad>) | [异常检测](<https://arxiv.org/abs/2608.11820>) | [文本监督训练检测器；冻结 CLIP](<https://arxiv.org/abs/2608.11820>) | — | — | — |
| [HeadHunt-VAD](<catalog.md#paper-headhunt-vad>) | [异常评分；时序定位](<https://arxiv.org/abs/2512.17601>) | [冻结 MLLM；轻量评分器校准](<https://arxiv.org/abs/2512.17601>) | — | — | — |
| [SteerVAD](<catalog.md#paper-steervad>) | [异常评分；事后解释](<https://arxiv.org/abs/2602.24021>) | [冻结 MLLM；控制器／评分器训练](<https://arxiv.org/abs/2602.24021>) | — | — | — |
| [HiProbe-VAD](<catalog.md#paper-hiprobe-vad>) | [帧级异常分数；时序定位；文本解释](<https://arxiv.org/html/2507.17394v1>) | [冻结MLLM；约1%训练数据用于层选择；训练逻辑回归评分器](<https://arxiv.org/html/2507.17394v1>) | [提取选定中间层隐藏状态；轻量评分与解释生成](<https://arxiv.org/html/2507.17394v1>) | — | [UCF-Crime帧级ROC-AUC；XD-Violence AP](<https://arxiv.org/html/2507.17394v1>) |
| [VarCMP](<catalog.md#paper-varcmp>) | [文本—视频检索；音频—视频检索](<https://ojs.aaai.org/index.php/AAAI/article/view/32909>) | — | — | — | [UCFCrime-AR；XDViolence-AR；R@1](<https://ojs.aaai.org/index.php/AAAI/article/view/32909>) |
| [Multilingual VAD](<catalog.md#paper-mpgdfl>) | [正常／异常视频判别](<https://pubmed.ncbi.nlm.nih.gov/40674182/>) | [视频级弱监督；多语言提示引导损失；方向损失](<https://pubmed.ncbi.nlm.nih.gov/40674182/>) | — | — | — |
| [PEL](<catalog.md#paper-pel>) | [时序异常定位；异常子类区分](<https://ieeexplore.ieee.org/document/10667004/>) | [视频级弱监督；时序聚合与提示增强学习](<https://ieeexplore.ieee.org/document/10667004/>) | — | — | [UCF-Crime；XD-Violence；ShanghaiTech](<https://ieeexplore.ieee.org/document/10667004/>) |
| [ALAN / VAR](<catalog.md#paper-alan>) | [未裁剪视频的跨模态检索；两个异常检索基准](<https://arxiv.org/html/2307.12545v2>) | [跨模态对齐；视频提示掩码短语建模](<https://arxiv.org/html/2307.12545v2>) | — | — | [双向 R@1、5、10；MdR 和 SumR](<https://arxiv.org/pdf/2307.12545#page=7>) |
| [EWAD](<catalog.md#paper-ewad>) | — | — | — | — | — |
| [Scene-Dependent VAD](<catalog.md#paper-scene-dependent-vad>) | — | — | — | — | — |
| [UPR-VAD](<catalog.md#paper-upr-vad>) | — | — | — | — | — |
| [DEAL](<catalog.md#paper-deal-vad>) | — | — | — | — | — |
| [COPRA](<catalog.md#paper-copra>) | — | — | — | — | — |
| [SphereVAD](<catalog.md#paper-spherevad>) | — | — | — | — | — |
| [Anomaly-OV](<catalog.md#paper-anomaly-ov>) | [异常判别；缺陷描述；可能原因与改进建议](<https://openaccess.thecvf.com/content/CVPR2025/papers/Xu_Towards_Zero-Shot_Anomaly_Detection_and_Reasoning_with_Multimodal_Large_Language_CVPR_2025_paper.pdf>) | [异常专家训练；视觉指令微调](<https://openaccess.thecvf.com/content/CVPR2025/papers/Xu_Towards_Zero-Shot_Anomaly_Detection_and_Reasoning_with_Multimodal_Large_Language_CVPR_2025_paper.pdf>) | — | — | [VisA-D&R 检测指标；ROUGE-L／SBERT／GPT-Score 推理评测](<https://openaccess.thecvf.com/content/CVPR2025/papers/Xu_Towards_Zero-Shot_Anomaly_Detection_and_Reasoning_with_Multimodal_Large_Language_CVPR_2025_paper.pdf>) |
| [EchoTraffic](<catalog.md#paper-echotraffic>) | [事件描述与原因解释；异常起止时段；预防与响应建议](<https://openaccess.thecvf.com/content/CVPR2025/papers/Xing_EchoTraffic_Enhancing_Traffic_Anomaly_Understanding_with_Audio-Visual_Insights_CVPR_2025_paper.pdf>) | [音视频与语言对齐；监督微调](<https://openaccess.thecvf.com/content/CVPR2025/papers/Xing_EchoTraffic_Enhancing_Traffic_Anomaly_Understanding_with_Audio-Visual_Insights_CVPR_2025_paper.pdf>) | — | — | [AV-TAU 五任务评测](<https://openaccess.thecvf.com/content/CVPR2025/papers/Xing_EchoTraffic_Enhancing_Traffic_Anomaly_Understanding_with_Audio-Visual_Insights_CVPR_2025_paper.pdf>) |
| [DSRL](<catalog.md#paper-dsrl>) | [逐片段暴力分数](<https://proceedings.neurips.cc/paper_files/paper/2024/file/1f471322127d6347e5ae09a14b1e5cf7-Paper-Conference.pdf>) | [视频级标签弱监督](<https://proceedings.neurips.cc/paper_files/paper/2024/file/1f471322127d6347e5ae09a14b1e5cf7-Paper-Conference.pdf>) | — | — | — |
| [PiercingEye](<catalog.md#paper-piercingeye>) | [逐片段暴力分数](<https://arxiv.org/html/2504.18866v1>) | [视频级标签弱监督；生成的易混淆事件文本](<https://arxiv.org/html/2504.18866v1>) | — | — | — |
| [SSMCTB](<catalog.md#paper-ssmctb>) | — | — | — | — | — |
| [TTHF](<catalog.md#paper-tthf>) | — | — | — | — | — |
| [AnomalyGPT](<catalog.md#paper-anomalygpt>) | [异常判断与像素级定位；图像描述与多轮对话](<https://ojs.aaai.org/index.php/AAAI/article/download/27963/27945>) | [合成缺陷图文监督；图像解码器与提示学习](<https://ojs.aaai.org/index.php/AAAI/article/download/27963/27945>) | — | — | [MVTec-AD 与 VisA 的图像级和像素级 AUC；异常判断准确率](<https://ojs.aaai.org/index.php/AAAI/article/download/27963/27945>) |
| [MGFN](<catalog.md#paper-mgfn>) | [视频帧或片段异常分数](<https://arxiv.org/pdf/2211.15098>) | [视频级标签弱监督](<https://arxiv.org/pdf/2211.15098>) | — | — | — |
| [UR-DMU](<catalog.md#paper-ur-dmu>) | [视频帧或片段异常分数](<https://arxiv.org/pdf/2302.05160>) | [视频级标签弱监督](<https://arxiv.org/pdf/2302.05160>) | — | — | — |
| [STG-NF](<catalog.md#paper-stg-nf>) | [视频帧或片段异常分数](<https://openaccess.thecvf.com/content/ICCV2023/papers/Hirschorn_Normalizing_Flows_for_Human_Pose_Anomaly_Detection_ICCV_2023_paper.pdf>) | [仅正常训练及监督变体分别评测](<https://openaccess.thecvf.com/content/ICCV2023/papers/Hirschorn_Normalizing_Flows_for_Human_Pose_Anomaly_Detection_ICCV_2023_paper.pdf>) | — | — | — |
| [FPDM](<catalog.md#paper-fpdm>) | [视频帧或片段异常分数](<https://openaccess.thecvf.com/content/ICCV2023/papers/Yan_Feature_Prediction_Diffusion_Model_for_Video_Anomaly_Detection_ICCV_2023_paper.pdf>) | [正常性学习；各数据集协议见正文](<https://openaccess.thecvf.com/content/ICCV2023/papers/Yan_Feature_Prediction_Diffusion_Model_for_Video_Anomaly_Detection_ICCV_2023_paper.pdf>) | — | — | — |
| [Self-Distilled MAE](<catalog.md#paper-sd-mae>) | [视频帧或片段异常分数](<https://openaccess.thecvf.com/content/CVPR2024/papers/Ristea_Self-Distilled_Masked_Auto-Encoders_are_Efficient_Video_Anomaly_Detectors_CVPR_2024_paper.pdf>) | [正常视频与合成异常增强](<https://openaccess.thecvf.com/content/CVPR2024/papers/Ristea_Self-Distilled_Masked_Auto-Encoders_are_Efficient_Video_Anomaly_Detectors_CVPR_2024_paper.pdf>) | — | — | — |
| [ADSM](<catalog.md#paper-adsm>) | [视频帧或片段异常分数](<https://openaccess.thecvf.com/content/ICCV2025/papers/Zhang_Autoregressive_Denoising_Score_Matching_is_a_Good_Video_Anomaly_Detector_ICCV_2025_paper.pdf>) | [仅正常视频训练](<https://openaccess.thecvf.com/content/ICCV2025/papers/Zhang_Autoregressive_Denoising_Score_Matching_is_a_Good_Video_Anomaly_Detector_ICCV_2025_paper.pdf>) | — | — | — |
| [BN-WVAD](<catalog.md#paper-bn-wvad>) | [视频帧或片段异常分数](<https://arxiv.org/pdf/2311.15367>) | [视频级标签弱监督](<https://arxiv.org/pdf/2311.15367>) | — | — | — |
| [PE-MIL](<catalog.md#paper-pe-mil>) | [帧或片段异常分数与时间定位](<https://openaccess.thecvf.com/content/CVPR2024/papers/Chen_Prompt-Enhanced_Multiple_Instance_Learning_for_Weakly_Supervised_Video_Anomaly_Detection_CVPR_2024_paper.pdf>) | [视频级类别标签弱监督；学习异常与正常上下文提示](<https://openaccess.thecvf.com/content/CVPR2024/papers/Chen_Prompt-Enhanced_Multiple_Instance_Learning_for_Weakly_Supervised_Video_Anomaly_Detection_CVPR_2024_paper.pdf>) | — | — | — |
| [FedVAD](<catalog.md#paper-fedvad>) | [帧或片段异常分数与时间定位](<https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/06981.pdf>) | [联邦学习；分别评测无监督与视频级弱监督协议](<https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/06981.pdf>) | — | — | — |
| [PI-VAD](<catalog.md#paper-pi-vad>) | [帧或片段异常分数与时间定位](<https://openaccess.thecvf.com/content/CVPR2025/papers/Majhi_Just_Dance_with_pi_A_Poly-modal_Inductor_for_Weakly-supervised_Video_CVPR_2025_paper.pdf>) | [视频级标签弱监督；训练时使用五类额外模态骨干](<https://openaccess.thecvf.com/content/CVPR2025/papers/Majhi_Just_Dance_with_pi_A_Poly-modal_Inductor_for_Weakly-supervised_Video_CVPR_2025_paper.pdf>) | — | — | — |
| [LEC-VAD](<catalog.md#paper-lec-vad>) | [帧或片段异常分数与时间定位](<https://raw.githubusercontent.com/mlresearch/v267/main/assets/wang25l/wang25l.pdf>) | [视频级标签弱监督；视觉语言双分支与记忆原型学习](<https://raw.githubusercontent.com/mlresearch/v267/main/assets/wang25l/wang25l.pdf>) | — | — | — |
| [D²MIL](<catalog.md#paper-d2mil>) | [帧或片段异常分数与时间定位](<https://openaccess.thecvf.com/content/CVPR2026/papers/Zhao_Learning_from_Noisy_Supervision_A_Denoising-Debiasing_Framework_for_Weakly_Supervised_CVPR_2026_paper.pdf>) | [视频级标签弱监督；动态去噪与冻结 VLM 复核](<https://openaccess.thecvf.com/content/CVPR2026/papers/Zhao_Learning_from_Noisy_Supervision_A_Denoising-Debiasing_Framework_for_Weakly_Supervised_CVPR_2026_paper.pdf>) | — | — | — |
| [STPrompt](<catalog.md#paper-stprompt>) | [帧级异常分数；异常空间区域热图](<https://arxiv.org/pdf/2408.05905>) | [视频级标签弱监督；学习时空提示及适配器](<https://arxiv.org/pdf/2408.05905>) | — | — | — |
| [Fine-VAD](<catalog.md#paper-fine-vad>) | [细粒度异常类别；类别对应的异常时间区间](<https://openaccess.thecvf.com/content/CVPR2026/papers/Zhang_Fine-VAD_Towards_Fine-Grained_Video_Anomaly_Detection_via_Progressive_Cross-Granularity_Learning_CVPR_2026_paper.pdf>) | [视频级二值与类别标签；冻结 CLIP 并训练时序及渐进对齐模块](<https://openaccess.thecvf.com/content/CVPR2026/papers/Zhang_Fine-VAD_Towards_Fine-Grained_Video_Anomaly_Detection_via_Progressive_Cross-Granularity_Learning_CVPR_2026_paper.pdf>) | — | — | — |
| [CORE-VAD](<catalog.md#paper-core-vad>) | — | — | — | — | — |
| [SD-MIL](<catalog.md#paper-free-the-normal>) | — | — | — | — | — |
| [SAFE-VAD](<catalog.md#paper-safe-vad>) | — | — | — | — | — |
| [Scene-Conditioned VAD](<catalog.md#paper-scsm-cda>) | — | — | — | — | — |
| [Temporal Allocation](<catalog.md#paper-temporal-anomaly-allocation>) | — | — | — | — | — |
| [RBA](<catalog.md#paper-rba-vad>) | — | — | — | — | — |
| [DisCo](<catalog.md#paper-disco-vad>) | — | — | — | — | — |
| [CMHKF](<catalog.md#paper-cmhkf>) | — | — | — | — | — |

## 异常构造与监督

| 论文 | 输出／评测对象 | 训练与适配 | 运行设置 | 未来帧访问 | 验证方式 |
| --- | --- | --- | --- | --- | --- |
| [OVVAD](<catalog.md#paper-ovvad>) | [异常检测；开放词汇类别](<https://openaccess.thecvf.com/content/CVPR2024/html/Wu_Open-Vocabulary_Video_Anomaly_Detection_CVPR_2024_paper.html>) | — | — | — | — |
| [TPWNG](<catalog.md#paper-tpwng>) | [帧级异常检测](<https://openaccess.thecvf.com/content/CVPR2024/html/Yang_Text_Prompt_with_Normality_Guidance_for_Weakly_Supervised_Video_Anomaly_CVPR_2024_paper.html>) | — | — | — | — |
| [LAVIDA](<catalog.md#paper-lavida>) | [帧级／像素级异常检测](<https://openaccess.thecvf.com/content/CVPR2026/html/Dai_No_Need_For_Real_Anomaly_MLLM_Empowered_Zero-Shot_Video_Anomaly_CVPR_2026_paper.html>) | [伪异常训练；真实异常零样本](<https://openaccess.thecvf.com/content/CVPR2026/html/Dai_No_Need_For_Real_Anomaly_MLLM_Empowered_Zero-Shot_Video_Anomaly_CVPR_2026_paper.html>) | — | — | — |
| [AnomalyCraft-700K](<catalog.md#paper-anomalycraft>) | [合成异常视频；组件级语义标注](<https://arxiv.org/abs/2609.06978>) | — | — | — | — |
| [PA-VAD](<catalog.md#paper-pa-vad>) | — | — | — | — | — |
| [CAVGE](<catalog.md#paper-cavge>) | — | — | — | — | — |
| [Background-Agnostic VAD](<catalog.md#paper-background-agnostic-vad>) | — | — | — | — | — |

## 时序建模与记忆

| 论文 | 输出／评测对象 | 训练与适配 | 运行设置 | 未来帧访问 | 验证方式 |
| --- | --- | --- | --- | --- | --- |
| [Holmes-VAU](<catalog.md#paper-holmes-vau>) | [片段／事件／视频级理解](<https://arxiv.org/abs/2412.06171>) | — | — | — | [视频级 AUC 或 AP；片段、事件、视频三级文本评估](<https://arxiv.org/pdf/2412.06171#page=6>) |
| [EventVAD](<catalog.md#paper-eventvad>) | [事件边界；事件级异常推理](<https://arxiv.org/abs/2504.13092>) | [无需目标任务训练](<https://arxiv.org/abs/2504.13092>) | — | — | — |
| [MoniTor](<catalog.md#paper-monitor>) | [在线异常分数](<https://arxiv.org/abs/2510.21449>) | [无需目标任务训练](<https://arxiv.org/abs/2510.21449>) | [流式／在线](<https://arxiv.org/abs/2510.21449>) | — | — |
| [VALU](<catalog.md#paper-valu>) | [时序边界；异常细节（评测）](<https://aclanthology.org/2026.acl-long.56/>) | — | — | — | [时间 grounding；异常定位；细节辨别](<https://aclanthology.org/2026.acl-long.56/>) |
| [UCA](<catalog.md#paper-uca-paper>) | [事件描述；句子时间边界（标注与评测）](<https://openaccess.thecvf.com/content/CVPR2024/html/Yuan_Towards_Surveillance_Video-and-Language_Understanding_New_Dataset_Baselines_and_Challenges_CVPR_2024_paper.html>) | — | — | — | [R@K 与 IoU 门槛；描述指标；多模态检测 Micro AUC](<https://arxiv.org/pdf/2309.13925#page=7>) |
| [VADTree](<catalog.md#paper-vadtree>) | [跨粒度异常分数](<https://papers.nips.cc/paper_files/paper/2025/hash/da19d18dfc5434bf419ce9c113f1865f-Abstract-Conference.html>) | [无需目标任务训练](<https://papers.nips.cc/paper_files/paper/2025/hash/da19d18dfc5434bf419ce9c113f1865f-Abstract-Conference.html>) | — | — | — |
| [Flashback](<catalog.md#paper-flashback>) | [异常判断；检索文本依据](<https://arxiv.org/abs/2505.15205>) | — | [离线构建记忆；在线匹配](<https://arxiv.org/abs/2505.15205>) | — | — |
| [ReactVAU](<catalog.md#paper-reactvau>) | [异常检测；语义验证；原因描述](<https://arxiv.org/abs/2609.07941>) | — | [连续流式检测；可疑事件触发慢速推理](<https://arxiv.org/abs/2609.07941>) | — | — |
| [STEP](<catalog.md#paper-step-vad>) | — | — | — | — | — |
| [TrajVAD](<catalog.md#paper-trajvad>) | — | — | — | — | — |
| [PEER-VAD](<catalog.md#paper-peer-vad>) | — | — | — | — | — |
| [S2MGraph-VAD](<catalog.md#paper-s2mgraph-vad>) | — | — | — | — | — |
| [NWPU Campus](<catalog.md#paper-nwpu-campus-paper>) | [异常检测；异常提前预判](<https://openaccess.thecvf.com/content/CVPR2023/papers/Cao_A_New_Comprehensive_Benchmark_for_Semi-Supervised_Video_Anomaly_Detection_and_CVPR_2023_paper.pdf>) | [仅正常视频训练](<https://openaccess.thecvf.com/content/CVPR2023/papers/Cao_A_New_Comprehensive_Benchmark_for_Semi-Supervised_Video_Anomaly_Detection_and_CVPR_2023_paper.pdf>) | — | [预判只看截至当前时刻的真实帧，未来帧由模型预测](<https://arxiv.org/pdf/2305.13611#page=5>) | [帧级 ROC-AUC；检测与不同长度的预判窗口分别报告](<https://arxiv.org/pdf/2305.13611#page=7>) |
| [Latent-Space VAA](<catalog.md#paper-scene-dependent-vaa>) | [异常检测；异常提前预判](<https://ieeexplore.ieee.org/abstract/document/10681297/>) | — | — | — | — |
| [Behavior Profiling](<catalog.md#paper-video-behavior-profiling>) | — | — | — | — | — |
| [Scene Dynamics](<catalog.md#paper-scene-dynamics>) | — | — | — | — | — |
| [Crowded-Scene AD](<catalog.md#paper-crowded-scenes-tpami>) | — | — | — | — | — |
| [SHNN-CAD](<catalog.md#paper-shnn-cad>) | — | — | — | — | — |
| [MDI](<catalog.md#paper-mdi>) | — | — | — | — | — |
| [TSC / sRNN-AE](<catalog.md#paper-sparse-coding-vad>) | — | — | — | — | — |
| [Future Frame Prediction](<catalog.md#paper-future-frame-vad>) | — | — | — | — | — |
| [DoTA](<catalog.md#paper-dota-paper>) | — | — | — | — | [帧级 AUC 和时空定位 STAUC](<https://arxiv.org/pdf/2004.03044#page=9>) |
| [Where and What](<catalog.md#paper-where-what>) | [视频异常检测结果](<https://scholar.korea.ac.kr/item/26547082-0865-4289-9181-69f54af7cece>) | [弱监督训练；片段选择焦点间隔损失](<https://scholar.korea.ac.kr/item/26547082-0865-4289-9181-69f54af7cece>) | — | — | — |
| [SAVOR](<catalog.md#paper-savor>) | — | — | — | — | — |
| [PULSE](<catalog.md#paper-pulse>) | — | — | — | — | — |
| [World Models for Embodied SAD](<catalog.md#paper-embodied-scene-world-model>) | — | — | — | — | — |

## 主动观察与工具决策

| 论文 | 输出／评测对象 | 训练与适配 | 运行设置 | 未来帧访问 | 验证方式 |
| --- | --- | --- | --- | --- | --- |
| [PANDA](<catalog.md#paper-panda>) | [异常检测决策](<https://arxiv.org/abs/2509.26386>) | — | [Short CoM 局部视觉／文本上下文；Long CoM 历史推理与反思检索](<https://arxiv.org/html/2509.26386v2#S3.SS4>) | — | — |
| [Anom-π](<catalog.md#paper-anom-pi>) | [异常推理；观察策略](<https://arxiv.org/abs/2607.00622>) | — | — | — | — |
| [MemoVAD](<catalog.md#paper-memovad>) | [异常检测决策](<https://www.ijcai.org/proceedings/2026/618>) | — | [边云协同；选择性云端调用](<https://www.ijcai.org/proceedings/2026/618>) | — | — |
| [A2Seek](<catalog.md#paper-a2seek>) | [异常判断；区域定位；语言解释](<https://proceedings.neurips.cc/paper_files/paper/2025/hash/de02de513503962e1d21035ab50ce661-Abstract-Datasets_and_Benchmarks_Track.html>) | [推理监督；强化学习（A-GRPO）](<https://proceedings.neurips.cc/paper_files/paper/2025/hash/de02de513503962e1d21035ab50ce661-Abstract-Datasets_and_Benchmarks_Track.html>) | — | — | [表 3 APc 为场景等权首类准确率；ID 首框 mIoU 和 IoU 达标率](<https://github.com/2-mo/A2Seek/blob/17a6378ba323ffd1d02dc853ad9cb361be184429/README.md#5-reproduce-table-3>) |
| [AgenticVAU](<catalog.md#paper-agenticvau>) | [异常定位；证据推理](<https://arxiv.org/abs/2608.03779>) | — | — | — | — |
| [VAGU & GtS](<catalog.md#paper-vagu-gts>) | [异常时间段；解释；问答](<https://ojs.aaai.org/index.php/AAAI/article/view/42412>) | [无需目标任务训练（AAAI 原版）](<https://arxiv.org/abs/2507.21507>) | — | — | [JeAUG 联合定位与理解；选择问答](<https://ojs.aaai.org/index.php/AAAI/article/view/42412>) |
| [SlowFastVAD](<catalog.md#paper-slowfastvad>) | [异常判断](<https://arxiv.org/abs/2504.10320>) | — | [快速检测门控；检索增强慢推理](<https://arxiv.org/abs/2504.10320>) | — | — |
| [VTO](<catalog.md#paper-vto>) | — | — | — | — | — |
| [VIBES](<catalog.md#paper-vibes>) | — | — | — | — | — |
| [SEEK-VAU](<catalog.md#paper-seek-vau>) | — | — | — | — | — |
| [ADSeeker](<catalog.md#paper-adseeker>) | [异常判断与定位；领域知识支撑的异常问答](<https://openaccess.thecvf.com/content/CVPR2026/papers/Zhang_ADSeeker_A_Knowledge-Grounded_Reasoning_Framework_for_Industry_Anomaly_Detection_and_CVPR_2026_paper.pdf>) | — | — | — | [MMAD 异常问答；工业及医学数据的零样本异常检测](<https://openaccess.thecvf.com/content/CVPR2026/papers/Zhang_ADSeeker_A_Knowledge-Grounded_Reasoning_Framework_for_Industry_Anomaly_Detection_and_CVPR_2026_paper.pdf>) |
| [CamVLM](<catalog.md#paper-camvlm>) | — | — | — | — | — |
| [ARIA](<catalog.md#paper-aria>) | — | — | — | — | — |
| [Seeing Twice](<catalog.md#paper-seeing-twice>) | — | — | — | — | — |

## 评测与任务拓展

| 论文 | 输出／评测对象 | 训练与适配 | 运行设置 | 未来帧访问 | 验证方式 |
| --- | --- | --- | --- | --- | --- |
| [FineVAU](<catalog.md#paper-finevau>) | [事件／实体／位置事实（评测）](<https://arxiv.org/abs/2601.17258>) | — | — | — | [关键视觉事实；FVScore；人类一致性](<https://arxiv.org/abs/2601.17258>) |
| [CueBench / Cue-R1](<catalog.md#paper-cuebench>) | [识别／定位／检测／预判（评测）](<https://ojs.aaai.org/index.php/AAAI/article/view/38209>) | [强化微调（Cue-R1）](<https://ojs.aaai.org/index.php/AAAI/article/view/38209>) | — | [预判子任务基于已观察片段推断后续情境](<https://ojs.aaai.org/index.php/AAAI/article/download/38209/42171#page=4>) | [识别／时序定位／检测／预判分任务评估](<https://ojs.aaai.org/index.php/AAAI/article/view/38209>) |
| [TAU-Bench](<catalog.md#paper-tau-bench>) | [实例轨迹／掩码；分层描述（评测）](<https://arxiv.org/abs/2608.05699>) | — | — | — | [实例跟踪与分层语义联合评测](<https://arxiv.org/abs/2608.05699>) |
| [CG-CoE](<catalog.md#paper-cg-coe>) | [异常语义匹配评分（评价指标）](<https://icml.cc/virtual/2026/poster/66013>) | — | — | — | [AEA 指标有效性；CVP 措辞扰动鲁棒性](<https://icml.cc/virtual/2026/poster/66013>) |
| [Pistachio](<catalog.md#paper-pistachio>) | [评测检测与异常描述；多事件理解](<https://arxiv.org/abs/2511.19474>) | — | — | — | [逐帧 AUC 和 AP；事件级与视频级描述 F1](<https://arxiv.org/pdf/2511.19474#page=11>) |
| [VANE-Bench](<catalog.md#paper-vane-bench>) | [评测异常检测与定位问答](<https://aclanthology.org/2025.findings-naacl.171/>) | — | — | — | [按视频来源分列问答准确率](<https://aclanthology.org/2025.findings-naacl.171.pdf#page=7>) |
| [TAR / TAR-Bench](<catalog.md#paper-tar-bench>) | — | — | — | — | [准确率、Scaled BERTScore F1 和时间 mIoU；十任务等权](<https://arxiv.org/pdf/2608.10317#page=5>) |
| [ECVA / AnomShield](<catalog.md#paper-ecva-anomshield>) | [异常事件描述；原因解释与后果描述；AnomEval 回答评价](<https://link.springer.com/article/10.1007/s11263-026-02983-0>) | — | — | — | [AnomEval 评基本推理、一致性与幻觉](<https://arxiv.org/pdf/2412.07183#page=8>) |
| [Phys-AD](<catalog.md#paper-phys-ad>) | [异常判别（评测）；物理现象描述与原因解释（评测）](<https://openaccess.thecvf.com/content/CVPR2025/papers/Li_Towards_Visual_Discrimination_and_Reasoning_of_Real-World_Physical_Dynamics_Physics-Grounded_CVPR_2025_paper.pdf>) | — | — | — | [视频级 AUROC／AP／准确率；PAEval 描述与物理解释评分](<https://openaccess.thecvf.com/content/CVPR2025/papers/Li_Towards_Visual_Discrimination_and_Reasoning_of_Real-World_Physical_Dynamics_Physics-Grounded_CVPR_2025_paper.pdf>) |
| [MMAD](<catalog.md#paper-mmad>) | [七项图像问答任务（评测）](<https://proceedings.iclr.cc/paper_files/paper/2025/file/d91ffbe9c126765755ff52d36b715683-Paper-Conference.pdf>) | — | — | — | [各任务与平均准确率；正常样本／领域知识上下文对照](<https://proceedings.iclr.cc/paper_files/paper/2025/file/d91ffbe9c126765755ff52d36b715683-Paper-Conference.pdf>) |
| [Single-Scene VAD Survey](<catalog.md#paper-single-scene-vad-survey>) | — | — | — | — | — |
| [Black Swan](<catalog.md#paper-black-swan>) | [意外事件候选与解释（评测）；新证据下的假设修正（评测）](<https://openaccess.thecvf.com/content/CVPR2025/papers/Chinchure_Black_Swan_Abductive_and_Defeasible_Video_Reasoning_in_Unpredictable_Events_CVPR_2025_paper.pdf>) | — | — | [Forecaster 只见事前；Detective 见事前与事后；Reporter 见全片](<https://arxiv.org/pdf/2412.05725#page=3>) | [选择题与是非题准确率；生成式解释评测](<https://openaccess.thecvf.com/content/CVPR2025/papers/Chinchure_Black_Swan_Abductive_and_Defeasible_Video_Reasoning_in_Unpredictable_Events_CVPR_2025_paper.pdf>) |
| [HomeACE](<catalog.md#paper-homeace>) | — | — | — | — | — |
| [OpenVA-Bench](<catalog.md#paper-openva-bench>) | — | — | — | — | — |
| [A³Bench](<catalog.md#paper-a3bench>) | — | — | — | — | — |

## 结构化推理与验证

| 论文 | 输出／评测对象 | 训练与适配 | 运行设置 | 未来帧访问 | 验证方式 |
| --- | --- | --- | --- | --- | --- |
| [CUVA](<catalog.md#paper-cuva>) | [事件描述；原因与后果解释（评测）](<https://arxiv.org/abs/2405.00181>) | — | — | — | [描述／原因／后果分别评估；MMEval](<https://arxiv.org/abs/2405.00181>) |
| [SRVAU-R1](<catalog.md#paper-srvau-r1>) | [初始推理；反思与修正](<https://arxiv.org/abs/2602.01004>) | [监督微调；强化微调](<https://arxiv.org/abs/2602.01004>) | — | — | — |
| [LAS-VAD](<catalog.md#paper-las-vad>) | [异常检测](<https://openaccess.thecvf.com/content/CVPR2026/html/Wang_Weakly_Supervised_Video_Anomaly_Detection_with_Anomaly-Connected_Components_and_Intention_CVPR_2026_paper.html>) | — | — | — | — |
| [Vad-R1](<catalog.md#paper-vad-r1>) | [结构化推理；异常判断](<https://papers.nips.cc/paper_files/paper/2025/hash/abccc325c84dedf23dbe8de3f686c733-Abstract-Conference.html>) | [强化学习（AVA-GRPO）](<https://papers.nips.cc/paper_files/paper/2025/hash/abccc325c84dedf23dbe8de3f686c733-Abstract-Conference.html>) | — | — | [异常分类、时序 mIoU 与召回；推理文本与模型评分](<https://proceedings.neurips.cc/paper_files/paper/2025/file/abccc325c84dedf23dbe8de3f686c733-Paper-Conference.pdf#page=7>) |
| [TargetVAU](<catalog.md#paper-targetvau>) | [异常个体；行为解释](<https://ojs.aaai.org/index.php/AAAI/article/view/38378>) | [指令微调](<https://ojs.aaai.org/index.php/AAAI/article/view/38378>) | — | — | — |
| [HoloTrace](<catalog.md#paper-holotrace>) | [事件推理；边界判断](<https://doi.org/10.1145/3746027.3755185>) | — | [边云协同](<https://doi.org/10.1145/3746027.3755185>) | — | — |
| [Vad-R1-Plus](<catalog.md#paper-vad-r1-plus>) | [多阶段推理；风险判断](<https://arxiv.org/abs/2601.10165>) | [强化学习](<https://arxiv.org/abs/2601.10165>) | — | — | [选项准确率；开放回答和中间推理分别评测](<https://arxiv.org/pdf/2601.10165#page=9>) |
| [VAU-R1](<catalog.md#paper-vau-r1>) | [选择问答；推理依据；时间边界；描述](<https://arxiv.org/abs/2505.23504>) | [强化微调](<https://arxiv.org/abs/2505.23504>) | — | — | — |
| [URF-ZS-HVAA](<catalog.md#paper-urf-zs-hvaa>) | [时间检测；空间定位；文本解释](<https://proceedings.neurips.cc/paper_files/paper/2025/hash/2aa95cf3b6aefa84d6b001928b107b4e-Abstract-Conference.html>) | — | — | — | — |
| [VAD-DPO](<catalog.md#paper-vad-dpo>) | [异常判断；共现偏见诊断](<https://papers.nips.cc/paper_files/paper/2025/hash/99b419554537c66bf27e5eb7a74c7de4-Abstract-Conference.html>) | [偏好优化（DPO）](<https://papers.nips.cc/paper_files/paper/2025/hash/99b419554537c66bf27e5eb7a74c7de4-Abstract-Conference.html>) | — | — | [共现模式与语义反例诊断](<https://papers.nips.cc/paper_files/paper/2025/hash/99b419554537c66bf27e5eb7a74c7de4-Abstract-Conference.html>) |
| [CLUE-VAD](<catalog.md#paper-clue-vad>) | [异常分数；线索归因解释](<https://eccv.ecva.net/virtual/2026/poster/4744>) | — | — | — | — |
| [O-VAD](<catalog.md#paper-o-vad>) | [异常对象与帧；过程和类型报告](<https://arxiv.org/abs/2607.18142>) | — | — | — | [Phys-AD 视频 AUROC；异常类型 BERTScore 与 LLM-judge；报告忠实性、完整性、因果一致性与可操作性评价](<https://arxiv.org/html/2607.18142v1>) |
| [STCH](<catalog.md#paper-stch>) | [犯罪事件预判](<https://openaccess.thecvf.com/content/CVPR2026/html/Wang_Streaming_Video_Crime_Anticipation_with_Spatio-Temporal_Causal_Reasoning_CVPR_2026_paper.html>) | — | [流式预判](<https://openaccess.thecvf.com/content/CVPR2026/html/Wang_Streaming_Video_Crime_Anticipation_with_Spatio-Temporal_Causal_Reasoning_CVPR_2026_paper.html>) | — | — |
| [CRCL](<catalog.md#paper-crcl>) | [异常检测](<https://arxiv.org/abs/2503.18808>) | [无监督正常性学习；场景去偏与因果约束](<https://arxiv.org/abs/2503.18808>) | — | — | — |
| [AVAR](<catalog.md#paper-avar>) | — | — | — | — | — |
| [ADVersa](<catalog.md#paper-adversa>) | [事故原因文本；近事故场景恢复与预测；原因条件的事故视频生成](<https://engagedscholarship.csuohio.edu/enece_facpub/533/>) | — | — | — | — |
| [JUDO](<catalog.md#paper-judo>) | [缺陷区域网格坐标；异常问答与领域解释](<https://proceedings.iclr.cc/paper_files/paper/2026/file/92a7a03e1c716970848a4a86cc8243ee-Paper-Conference.pdf>) | [并置分割监督学习；领域知识 SFT；多奖励 GRPO](<https://proceedings.iclr.cc/paper_files/paper/2026/file/92a7a03e1c716970848a4a86cc8243ee-Paper-Conference.pdf>) | — | — | [MMAD 七项任务准确率](<https://proceedings.iclr.cc/paper_files/paper/2026/file/92a7a03e1c716970848a4a86cc8243ee-Paper-Conference.pdf>) |
| [CAGC-VAD](<catalog.md#paper-cagc-vad>) | — | — | — | — | — |
| [CMCIR](<catalog.md#paper-cmcir>) | — | — | — | — | — |
| [AdVersa-SD](<catalog.md#paper-adversa-sd>) | — | — | — | — | [目标检测 AP50 和 AR；原因问答准确率；生成视频 FVD 和 CLIP](<https://arxiv.org/pdf/2403.00436#page=6>) |
| [IAD-R1](<catalog.md#paper-iad-r1>) | [异常判断；缺陷类型、位置与解释](<https://ojs.aaai.org/index.php/AAAI/article/download/37588/41550>) | [Expert-AD 感知激活 SFT；结构化控制 SC-GRPO](<https://ojs.aaai.org/index.php/AAAI/article/download/37588/41550>) | — | — | [多种 VLM 与工业数据的异常判断准确率](<https://ojs.aaai.org/index.php/AAAI/article/download/37588/41550>) |
| [DiMo-VAD](<catalog.md#paper-dimo-vad>) | — | — | — | — | — |

## 异常判据与提示优化

| 论文 | 输出／评测对象 | 训练与适配 | 运行设置 | 未来帧访问 | 验证方式 |
| --- | --- | --- | --- | --- | --- |
| [LAVAD](<catalog.md#paper-lavad>) | [异常分数](<https://arxiv.org/abs/2404.01014>) | [无需目标任务训练](<https://arxiv.org/abs/2404.01014>) | — | — | — |
| [AnomalyRuler](<catalog.md#paper-anomalyruler>) | [异常判断](<https://arxiv.org/abs/2407.10299>) | — | — | — | — |
| [VERA](<catalog.md#paper-vera>) | [异常判断；语言解释](<https://arxiv.org/abs/2412.01095>) | [弱标签驱动的语言提示优化；冻结 VLM](<https://github.com/vera-framework/VERA>) | — | — | [UCF-Crime：AUC；XD-Violence：AUC／AP](<https://github.com/vera-framework/VERA>) |
| [EVAL](<catalog.md#paper-eval>) | [局部异常；对象运动属性解释](<https://openaccess.thecvf.com/content/CVPR2023/html/Singh_EVAL_Explainable_Video_Anomaly_Localization_CVPR_2023_paper.html>) | — | — | — | — |
| [LaGoVAD](<catalog.md#paper-lagovad>) | [语言条件化异常检测](<https://proceedings.iclr.cc/paper_files/paper/2026/hash/f88bec15cc4cb56b432ee040bb63f94f-Abstract-Conference.html>) | [合成视频与对比学习](<https://proceedings.iclr.cc/paper_files/paper/2026/hash/f88bec15cc4cb56b432ee040bb63f94f-Abstract-Conference.html>) | — | — | — |
| [LRPO](<catalog.md#paper-lrpo>) | [异常推理](<https://arxiv.org/abs/2607.00654>) | [语言经验优化；不更新模型参数](<https://arxiv.org/abs/2607.00654>) | — | — | — |
| [Probe-VAD](<catalog.md#paper-probe-vad>) | [连续异常分数](<https://arxiv.org/abs/2609.17211>) | [无需目标任务训练](<https://arxiv.org/abs/2609.17211>) | — | — | — |
| [PromptVAD](<catalog.md#paper-promptvad>) | [帧级异常分数；粗细粒度异常检测](<https://pubmed.ncbi.nlm.nih.gov/41166629/>) | [视频级弱监督；学习领域与类别提示；固定类别定义提示](<https://pubmed.ncbi.nlm.nih.gov/41166629/>) | — | — | [UCF-Crime；XD-Violence；ShanghaiTech](<https://pubmed.ncbi.nlm.nih.gov/41166629/>) |
| [PRIME](<catalog.md#paper-prime-vad>) | — | — | — | — | — |
| [CA-Judge](<catalog.md#paper-ca-judge>) | — | — | — | — | — |
| [ROAD](<catalog.md#paper-road>) | — | — | — | — | — |
| [LogSAD](<catalog.md#paper-log-sad>) | [结构及逻辑异常分数；异常区域定位](<https://openaccess.thecvf.com/content/CVPR2025/papers/Zhang_Towards_Training-free_Anomaly_Detection_with_Vision_and_Language_Foundation_Models_CVPR_2025_paper.pdf>) | [无需针对目标任务训练](<https://openaccess.thecvf.com/content/CVPR2025/papers/Zhang_Towards_Training-free_Anomaly_Detection_with_Vision_and_Language_Foundation_Models_CVPR_2025_paper.pdf>) | — | — | [MVTec LOCO AD 逻辑与结构异常检测](<https://openaccess.thecvf.com/content/CVPR2025/papers/Zhang_Towards_Training-free_Anomaly_Detection_with_Vision_and_Language_Foundation_Models_CVPR_2025_paper.pdf>) |
