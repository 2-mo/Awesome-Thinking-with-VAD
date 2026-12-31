# 异常理解 · 数据集与评测

[论文年表](../llm4vad.md) · [方法比较](comparison.md) · [评估指标](metrics.md) · [阅读路线](reading-guide.md)

39 项资源 · ↑ 越高越好　↓ 越低越好

[异常检测](<#detection-data>) · [理解与推理](<#understanding-data>) · [异常检索](<#retrieval-data>)

<details>
<summary>快速跳转</summary>

- **异常检测**：[UCSD Ped1 / Ped2](<#dataset-ucsd-ped1-ped2>) · [CUHK Avenue](<#dataset-cuhk-avenue>) · [ShanghaiTech Campus](<#dataset-shanghaitech>) · [UCF-Crime](<#dataset-ucf-crime>) · [XD-Violence](<#dataset-xd-violence>) · [TAD (Traffic Anomaly Dataset)](<#dataset-tad>) · [UBnormal](<#dataset-ubnormal>) · [NWPU Campus](<#dataset-nwpu-campus>) · [MSAD](<#dataset-msad>) · [MulA](<#dataset-mula>)
- **理解与推理**：[SUTD-TrafficQA](<#dataset-sutd-trafficqa>) · [DoTA](<#dataset-dota>) · [CUVA](<#dataset-cuva-dataset>) · [HAWK](<#dataset-hawk-dataset>) · [MM-AU](<#dataset-mm-au>) · [UCA](<#dataset-uca>) · [A2Seek](<#dataset-a2seek-data>) · [Anomaly-Instruct-125k](<#dataset-anomaly-instruct-125k>) · [AV-TAU](<#dataset-av-tau>) · [BlackSwanSuite](<#dataset-black-swan-suite>) · [HIVAU-70k](<#dataset-hivau-70k>) · [MMAD](<#dataset-mmad-data>) · [Phys-AD](<#dataset-phys-ad-data>) · [Vad-Reasoning](<#dataset-vad-reasoning>) · [VANE-Bench](<#dataset-vane-bench-data>) · [VisA-D&R](<#dataset-visa-dr>) · [CueBench](<#dataset-cuebench-data>) · [ECVA](<#dataset-ecva>) · [Expert-AD](<#dataset-expert-ad>) · [FineW3](<#dataset-finew3>) · [Pistachio](<#dataset-pistachio-data>) · [SEEK-M&V](<#dataset-seek-mv>) · [TAR / TAR-Bench](<#dataset-tar-data>) · [TAU-Bench](<#dataset-tau-bench-data>) · [Vad-Reasoning-Plus](<#dataset-vad-reasoning-plus>) · [VAGU](<#dataset-vagu-data>) · [VALU](<#dataset-valu-data>)
- **异常检索**：[UCFCrime-AR](<#dataset-ucfcrime-ar>) · [XDViolence-AR](<#dataset-xdviolence-ar>)

</details>

<a id="detection-data"></a>

## 异常检测

<a id="dataset-ucsd-ped1-ped2"></a>

### UCSD Ped1 / Ped2

[![CVPR](https://img.shields.io/badge/CVPR-2010-1E90FF)](<http://www.svcl.ucsd.edu/projects/anomaly/>) [![Data](https://img.shields.io/badge/Data-%E4%B8%8B%E8%BD%BD-537A7A)](<http://www.svcl.ucsd.edu/projects/anomaly/dataset.htm>)

> 两处固定摄像机人行道基准，异常自然发生；Ped1 包含明显透视变化，Ped2 的行人运动大致平行于成像平面。

**标注** · 测试帧级异常标签 · 测试像素掩码

**评估指标** · [Georgescu 等 · Ped2](<https://arxiv.org/pdf/2008.12328#page=12>) · [评测定义](<https://arxiv.org/pdf/2008.12328#page=8>)

| 指标 | 计分口径 |
| --- | --- |
| [ROC-AUC ↑](<metrics.md#metric-auc>) | Ped2 的后续评测分别报告拼接全部帧的 Micro 和逐视频平均的 Macro。 |
| [RBDC ↑](<metrics.md#metric-rbdc>) · [TBDC ↑](<metrics.md#metric-tbdc>) | 补充定位协议分别统计区域命中和轨迹覆盖，需对应的空间与轨迹标注。 |

**使用说明** · Ped1 原始像素标注仅覆盖 10 个测试片段，Ped2 覆盖全部 12 个。

<details>
<summary>划分与相关工作</summary>

分别按 Ped1 的 34／36 和 Ped2 的 16／12 训练／测试片段评估；正常训练。帧级与像素级结果分开报告，Ped1 原始像素协议仅覆盖 10 个测试片段，不能与全部 36 段或后续补标版本混报。

获取 · 作者数据页提供数据包、更新时间和校验值。 [2026-10-03 核验](<http://www.svcl.ucsd.edu/projects/anomaly/dataset.htm>)

相关工作：[Crowded-Scene AD](<catalog.md#paper-crowded-scenes-tpami>) · [Self-Distilled MAE](<catalog.md#paper-sd-mae>)

来源：[1](<http://www.svcl.ucsd.edu/projects/anomaly/dataset.htm>) · [2](<http://www.svcl.ucsd.edu/projects/anomaly/>)

</details>

---

<a id="dataset-cuhk-avenue"></a>

### CUHK Avenue

[![ICCV](https://img.shields.io/badge/ICCV-2013-00CED1)](<https://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/>) [![Data](https://img.shields.io/badge/Data-%E4%B8%8B%E8%BD%BD-537A7A)](<https://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html>)

> 固定校园通道的经典异常检测基准，包含 16 段训练、21 段测试视频及异常空间矩形标注，用于检测与定位。

**标注** · 测试异常空间矩形

**评估指标** · [Georgescu 等 · Avenue](<https://arxiv.org/pdf/2008.12328#page=9>) · [评测定义](<https://arxiv.org/pdf/2008.12328#page=8>)

| 指标 | 计分口径 |
| --- | --- |
| [ROC-AUC ↑](<metrics.md#metric-auc>) | Avenue 的后续评测分别报告拼接全部帧的 Micro 和逐视频平均的 Macro。 |
| [RBDC ↑](<metrics.md#metric-rbdc>) · [TBDC ↑](<metrics.md#metric-tbdc>) | 补充定位协议分别统计区域命中和轨迹覆盖，需对应的空间与轨迹标注。 |

<details>
<summary>划分与相关工作</summary>

采用官方 16／21 训练／测试划分；训练以正常情况为主，作者提示少量离群样本、稀有正常模式及测试轻微抖动。帧级与空间定位评价分开，并说明所用空间标注版本。

获取 · 作者页分别提供 Avenue Dataset 与 Ground truth 下载入口。 [2026-10-03 核验](<https://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html>)

相关工作：[NWPU Campus](<catalog.md#paper-nwpu-campus-paper>) · [Latent-Space VAA](<catalog.md#paper-scene-dependent-vaa>) · [FPDM](<catalog.md#paper-fpdm>) · [Self-Distilled MAE](<catalog.md#paper-sd-mae>) · [ADSM](<catalog.md#paper-adsm>)

来源：[1](<https://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html>)

</details>

---

<a id="dataset-shanghaitech"></a>

### ShanghaiTech Campus

[![ICCV](https://img.shields.io/badge/ICCV-2017-00CED1)](<https://openaccess.thecvf.com/content_ICCV_2017/papers/Luo_A_Revisit_of_ICCV_2017_paper.pdf>) [![Data](https://img.shields.io/badge/Data-%E4%B8%8B%E8%BD%BD-537A7A)](<https://svip-lab.github.io/dataset/campus_dataset.html>)

> 覆盖 13 个校园场景的异常检测基准，包含复杂光照与视角，以及追逐、打斗等突发运动异常。

**标注** · 异常事件标注 · 测试像素掩码

**评估指标** · [Georgescu 等 · ShanghaiTech](<https://arxiv.org/pdf/2008.12328#page=10>) · [评测定义](<https://arxiv.org/pdf/2008.12328#page=8>)

| 指标 | 计分口径 |
| --- | --- |
| [ROC-AUC ↑](<metrics.md#metric-auc>) | ShanghaiTech 的后续评测分别报告拼接全部帧的 Micro 和逐视频平均的 Macro。 |
| [RBDC ↑](<metrics.md#metric-rbdc>) · [TBDC ↑](<metrics.md#metric-tbdc>) | 补充定位协议分别统计区域命中和轨迹覆盖，需对应的空间与轨迹标注。 |

<details>
<summary>划分与相关工作</summary>

采用官方正常训练／异常测试协议；多场景共用模型。后续弱监督重划分与 ShanghaiTech-sd 应另行注明，不能与原始协议混报。

获取 · 作者页提供 Google Drive 与 OneDrive 下载入口。 [2026-10-03 核验](<https://svip-lab.github.io/dataset/campus_dataset.html>)

相关工作：[NWPU Campus](<catalog.md#paper-nwpu-campus-paper>) · [Latent-Space VAA](<catalog.md#paper-scene-dependent-vaa>) · [Background-Agnostic VAD](<catalog.md#paper-background-agnostic-vad>) · [STG-NF](<catalog.md#paper-stg-nf>) · [FPDM](<catalog.md#paper-fpdm>) · [Self-Distilled MAE](<catalog.md#paper-sd-mae>) · [ADSM](<catalog.md#paper-adsm>) · [PE-MIL](<catalog.md#paper-pe-mil>) · [FedVAD](<catalog.md#paper-fedvad>) · [D²MIL](<catalog.md#paper-d2mil>) · [STPrompt](<catalog.md#paper-stprompt>)

来源：[1](<https://svip-lab.github.io/dataset/campus_dataset.html>) · [2](<https://openaccess.thecvf.com/content_ICCV_2017/papers/Luo_A_Revisit_of_ICCV_2017_paper.pdf>)

</details>

---

<a id="dataset-ucf-crime"></a>

### UCF-Crime

[![CVPR](https://img.shields.io/badge/CVPR-2018-1E90FF)](<https://openaccess.thecvf.com/content_cvpr_2018/html/Sultani_Real-World_Anomaly_Detection_CVPR_2018_paper.html>) [![Data](https://img.shields.io/badge/Data-%E4%B8%8B%E8%BD%BD-537A7A)](<https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/>)

> 真实监控长视频异常检测基准，提供视频级训练标签与测试时序标注，也是多项异常描述和推理数据的视觉来源。

**标注** · 视频级异常标签 · 测试时序标注

**评估指标** · [UCF-Crime · 检测](<https://arxiv.org/pdf/1801.04264#page=5>) · [表 4 · 误报](<https://arxiv.org/pdf/1801.04264#page=8>)

| 指标 | 计分口径 |
| --- | --- |
| [ROC-AUC ↑](<metrics.md#metric-auc>) | 帧级排序。异常帧的分数应高于正常帧。 |
| [FAR ↓](<metrics.md#metric-far>) | 只在正常测试视频上统计误报，原文表 4 的阈值为 0.5。 |

<details>
<summary>划分与相关工作</summary>

采用官方训练／测试划分；弱监督训练与帧级定位评估须区分。

获取 · 作者页提供视频整包、分包及测试时序标注入口；本轮未逐包下载。 [2026-10-03 核验](<https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/>)

相关工作：[VadCLIP](<catalog.md#paper-vadclip>) · [LAVAD](<catalog.md#paper-lavad>) · [Ex-VAD](<catalog.md#paper-ex-vad>) · [EventVAD](<catalog.md#paper-eventvad>) · [MoniTor](<catalog.md#paper-monitor>) · [OVVAD](<catalog.md#paper-ovvad>) · [TPWNG](<catalog.md#paper-tpwng>) · [UCA](<catalog.md#paper-uca-paper>) · [Anomize](<catalog.md#paper-anomize>) · [VA-GPT](<catalog.md#paper-va-gpt>) · [LAVIDA](<catalog.md#paper-lavida>) · [LAS-VAD](<catalog.md#paper-las-vad>) · [VADTree](<catalog.md#paper-vadtree>) · [MemoVAD](<catalog.md#paper-memovad>) · [Flashback](<catalog.md#paper-flashback>) · [LRPO](<catalog.md#paper-lrpo>) · [TD-VAD](<catalog.md#paper-td-vad>) · [URF-ZS-HVAA](<catalog.md#paper-urf-zs-hvaa>) · [CLUE-VAD](<catalog.md#paper-clue-vad>) · [HeadHunt-VAD](<catalog.md#paper-headhunt-vad>) · [Probe-VAD](<catalog.md#paper-probe-vad>) · [HiProbe-VAD](<catalog.md#paper-hiprobe-vad>) · [PEL](<catalog.md#paper-pel>) · [PromptVAD](<catalog.md#paper-promptvad>) · [PA-VAD](<catalog.md#paper-pa-vad>) · [S2MGraph-VAD](<catalog.md#paper-s2mgraph-vad>) · [CA-Judge](<catalog.md#paper-ca-judge>) · [DSRL](<catalog.md#paper-dsrl>) · [PiercingEye](<catalog.md#paper-piercingeye>) · [MGFN](<catalog.md#paper-mgfn>) · [UR-DMU](<catalog.md#paper-ur-dmu>) · [FPDM](<catalog.md#paper-fpdm>) · [BN-WVAD](<catalog.md#paper-bn-wvad>) · [PE-MIL](<catalog.md#paper-pe-mil>) · [FedVAD](<catalog.md#paper-fedvad>) · [PI-VAD](<catalog.md#paper-pi-vad>) · [LEC-VAD](<catalog.md#paper-lec-vad>) · [D²MIL](<catalog.md#paper-d2mil>) · [STPrompt](<catalog.md#paper-stprompt>) · [Fine-VAD](<catalog.md#paper-fine-vad>) · [SD-MIL](<catalog.md#paper-free-the-normal>) · [ARIA](<catalog.md#paper-aria>)

来源：[1](<https://openaccess.thecvf.com/content_cvpr_2018/html/Sultani_Real-World_Anomaly_Detection_CVPR_2018_paper.html>) · [2](<https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/>)

</details>

---

<a id="dataset-xd-violence"></a>

### XD-Violence

[![ECCV](https://img.shields.io/badge/ECCV-2020-0B84FE)](<https://roc-ng.github.io/XD-Violence/>) [![Data](https://img.shields.io/badge/Data-%E4%B8%8B%E8%BD%BD-537A7A)](<https://roc-ng.github.io/XD-Violence/>)

> 结合视频与音频的多场景暴力检测基准，以视频级多标签训练，并通过测试时序标注评估异常定位。

**标注** · 视频级多标签 · 测试时序标注

**评估指标** · [XD-Violence · \`5.1](<https://arxiv.org/pdf/2007.04687#page=11>)

| 指标 | 计分口径 |
| --- | --- |
| [AP ↑](<metrics.md#metric-ap>) | 逐帧按暴力分数排序，越靠前的误报越影响精确率。正类为暴力帧。 |

[![XD-Violence 作者发布的多场景视频样例拼图](../public/datasets/xd-violence.png)](../public/datasets/xd-violence.png)

*Peng Wu et al. / XD-Violence · [图片来源](<https://roc-ng.github.io/XD-Violence/images/samples.png>)*

<details>
<summary>划分与相关工作</summary>

报告所用模态与官方划分；不可将音视频方法和纯视觉方法混为同一设置。

获取 · 官方页提供视频、测试标注及特征；旧百度训练链接标为失效，另有阿里云与 OneDrive 入口。 [2026-10-03 核验](<https://roc-ng.github.io/XD-Violence/>)

相关工作：[VadCLIP](<catalog.md#paper-vadclip>) · [LAVAD](<catalog.md#paper-lavad>) · [Ex-VAD](<catalog.md#paper-ex-vad>) · [EventVAD](<catalog.md#paper-eventvad>) · [MoniTor](<catalog.md#paper-monitor>) · [OVVAD](<catalog.md#paper-ovvad>) · [TPWNG](<catalog.md#paper-tpwng>) · [Anomize](<catalog.md#paper-anomize>) · [VA-GPT](<catalog.md#paper-va-gpt>) · [LAVIDA](<catalog.md#paper-lavida>) · [LAS-VAD](<catalog.md#paper-las-vad>) · [VADTree](<catalog.md#paper-vadtree>) · [MemoVAD](<catalog.md#paper-memovad>) · [Flashback](<catalog.md#paper-flashback>) · [LRPO](<catalog.md#paper-lrpo>) · [TD-VAD](<catalog.md#paper-td-vad>) · [URF-ZS-HVAA](<catalog.md#paper-urf-zs-hvaa>) · [CLUE-VAD](<catalog.md#paper-clue-vad>) · [HeadHunt-VAD](<catalog.md#paper-headhunt-vad>) · [Probe-VAD](<catalog.md#paper-probe-vad>) · [HiProbe-VAD](<catalog.md#paper-hiprobe-vad>) · [PEL](<catalog.md#paper-pel>) · [PromptVAD](<catalog.md#paper-promptvad>) · [PA-VAD](<catalog.md#paper-pa-vad>) · [S2MGraph-VAD](<catalog.md#paper-s2mgraph-vad>) · [DEAL](<catalog.md#paper-deal-vad>) · [CA-Judge](<catalog.md#paper-ca-judge>) · [DSRL](<catalog.md#paper-dsrl>) · [PiercingEye](<catalog.md#paper-piercingeye>) · [MGFN](<catalog.md#paper-mgfn>) · [UR-DMU](<catalog.md#paper-ur-dmu>) · [BN-WVAD](<catalog.md#paper-bn-wvad>) · [PE-MIL](<catalog.md#paper-pe-mil>) · [FedVAD](<catalog.md#paper-fedvad>) · [PI-VAD](<catalog.md#paper-pi-vad>) · [LEC-VAD](<catalog.md#paper-lec-vad>) · [Fine-VAD](<catalog.md#paper-fine-vad>) · [SD-MIL](<catalog.md#paper-free-the-normal>) · [ARIA](<catalog.md#paper-aria>) · [CMHKF](<catalog.md#paper-cmhkf>)

来源：[1](<https://roc-ng.github.io/XD-Violence/>)

</details>

---

<a id="dataset-tad"></a>

### TAD (Traffic Anomaly Dataset)

[![TIP](https://img.shields.io/badge/TIP-537A7A?style=flat)](<https://arxiv.org/abs/2008.08944>) · 2021 [![Data](https://img.shields.io/badge/Data-%E9%83%A8%E5%88%86%E5%BC%80%E6%94%BE-A87938)](<https://github.com/ktr-hubrt/WSAL>)

> 包含 500 段交通视频的弱监督异常检测基准，正常与异常各 250 段，覆盖 7 类交通异常。

**标注** · 训练视频级标签 · 测试帧级标注（论文协议）

**评估指标** · [WSAL · Evaluation Metrics](<https://arxiv.org/pdf/2008.08944#page=6>)

| 指标 | 计分口径 |
| --- | --- |
| [ROC-AUC ↑](<metrics.md#metric-auc>) | 弱监督训练使用视频标签，测试按帧评价异常分数的排序。 |

**使用说明** · 官方 README 仅确认抽帧包已上传，划分与标注文件的发布状态仍待确认。

<details>
<summary>划分与相关工作</summary>

原论文采用 400 训练／100 测试划分，二者均含正常与异常视频；弱监督训练与测试帧级评估分开。须核实所用分割文件及标注版本，不能仅凭公开抽帧包认定复现了论文协议。

获取 · 作者仓库提供 Google Drive，但 README 仅确认 frames\_part\_1.zip 与 frames\_part\_2.zip 已上传；划分和标注发布状态仍待核验。 [2026-10-03 核验](<https://github.com/ktr-hubrt/WSAL>)

来源：[1](<https://github.com/ktr-hubrt/WSAL>) · [2](<https://arxiv.org/pdf/2008.08944>)

</details>

---

<a id="dataset-ubnormal"></a>

### UBnormal

[![CVPR](https://img.shields.io/badge/CVPR-2022-1E90FF)](<https://openaccess.thecvf.com/content/CVPR2022/html/Acsintoae_UBnormal_New_Benchmark_for_Supervised_Open-Set_Video_Anomaly_Detection_CVPR_2022_paper.html>) [![Data](https://img.shields.io/badge/Data-%E4%B8%8B%E8%BD%BD-537A7A)](<https://github.com/lilygeorgescu/UBnormal>)

> 以多个虚拟场景构建合成异常视频，训练时提供异常像素标注，并用不相交的训练、测试异常类别检验开放集泛化。

**标注** · 训练异常像素标注 · 测试异常标注

**评估指标** · [UBnormal · Evaluation measures](<https://arxiv.org/pdf/2111.08644#page=6>)

| 指标 | 计分口径 |
| --- | --- |
| [ROC-AUC ↑](<metrics.md#metric-auc>) | 帧级 Micro 与 Macro 分列。测试异常类别和训练类别不重合。 |
| [RBDC ↑](<metrics.md#metric-rbdc>) · [TBDC ↑](<metrics.md#metric-tbdc>) | 区域命中和轨迹覆盖分别评价空间定位与持续检出。 |

<details>
<summary>划分与相关工作</summary>

遵守官方划分及训练／测试异常类别不相交的开放集设置。原始任务允许使用训练异常及像素标注；仅正常训练的变体应单列，不与监督开放集设置混报。

获取 · 作者仓库提供 Google Drive 下载、划分脚本，并明确测试集 ground truth 已发布。 [2026-10-03 核验](<https://github.com/lilygeorgescu/UBnormal>)

相关工作：[STG-NF](<catalog.md#paper-stg-nf>) · [FPDM](<catalog.md#paper-fpdm>) · [Self-Distilled MAE](<catalog.md#paper-sd-mae>) · [FedVAD](<catalog.md#paper-fedvad>) · [STPrompt](<catalog.md#paper-stprompt>)

来源：[1](<https://github.com/lilygeorgescu/UBnormal>)

</details>

---

<a id="dataset-nwpu-campus"></a>

### NWPU Campus

[![CVPR](https://img.shields.io/badge/CVPR-2023-1E90FF)](<https://openaccess.thecvf.com/content/CVPR2023/html/Cao_A_New_Comprehensive_Benchmark_for_Semi-Supervised_Video_Anomaly_Detection_and_CVPR_2023_paper.html>) [![Data](https://img.shields.io/badge/Data-%E4%B8%8B%E8%BD%BD-537A7A)](<https://campusvad.github.io/>)

> 547 段校园视频覆盖 43 场景与 28 类异常，突出同一行为随场景改变正常性的情况，同时支持异常检测与预判。

**标注** · 测试帧级标注 · 异常类别与场景

**评估指标** · [NWPU Campus · 表 3–5](<https://arxiv.org/pdf/2305.13611#page=7>) · [预判窗口](<https://arxiv.org/pdf/2305.13611#page=5>)

| 指标 | 计分口径 |
| --- | --- |
| [ROC-AUC ↑](<metrics.md#metric-auc>) | 检测评当前帧。预判评未来窗口内是否出现异常，按预判时长分别报告。 |

<details>
<summary>划分与相关工作</summary>

采用官方 305 正常训练／242 测试视频划分；场景依赖异常的正常性需结合所在场景判断。异常检测与预判应分别报告任务与评价协议。

获取 · 作者页提供百度网盘和 Google Drive 下载，标示完整视频约 76.6 GB。 [2026-10-03 核验](<https://campusvad.github.io/>)

相关工作：[NWPU Campus](<catalog.md#paper-nwpu-campus-paper>) · [Latent-Space VAA](<catalog.md#paper-scene-dependent-vaa>) · [ADSM](<catalog.md#paper-adsm>)

来源：[1](<https://campusvad.github.io/>) · [2](<https://campusvaa.github.io/>)

</details>

---

<a id="dataset-msad"></a>

### MSAD

[![NeurIPS](https://img.shields.io/badge/NeurIPS-2024-2DB55D)](<https://papers.neurips.cc/paper_files/paper/2024/file/a3c5af1f56fc73eef1ba0f442739f5ca-Paper-Datasets_and_Benchmarks_Track.pdf>) [![Data](https://img.shields.io/badge/Data-%E9%83%A8%E5%88%86%E5%BC%80%E6%94%BE-A87938)](<https://msad-dataset.github.io/>)

> 720 段 RGB 视频覆盖 14 类真实监控场景，包含人体与非人体异常及天气、光照变化，用于评估多场景检测。

**标注** · 视频级异常标签 · 测试帧级标注 · 场景与异常类别

**评估指标** · [MSAD · 正常训练](<https://papers.neurips.cc/paper_files/paper/2024/file/a3c5af1f56fc73eef1ba0f442739f5ca-Paper-Datasets_and_Benchmarks_Track.pdf#page=7>) · [弱监督实验](<https://papers.neurips.cc/paper_files/paper/2024/file/a3c5af1f56fc73eef1ba0f442739f5ca-Paper-Datasets_and_Benchmarks_Track.pdf#page=9>)

| 指标 | 计分口径 |
| --- | --- |
| [ROC-AUC ↑](<metrics.md#metric-auc>) | 仅正常训练的实验报告 Micro 和 Macro，弱监督实验用 Micro。两套划分单列。 |

**使用说明** · 原视频需提交申请并经作者审核；I3D 与 Video-Swin 特征可直接下载。

<details>
<summary>划分与相关工作</summary>

区分官方两种协议：仅正常训练为 360 正常训练，120 正常＋240 异常测试；弱监督为 360 正常＋120 异常训练，120 正常＋120 异常测试，训练仅用视频级标签。

获取 · I3D／Video-Swin 特征提供直接下载；原视频须填写官方申请表并经作者审核。 [2026-10-03 核验](<https://msad-dataset.github.io/>)

相关工作：[PI-VAD](<catalog.md#paper-pi-vad>) · [D²MIL](<catalog.md#paper-d2mil>)

来源：[1](<https://msad-dataset.github.io/>)

</details>

---

<a id="dataset-mula"></a>

### MulA

[![CVPR](https://img.shields.io/badge/CVPR-2026-1E90FF)](<https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_ADSeeker_A_Knowledge-Grounded_Reasoning_Framework_for_Industry_Anomaly_Detection_and_CVPR_2026_paper.html>) [![Data](https://img.shields.io/badge/Data-%E9%A1%B9%E7%9B%AE%E5%85%A5%E5%8F%A3-537A7A)](<https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_ADSeeker_A_Knowledge-Grounded_Reasoning_Framework_for_Industry_Anomaly_Detection_and_CVPR_2026_paper.html>)

> 面向多类型图像异常的缺陷数据，覆盖不同物体类别和缺陷类型，用于检验类型级异常特征。

**标注** · 正常／异常标签 · 物体类别 · 缺陷类型

**资源用途** · 缺陷类型特征用于聚类和生成提示。论文表 1 的图像级 AUROC 来自各目标测试集。 [ADSeeker · \`4](<https://arxiv.org/pdf/2508.03088#page=4>) · [表 1](<https://arxiv.org/pdf/2508.03088#page=6>)

<details>
<summary>划分与相关工作</summary>

区分物体类别和缺陷类型。比较零样本检测时核对训练来源与目标测试集。

相关工作：[ADSeeker](<catalog.md#paper-adseeker>)

来源：[1](<https://openaccess.thecvf.com/content/CVPR2026/papers/Zhang_ADSeeker_A_Knowledge-Grounded_Reasoning_Framework_for_Industry_Anomaly_Detection_and_CVPR_2026_paper.pdf>)

</details>

---

<a id="understanding-data"></a>

## 理解与推理

<a id="dataset-sutd-trafficqa"></a>

### SUTD-TrafficQA

[![CVPR](https://img.shields.io/badge/CVPR-2021-1E90FF)](<https://github.com/sutdcv/SUTD-TrafficQA>) [![Data](https://img.shields.io/badge/Data-%E9%83%A8%E5%88%86%E5%BC%80%E6%94%BE-A87938)](<https://github.com/sutdcv/SUTD-TrafficQA>)

> 10,080 段交通视频与 62,535 组问答，覆盖基本理解、归因、反事实、预测等六类交通推理任务。

**标注** · 基本理解与归因 · 内省与反事实推理 · 事件预测与逆向推理

**评估指标** · [SUTD-TrafficQA · 表 2](<https://arxiv.org/pdf/2103.15538#page=8>)

| 指标 | 计分口径 |
| --- | --- |
| [Accuracy ↑](<metrics.md#metric-accuracy>) | 按题统计答对比例。二选一、四选一的随机基线分别为 50% 和 25%。 |

**使用说明** · 完整数据需向作者申请；覆盖一般交通事件及事故。

<details>
<summary>划分与相关工作</summary>

按官方划分分别评估六类交通问答。数据涵盖一般交通事件与事故，不应把所有问题都视为异常理解评测。仅登记 CMCIR 使用的数据资源，不另收录 2021 年会议论文。

获取 · 样例和代码公开；完整视频与问答需按仓库说明向作者申请。 [2026-10-04 核验](<https://github.com/sutdcv/SUTD-TrafficQA>)

相关工作：[CMCIR](<catalog.md#paper-cmcir>)

来源：[1](<https://github.com/sutdcv/SUTD-TrafficQA>)

</details>

---

<a id="dataset-dota"></a>

### DoTA

[![TPAMI](https://img.shields.io/badge/TPAMI-537A7A?style=flat)](<https://doi.org/10.1109/TPAMI.2022.3150763>) · 2023 [![Data](https://img.shields.io/badge/Data-%E4%B8%8B%E8%BD%BD-537A7A)](<https://github.com/MoonBlvd/Detection-of-Traffic-Anomaly>)

> 4,677 段第一视角驾驶视频，提供异常起止时间、异常对象框及事件类别，支持何时、何处、何种异常的分析。

**标注** · 异常起止时间 · 异常对象边界框 · 异常类别与自车参与标记

**评估指标** · [DoTA · STAUC](<https://arxiv.org/pdf/2004.03044#page=9>)

| 指标 | 计分口径 |
| --- | --- |
| [ROC-AUC ↑](<metrics.md#metric-auc>) | 按帧评价异常排序。 |
| [STAUC ↑](<metrics.md#metric-stauc>) | 命中帧按真实区域内的异常分数占比加权，同时考察时间和位置。 |

**使用说明** · 2020 年预印本已介绍数据；关联期刊论文正式发表于 TPAMI 2023。

[![DoTA：Figure 2：DoTA 数据样例及异常对象框，取自早期作者预印本，不代表 TPAMI 新增方法框架。](../assets/papers/dota-paper.png)](../assets/papers/dota-paper.png)

*Figure 2：DoTA 数据样例及异常对象框，取自早期作者预印本，不代表 TPAMI 新增方法框架。 Yu Yao et al. / DoTA author preprint (2020) · [图片来源](<https://arxiv.org/pdf/2004.03044#page=5>)*

<details>
<summary>划分与相关工作</summary>

按官方训练／测试划分评估视频异常检测；STAUC 同时考虑时间检测与空间定位。数据已在 2020 年作者预印本公开，此处年份采用关联 TPAMI 正式卷期 2023。

获取 · 作者仓库提供视频与标注下载入口，本次未逐包下载。 [2026-10-04 核验](<https://github.com/MoonBlvd/Detection-of-Traffic-Anomaly>)

相关工作：[DoTA](<catalog.md#paper-dota-paper>) · [TTHF](<catalog.md#paper-tthf>)

来源：[1](<https://github.com/MoonBlvd/Detection-of-Traffic-Anomaly>) · [2](<https://arxiv.org/abs/2004.03044>)

</details>

---

<a id="dataset-cuva-dataset"></a>

### CUVA

[![CVPR](https://img.shields.io/badge/CVPR-2024-1E90FF)](<https://openaccess.thecvf.com/content/CVPR2024/html/Du_Uncovering_What_Why_and_How_A_Comprehensive_Benchmark_for_Causation_CVPR_2024_paper.html>) [![Data](https://img.shields.io/badge/Data-%E4%B8%8B%E8%BD%BD-537A7A)](<https://huggingface.co/datasets/fesvhtr/CUVA>) · [Hugging Face](<https://huggingface.co/datasets/fesvhtr/CUVA>)

> 围绕异常事件的经过、原因与后果构建因果理解任务，以人工语言标注连接事件定位、描述和解释。

**标注** · 异常类别与时间边界 · 事件描述 · 原因与后果

**评估指标** · [CUVA · \`5.1](<https://arxiv.org/pdf/2405.00181#page=6>)

| 指标 | 计分口径 |
| --- | --- |
| [MMEval ↑](<metrics.md#metric-mmeval>) | 结合视频，分评异常描述、原因和后果。 |
| [BLEU ↑](<metrics.md#metric-bleu>) · [ROUGE ↑](<metrics.md#metric-rouge>) | 对照参考文本的措辞，独立于因果判断。 |

[![CUVA 论文中的异常视频及因果标注示例](../public/datasets/cuva-dataset.png)](../public/datasets/cuva-dataset.png)

*Hang Du et al. / CUVA · [图片来源](<https://arxiv.org/html/2405.00181v3/dataset_4.png>)*

<details>
<summary>划分与相关工作</summary>

按原论文任务与 MMEval 协议评估；定位、描述和因果解释分别报告。

获取 · 作者仓库提供 Hugging Face 标注加载方法与原始视频分包下载说明。 [2026-12-31 核验](<https://github.com/fesvhtr/CUVA>)

相关工作：[CUVA](<catalog.md#paper-cuva>)

来源：[1](<https://openaccess.thecvf.com/content/CVPR2024/html/Du_Uncovering_What_Why_and_How_A_Comprehensive_Benchmark_for_Causation_CVPR_2024_paper.html>) · [2](<https://github.com/fesvhtr/CUVA>) · [3](<https://arxiv.org/html/2405.00181v3#S3.SS2>) · [4](<https://huggingface.co/datasets/fesvhtr/CUVA>)

</details>

---

<a id="dataset-hawk-dataset"></a>

### HAWK

[![NeurIPS](https://img.shields.io/badge/NeurIPS-2024-2DB55D)](<https://proceedings.neurips.cc/paper_files/paper/2024/hash/fca83589e85cb061631b7ebc5db5d6bd-Abstract-Conference.html>) [![Data](https://img.shields.io/badge/Data-%E4%B8%8B%E8%BD%BD-537A7A)](<https://huggingface.co/datasets/Jiaqi-hkust/hawk>) · [Hugging Face](<https://huggingface.co/datasets/Jiaqi-hkust/hawk>)

> 面向开放场景的视频异常理解资源，提供异常视频语言描述与相关问答，支持描述生成和交互式理解。

**标注** · 异常视频描述 · 异常问答

**评估指标** · [HAWK · 表 1](<https://proceedings.neurips.cc/paper_files/paper/2024/file/fca83589e85cb061631b7ebc5db5d6bd-Paper-Conference.pdf#page=8>)

| 指标 | 计分口径 |
| --- | --- |
| [BLEU ↑](<metrics.md#metric-bleu>) | 描述与问答分别统计 BLEU-1 至 BLEU-4。 |
| [模型评分 ↑](<metrics.md#metric-judge>) | GPT 分别评价合理性、细节和一致性，每项 0–1。 |

[![Hawk 作者发布的开放场景异常理解与问答示例](../public/datasets/hawk-dataset.png)](../public/datasets/hawk-dataset.png)

*开放场景异常问答示例。 Jiaqi Tang et al. / Hawk · [图片来源](<https://raw.githubusercontent.com/jqtangust/hawk/main/figs/motivation1.png>)*

<details>
<summary>划分与相关工作</summary>

遵循作者数据划分，分别检查描述生成与问答表现。

获取 · 作者公开了视频、标注及训练和测试划分。 [2026-12-31 核验](<https://github.com/jqtangust/hawk>)

相关工作：[HAWK](<catalog.md#paper-hawk>)

来源：[1](<https://proceedings.neurips.cc/paper_files/paper/2024/hash/fca83589e85cb061631b7ebc5db5d6bd-Abstract-Conference.html>) · [2](<https://github.com/jqtangust/hawk>) · [3](<https://huggingface.co/datasets/Jiaqi-hkust/hawk>)

</details>

---

<a id="dataset-mm-au"></a>

### MM-AU

[![CVPR](https://img.shields.io/badge/CVPR-2024-1E90FF)](<https://openaccess.thecvf.com/content/CVPR2024/html/Fang_Abductive_Ego-View_Accident_Video_Understanding_for_Safe_Driving_Perception_CVPR_2024_paper.html>) [![Data](https://img.shields.io/badge/Data-%E4%B8%8B%E8%BD%BD-537A7A)](<https://huggingface.co/datasets/JeffreyChou/MM-AU>) · [Hugging Face](<https://huggingface.co/datasets/JeffreyChou/MM-AU>)

> 面向驾驶事故理解的多模态基准，包含 11,727 段事故视频及对齐文本、对象框和事故原因问答。

**标注** · 事故类别与对象框 · 时序对齐描述 · 原因与预防建议

**评估指标** · [AdVersa-SD · 任务评测](<https://arxiv.org/pdf/2403.00436#page=6>)

| 指标 | 计分口径 |
| --- | --- |
| [Accuracy ↑](<metrics.md#metric-accuracy>) | 事故原因选择题按答对比例计分。 |
| [AP ↑](<metrics.md#metric-ap>) | 对象检测报告 AP50 和平均召回率 AR，评价目标框。 |
| [FVD ↓](<metrics.md#metric-fvd>) | 生成视频比较特征分布，另用 CLIP 评价文本与画面的对齐。 |

<details>
<summary>划分与相关工作</summary>

按任务区分对象检测、事故原因问答、近事故场景恢复与预测。

获取 · 作者提供 CAP、DADA 视频分卷、文本标注表和目标检测数据。 [2026-12-31 核验](<https://github.com/aminKMT/MM-AU-Accident-Video>)

相关工作：[ADVersa](<catalog.md#paper-adversa>) · [AdVersa-SD](<catalog.md#paper-adversa-sd>)

来源：[1](<https://openaccess.thecvf.com/content/CVPR2024/html/Fang_Abductive_Ego-View_Accident_Video_Understanding_for_Safe_Driving_Perception_CVPR_2024_paper.html>) · [2](<https://engagedscholarship.csuohio.edu/enece_facpub/533/>) · [3](<https://github.com/aminKMT/MM-AU-Accident-Video>) · [4](<https://huggingface.co/datasets/JeffreyChou/MM-AU>)

</details>

---

<a id="dataset-uca"></a>

### UCA

[![CVPR](https://img.shields.io/badge/CVPR-2024-1E90FF)](<https://openaccess.thecvf.com/content/CVPR2024/html/Yuan_Towards_Surveillance_Video-and-Language_Understanding_New_Dataset_Baselines_and_Challenges_CVPR_2024_paper.html>) [![Data](https://img.shields.io/badge/Data-%E4%B8%8B%E8%BD%BD-537A7A)](<https://github.com/jia-wang-11/Surveillance-Video-Understanding-dataSet>)

> 为 UCF-Crime 中的 1,854 段视频补充事件语句与时间边界，支持语言时序定位、视频描述和密集描述。

**标注** · 事件描述 · 句子起止时间

**评估指标** · [UCA · 定位与描述](<https://arxiv.org/pdf/2309.13925#page=5>) · [多模态检测](<https://arxiv.org/pdf/2309.13925#page=7>)

| 指标 | 计分口径 |
| --- | --- |
| [R@K, IoU≥τ ↑](<metrics.md#metric-rk-iou>) | 语言定位看前 1 或 5 段能否命中，IoU 门槛为 0.3、0.5、0.7。 |
| [BLEU ↑](<metrics.md#metric-bleu>) · [METEOR ↑](<metrics.md#metric-meteor>) · [ROUGE ↑](<metrics.md#metric-rouge>) · [CIDEr ↑](<metrics.md#metric-cider>) | 视频描述对照参考句，ROUGE 使用 L 版。 |
| [ROC-AUC ↑](<metrics.md#metric-auc>) | 多模态检测先拼接所有测试帧，再计算帧级 AUC。 |

[![UCA 官方仓库展示的细粒度事件语句与对应时间段](../public/datasets/uca.jpg)](../public/datasets/uca.jpg)

*Tongtong Yuan et al. / UCA · [图片来源](<https://github.com/jia-wang-11/Surveillance-Video-Understanding-dataSet>)*

<details>
<summary>划分与相关工作</summary>

使用作者训练、验证、测试划分；分别报告语言时序定位、视频描述、密集描述与多模态异常检测。

获取 · 作者仓库公开 UCF Annotation 中的文本与 JSON 标注及划分；原视频按 README 从 UCF-Crime 另行下载。 [2026-10-03 核验](<https://github.com/jia-wang-11/Surveillance-Video-Understanding-dataSet>)

基础数据：[UCF-Crime](<#dataset-ucf-crime>)

相关工作：[UCA](<catalog.md#paper-uca-paper>)

来源：[1](<https://openaccess.thecvf.com/content/CVPR2024/html/Yuan_Towards_Surveillance_Video-and-Language_Understanding_New_Dataset_Baselines_and_Challenges_CVPR_2024_paper.html>) · [2](<https://github.com/jia-wang-11/Surveillance-Video-Understanding-dataSet>)

</details>

---

<a id="dataset-a2seek-data"></a>

### A2Seek

[![NeurIPS](https://img.shields.io/badge/NeurIPS-2025-2DB55D)](<https://proceedings.neurips.cc/paper_files/paper/2025/hash/de02de513503962e1d21035ab50ce661-Abstract-Datasets_and_Benchmarks_Track.html>) [![Data](https://img.shields.io/badge/Data-%E4%B8%8B%E8%BD%BD-537A7A)](<https://huggingface.co/datasets/tiu2mo/A2Seek>) · [Hugging Face](<https://huggingface.co/datasets/tiu2mo/A2Seek>) · [视频](<https://huggingface.co/datasets/tiu2mo/A2Seek-Videos>)

> 航拍异常理解，含异常类别、帧级时间戳、区域框和自然语言解释。

**标注** · 异常类别与时间戳 · 区域边界框 · 自然语言解释

**评估指标** · [A2Seek · 表 3](<https://proceedings.neurips.cc/paper_files/paper/2025/file/de02de513503962e1d21035ab50ce661-Paper-Datasets_and_Benchmarks_Track.pdf#page=8>) · [评测代码](<https://github.com/2-mo/A2Seek/blob/17a6378ba323ffd1d02dc853ad9cb361be184429/src/a2seek/table3.py#L74-L105>) · [计分说明](<https://github.com/2-mo/A2Seek/blob/17a6378ba323ffd1d02dc853ad9cb361be184429/README.md#5-reproduce-table-3>)

| 指标 | 计分口径 |
| --- | --- |
| [APc ↑](<metrics.md#metric-a2-apc>) | 取首个预测类别的准确率，含正常类。合并 ID 与 OOD 后，10 个场景等权平均。 |
| [mIoU ↑](<metrics.md#metric-miou>) | 只用 ID。首个预测框与首个真值框算交并比，先在场景内平均，再按场景等权。 |
| [AP@τ ↑](<metrics.md#metric-a2-hit>) | 只用 ID，按样本算首框 IoU 达标率。漏框计零，排除无有效真值框的样本。 |
| [BLEU ↑](<metrics.md#metric-bleu>) · [METEOR ↑](<metrics.md#metric-meteor>) · [ROUGE ↑](<metrics.md#metric-rouge>) · [CIDEr ↑](<metrics.md#metric-cider>) | 生成描述与参考文本的相似度。 |

[![A2Seek / A2Seek-R1：航拍异常理解基准的任务、场景与标注概览。](../assets/papers/a2seek.png)](../assets/papers/a2seek.png)

*数据统计与方法综合概览。 Mo, Mengjingcheng et al. / A2Seek / A2Seek-R1 · [图片来源](<https://2-mo.github.io/A2Seek/static/images/carousel1.png>)*

<details>
<summary>划分与相关工作</summary>

验证集用于分布内评测（ID），测试集用于分布外评测（OOD）。分类和定位使用的划分不同。

获取 · 主库含图像、逐帧标注和数据划分。视频库另列 542 个 MP4 文件。 [2026-12-31 核验](<https://github.com/2-mo/A2Seek>)

相关工作：[A2Seek](<catalog.md#paper-a2seek>)

来源：[1](<https://proceedings.neurips.cc/paper_files/paper/2025/hash/de02de513503962e1d21035ab50ce661-Abstract-Datasets_and_Benchmarks_Track.html>) · [2](<https://2-mo.github.io/A2Seek/>) · [3](<https://huggingface.co/datasets/tiu2mo/A2Seek>) · [4](<https://huggingface.co/datasets/tiu2mo/A2Seek-Videos>) · [5](<https://github.com/2-mo/A2Seek>)

</details>

---

<a id="dataset-anomaly-instruct-125k"></a>

### Anomaly-Instruct-125k

[![CVPR](https://img.shields.io/badge/CVPR-2025-1E90FF)](<https://openaccess.thecvf.com/content/CVPR2025/papers/Xu_Towards_Zero-Shot_Anomaly_Detection_and_Reasoning_with_Multimodal_Large_Language_CVPR_2025_paper.pdf>) [![Data](https://img.shields.io/badge/Data-%E4%B8%8B%E8%BD%BD-537A7A)](<https://xujiacong.github.io/Anomaly-OV/>)

> Anomaly-OV 的视觉异常指令数据，包含异常描述、可能原因与改进建议，整合现有视觉数据和 WebAD 图像。

**标注** · 多轮异常问答 · 细粒度缺陷描述 · 可能原因与改进建议

**资源用途** · 指令微调数据。检测和推理的测试结果见 VisA-D&R 等评测集。 [Anomaly-OV · 训练设置](<https://arxiv.org/pdf/2502.07601#page=7>)

<details>
<summary>划分与相关工作</summary>

用于异常专家与指令微调；按论文设置隔离目标评测数据，不将零样本推理理解为无训练。

获取 · 作者项目提供训练资源下载清单，仓库提供数据配置与训练脚本；未逐包下载。 [2026-10-03 核验](<https://xujiacong.github.io/Anomaly-OV/>)

相关工作：[Anomaly-OV](<catalog.md#paper-anomaly-ov>)

来源：[1](<https://openaccess.thecvf.com/content/CVPR2025/papers/Xu_Towards_Zero-Shot_Anomaly_Detection_and_Reasoning_with_Multimodal_Large_Language_CVPR_2025_paper.pdf>) · [2](<https://xujiacong.github.io/Anomaly-OV/>)

</details>

---

<a id="dataset-av-tau"></a>

### AV-TAU

[![CVPR](https://img.shields.io/badge/CVPR-2025-1E90FF)](<https://openaccess.thecvf.com/content/CVPR2025/papers/Xing_EchoTraffic_Enhancing_Traffic_Anomaly_Understanding_with_Audio-Visual_Insights_CVPR_2025_paper.pdf>) [![Data](https://img.shields.io/badge/Data-%E9%9C%80%E6%8E%88%E6%9D%83-61638C)](<https://huggingface.co/datasets/harryhsing/AV-TAU>)

> 29,865 段音视频交通异常片段与 149,325 组问答，覆盖事件描述、原因、异常时段、预防和响应。

**标注** · 五任务问答 · 异常起止时段 · 原因及预防／响应建议

**评估指标** · [EchoTraffic · 表 2](<https://openaccess.thecvf.com/content/CVPR2025/papers/Xing_EchoTraffic_Enhancing_Traffic_Anomaly_Understanding_with_Audio-Visual_Insights_CVPR_2025_paper.pdf#page=7>)

| 指标 | 计分口径 |
| --- | --- |
| [BLEU ↑](<metrics.md#metric-bleu>) · [ROUGE ↑](<metrics.md#metric-rouge>) · [MoverScore ↑](<metrics.md#metric-moverscore>) · [BERTScore ↑](<metrics.md#metric-bertscore>) | 五项任务分别比较生成回答和参考文本。 |
| [模型评分 ↑](<metrics.md#metric-judge>) | GPT-Eval 由 GPT-4o 对照问题与参考答案评分。 |

<details>
<summary>划分与相关工作</summary>

沿用论文训练／测试划分，按五项任务分别评估；预防与响应建议属于事后理解任务，不直接作为提前预测结果。

获取 · 需签署学术使用协议，发送给作者并在 Hugging Face 申请访问。 [2026-12-31 核验](<https://huggingface.co/datasets/harryhsing/AV-TAU>)

相关工作：[EchoTraffic](<catalog.md#paper-echotraffic>)

来源：[1](<https://openaccess.thecvf.com/content/CVPR2025/papers/Xing_EchoTraffic_Enhancing_Traffic_Anomaly_Understanding_with_Audio-Visual_Insights_CVPR_2025_paper.pdf>) · [2](<https://huggingface.co/datasets/harryhsing/AV-TAU>)

</details>

---

<a id="dataset-black-swan-suite"></a>

### BlackSwanSuite

[![CVPR](https://img.shields.io/badge/CVPR-2025-1E90FF)](<https://openaccess.thecvf.com/content/CVPR2025/html/Chinchure_Black_Swan_Abductive_and_Defeasible_Video_Reasoning_in_Unpredictable_Events_CVPR_2025_paper.html>) [![Data](https://img.shields.io/badge/Data-%E9%9C%80%E6%8E%88%E6%9D%83-61638C)](<https://huggingface.co/collections/UBC-ViL/black-swan-abductive-and-defeasible-reasoning>) · [Hugging Face](<https://huggingface.co/collections/UBC-ViL/black-swan-abductive-and-defeasible-reasoning>)

> 包含 1,655 段意外事件视频，构建预测、缺失事件溯因与新证据下假设修正任务。

**标注** · 事件前／中／后片段 · 选择题 · 生成式问答 · 是非题

**评估指标** · [BlackSwanSuite · \`5.1](<https://arxiv.org/pdf/2412.05725#page=5>)

| 指标 | 计分口径 |
| --- | --- |
| [Accuracy ↑](<metrics.md#metric-accuracy>) | 选择题和判断题分别算准确率，区分三种可见时段。 |
| [模型评分 ↑](<metrics.md#metric-judge>) | 生成题的 LLM-Match 平均各回答配对分。CLIP 则取最佳配对，另有人评。 |

<details>
<summary>划分与相关工作</summary>

Forecaster 仅见事件前，Detective 见前后片段，Reporter 见完整视频；分别报告各任务和问题格式表现。

获取 · 选择、判断和生成三种题型分库发布，需登录 Hugging Face 并接受访问条件。 [2026-12-31 核验](<https://huggingface.co/datasets/UBC-ViL/BlackSwanSuite-MCQ>)

相关工作：[Black Swan](<catalog.md#paper-black-swan>)

来源：[1](<https://openaccess.thecvf.com/content/CVPR2025/papers/Chinchure_Black_Swan_Abductive_and_Defeasible_Video_Reasoning_in_Unpredictable_Events_CVPR_2025_paper.pdf>) · [2](<https://blackswan.cs.ubc.ca/>) · [3](<https://huggingface.co/collections/UBC-ViL/black-swan-abductive-and-defeasible-reasoning>) · [4](<https://huggingface.co/datasets/UBC-ViL/BlackSwanSuite-MCQ>) · [5](<https://huggingface.co/datasets/UBC-ViL/BlackSwanSuite-YN>) · [6](<https://huggingface.co/datasets/UBC-ViL/BlackSwanSuite-Gen>)

</details>

---

<a id="dataset-hivau-70k"></a>

### HIVAU-70k

[![CVPR](https://img.shields.io/badge/CVPR-2025-1E90FF)](<https://openaccess.thecvf.com/content/CVPR2025/html/Zhang_Holmes-VAU_Towards_Long-term_Video_Anomaly_Understanding_at_Any_Granularity_CVPR_2025_paper.html>) [![Data](https://img.shields.io/badge/Data-%E4%B8%8B%E8%BD%BD-537A7A)](<https://github.com/pipixin321/HolmesVAU/tree/master/HIVAU-70k>)

> 在 UCF-Crime 与 XD-Violence 上构建片段、事件、视频三级异常指令，覆盖局部描述、事件分析和全局总结。

**标注** · 片段字幕 · 事件判断与分析 · 视频总结

**评估指标** · [Holmes-VAU · 表 1–2](<https://arxiv.org/pdf/2412.06171#page=6>)

| 指标 | 计分口径 |
| --- | --- |
| [BLEU ↑](<metrics.md#metric-bleu>) · [CIDEr ↑](<metrics.md#metric-cider>) · [METEOR ↑](<metrics.md#metric-meteor>) · [ROUGE ↑](<metrics.md#metric-rouge>) | 分别比较片段、事件和整段视频的推理文本。 |
| [ROC-AUC ↑](<metrics.md#metric-auc>) · [AP ↑](<metrics.md#metric-ap>) | Holmes-VAU 检测表按视频计分。UCF-Crime 报 AUC，XD-Violence 报 AP。 |

[![HIVAU-70k 片段、事件和视频三级异常理解示例](../public/datasets/hivau-70k.png)](../public/datasets/hivau-70k.png)

*多粒度标注与方法概览。 Huaxin Zhang et al. / Holmes-VAU · [图片来源](<https://raw.githubusercontent.com/pipixin321/HolmesVAU/master/assets/teaser.png>)*

<details>
<summary>划分与相关工作</summary>

区分时间粒度与任务类型；数据构建包含模型生成与人工复核。

获取 · HIVAU-70k/instruction 已公开训练与测试 JSONL，raw\_annotations 提供标注；原视频需从 UCF-Crime 和 XD-Violence 另行获取。 [2026-10-03 核验](<https://github.com/pipixin321/HolmesVAU/tree/master/HIVAU-70k>)

基础数据：[UCF-Crime](<#dataset-ucf-crime>) · [XD-Violence](<#dataset-xd-violence>)

相关工作：[Holmes-VAU](<catalog.md#paper-holmes-vau>) · [TargetVAU](<catalog.md#paper-targetvau>)

来源：[1](<https://openaccess.thecvf.com/content/CVPR2025/html/Zhang_Holmes-VAU_Towards_Long-term_Video_Anomaly_Understanding_at_Any_Granularity_CVPR_2025_paper.html>) · [2](<https://github.com/pipixin321/HolmesVAU>) · [3](<https://github.com/pipixin321/HolmesVAU/tree/master/HIVAU-70k>)

</details>

---

<a id="dataset-mmad-data"></a>

### MMAD

[![ICLR](https://img.shields.io/badge/ICLR-2025-4B0082)](<https://proceedings.iclr.cc/paper_files/paper/2025/file/d91ffbe9c126765755ff52d36b715683-Paper-Conference.pdf>) [![Data](https://img.shields.io/badge/Data-%E4%B8%8B%E8%BD%BD-537A7A)](<https://huggingface.co/datasets/jiang-cc/MMAD>)

> 在 8,366 张工业图像上构建 39,672 个问题，覆盖异常判别、缺陷分类／定位／描述／分析与物体分类／分析七项任务。

**标注** · 多项选择问答 · 缺陷位置与外观 · 缺陷影响及物体知识

**评估指标** · [MMAD · 表 2](<https://proceedings.iclr.cc/paper_files/paper/2025/file/d91ffbe9c126765755ff52d36b715683-Paper-Conference.pdf#page=7>) · [附录 A.7](<https://proceedings.iclr.cc/paper_files/paper/2025/file/d91ffbe9c126765755ff52d36b715683-Paper-Conference.pdf#page=18>)

| 指标 | 计分口径 |
| --- | --- |
| [Accuracy ↑](<metrics.md#metric-accuracy>) | 七项任务分列。异常判断先算正常和异常两类的准确率，再等权平均。 |
| [Precision ↑](<metrics.md#metric-precision>) · [Recall ↑](<metrics.md#metric-recall>) · [F1 ↑](<metrics.md#metric-f1>) | 附录对异常判断补充精确率、召回率和 F1。 |

[![MMAD 七项任务的图像与多项选择问答示例。](../assets/papers/mmad.png)](../assets/papers/mmad.png)

*MMAD 七项任务的图像与多项选择问答示例。原文 Figure 2。 Jiang, Xi et al. / MMAD · [图片来源](<https://proceedings.iclr.cc/paper_files/paper/2025/file/d91ffbe9c126765755ff52d36b715683-Paper-Conference.pdf#page=3>)*

<details>
<summary>划分与相关工作</summary>

按七项任务分别报告准确率；核对正常参照数量、领域知识上下文及训练／测试使用设置。

获取 · 作者仓库与 Hugging Face 提供数据、评测代码与领域知识文件。 [2026-12-31 核验](<https://huggingface.co/datasets/jiang-cc/MMAD>)

相关工作：[JUDO](<catalog.md#paper-judo>) · [MMAD](<catalog.md#paper-mmad>) · [ADSeeker](<catalog.md#paper-adseeker>)

来源：[1](<https://proceedings.iclr.cc/paper_files/paper/2025/file/d91ffbe9c126765755ff52d36b715683-Paper-Conference.pdf>) · [2](<https://huggingface.co/datasets/jiang-cc/MMAD>)

</details>

---

<a id="dataset-phys-ad-data"></a>

### Phys-AD

[![CVPR](https://img.shields.io/badge/CVPR-2025-1E90FF)](<https://openaccess.thecvf.com/content/CVPR2025/papers/Li_Towards_Visual_Discrimination_and_Reasoning_of_Real-World_Physical_Dynamics_Physics-Grounded_CVPR_2025_paper.pdf>) [![Data](https://img.shields.io/badge/Data-%E4%B8%8B%E8%BD%BD-537A7A)](<https://huggingface.co/datasets/guoliz/Phys-AD>)

> 以机械臂与电机和 22 类真实物体交互的视频检验物理异常判断、现象描述与原因解释。

**标注** · 正常／异常及缺陷类型 · 物理现象描述 · 异常原因解释

**评估指标** · [Phys-AD · \`4.3](<https://arxiv.org/pdf/2503.03562#page=7>)

| 指标 | 计分口径 |
| --- | --- |
| [ROC-AUC ↑](<metrics.md#metric-auc>) · [AP ↑](<metrics.md#metric-ap>) · [Accuracy ↑](<metrics.md#metric-accuracy>) | 每段视频一次判断。分别看排序、正类检出和分类准确率。 |
| [PAEval ↑](<metrics.md#metric-paeval>) | 除分类外，分别评价对物理现象的描述和对异常原因的解释。 |

**使用说明** · 论文统计为 6,434 段，项目页列 6,359 段；复现请以实际下载版本及划分清单为准。

[![Phys-AD 的物体、交互动作与正常／异常动态示例。](../assets/papers/phys-ad.png)](../assets/papers/phys-ad.png)

*Phys-AD 的物体、交互动作与正常／异常动态示例。原文 Figure 1。 Li, Wenqiao et al. / Phys-AD · [图片来源](<https://openaccess.thecvf.com/content/CVPR2025/papers/Li_Towards_Visual_Discrimination_and_Reasoning_of_Real-World_Physical_Dynamics_Physics-Grounded_CVPR_2025_paper.pdf#page=1>)*

<details>
<summary>划分与相关工作</summary>

区分无监督、弱监督与视频理解设置；按发布划分评估检测及 PAEval 描述／解释分数。

获取 · 作者在 Hugging Face 分包提供视频数据。 [2026-12-31 核验](<https://huggingface.co/datasets/guoliz/Phys-AD>)

相关工作：[O-VAD](<catalog.md#paper-o-vad>) · [Phys-AD](<catalog.md#paper-phys-ad>)

来源：[1](<https://openaccess.thecvf.com/content/CVPR2025/papers/Li_Towards_Visual_Discrimination_and_Reasoning_of_Real-World_Physical_Dynamics_Physics-Grounded_CVPR_2025_paper.pdf>) · [2](<https://huggingface.co/datasets/guoliz/Phys-AD>)

</details>

---

<a id="dataset-vad-reasoning"></a>

### Vad-Reasoning

[![NeurIPS](https://img.shields.io/badge/NeurIPS-2025-2DB55D)](<https://proceedings.neurips.cc/paper_files/paper/2025/hash/abccc325c84dedf23dbe8de3f686c733-Abstract-Conference.html>) [![Data](https://img.shields.io/badge/Data-%E4%B8%8B%E8%BD%BD-537A7A)](<https://huggingface.co/datasets/wbfwonderful/Vad-R1>) · [Hugging Face](<https://huggingface.co/datasets/wbfwonderful/Vad-R1>)

> 为既有异常视频增加从感知到认知的结构化推理，分别提供用于监督微调的推理文本与强化学习的弱标签。

**标注** · 结构化推理与异常判断 · 异常类型与时间边界 · RL 视频级弱标签

**评估指标** · [Vad-R1 · 表 3](<https://proceedings.neurips.cc/paper_files/paper/2025/file/abccc325c84dedf23dbe8de3f686c733-Paper-Conference.pdf#page=7>)

| 指标 | 计分口径 |
| --- | --- |
| [Accuracy ↑](<metrics.md#metric-accuracy>) · [Precision ↑](<metrics.md#metric-precision>) · [Recall ↑](<metrics.md#metric-recall>) · [F1 ↑](<metrics.md#metric-f1>) | 异常分类同时看正确率、误报和漏报。 |
| [mIoU ↑](<metrics.md#metric-miou>) · [R@τ ↑](<metrics.md#metric-r-iou>) | 时间定位对比预测区间和标注区间，再看各阈值下的召回。 |
| [BLEU ↑](<metrics.md#metric-bleu>) · [METEOR ↑](<metrics.md#metric-meteor>) · [ROUGE ↑](<metrics.md#metric-rouge>) · [模型评分 ↑](<metrics.md#metric-judge>) | 分别评价推理文本的词面重合与评委打分。 |

[![Vad-Reasoning 官方仓库中的视频、推理过程与最终答案标注示例](../public/datasets/vad-reasoning.png)](../public/datasets/vad-reasoning.png)

*Chao Huang, Benfeng Wang et al. / Vad-R1 · [图片来源](<https://raw.githubusercontent.com/wbfwonderful/Vad-R1/main/images/data-example.png>)*

<details>
<summary>划分与相关工作</summary>

分别使用 Vad-Reasoning-SFT 的训练／测试划分与 Vad-Reasoning-RL；SFT 含推理文本，RL 仅有视频级弱标签。

获取 · 作者仓库提供 Hugging Face 数据入口与 JSONL 说明，区分 SFT 的推理文本和 RL 的视频级弱标签。 [2026-12-31 核验](<https://github.com/wbfwonderful/Vad-R1>)

基础数据：[UCF-Crime](<#dataset-ucf-crime>)

相关工作：[Vad-R1](<catalog.md#paper-vad-r1>)

来源：[1](<https://proceedings.neurips.cc/paper_files/paper/2025/hash/abccc325c84dedf23dbe8de3f686c733-Abstract-Conference.html>) · [2](<https://github.com/wbfwonderful/Vad-R1>) · [3](<https://huggingface.co/datasets/wbfwonderful/Vad-R1>)

</details>

---

<a id="dataset-vane-bench-data"></a>

### VANE-Bench

[![NAACL Findings](https://img.shields.io/badge/NAACL_Findings-2025-537A7A)](<https://aclanthology.org/2025.findings-naacl.171/>) [![Data](https://img.shields.io/badge/Data-%E4%B8%8B%E8%BD%BD-537A7A)](<https://huggingface.co/datasets/rohit901/VANE-Bench>) · [Hugging Face](<https://huggingface.co/datasets/rohit901/VANE-Bench>)

> 通过异常问答评测合成视频的不一致性与真实视频异常，将不同视频来源纳入检测和定位任务。

**标注** · 异常类别 · 异常问答

**评估指标** · [VANE-Bench · \`4](<https://aclanthology.org/2025.findings-naacl.171.pdf#page=7>)

| 指标 | 计分口径 |
| --- | --- |
| [Accuracy ↑](<metrics.md#metric-accuracy>) | 逐题计分，正确为 1，错误和幻觉回答为 0。按视频来源分列。 |

[![VANE-Bench：VANE-Bench 的视频异常评测与问答构建流程。](../assets/papers/vane-bench.png)](../assets/papers/vane-bench.png)

*Gani, Hanan et al. / VANE-Bench · [图片来源](<https://github.com/rohit901/VANE-Bench/raw/main/assets/Main_VANE-Bench%20Flow_v7.png?raw=true>)*

<details>
<summary>划分与相关工作</summary>

合成与真实视频子集分别统计。答题正确率与逐帧检测分数衡量不同任务。

获取 · 作者公开了 VQA\_Data.zip 和两个 Parquet 分片。 [2026-12-31 核验](<https://github.com/rohit901/VANE-Bench>)

相关工作：[VANE-Bench](<catalog.md#paper-vane-bench>)

来源：[1](<https://aclanthology.org/2025.findings-naacl.171/>) · [2](<https://github.com/rohit901/VANE-Bench>) · [3](<https://huggingface.co/datasets/rohit901/VANE-Bench>)

</details>

---

<a id="dataset-visa-dr"></a>

### VisA-D&R

[![CVPR](https://img.shields.io/badge/CVPR-2025-1E90FF)](<https://openaccess.thecvf.com/content/CVPR2025/papers/Xu_Towards_Zero-Shot_Anomaly_Detection_and_Reasoning_with_Multimodal_Large_Language_CVPR_2025_paper.pdf>) [![Data](https://img.shields.io/badge/Data-%E4%B8%8B%E8%BD%BD-537A7A)](<https://xujiacong.github.io/Anomaly-OV/>)

> 由 VisA 的 10 类物体构建检测与推理评测，包含 761 个正常样本和 1,000 个异常样本及人工复核的异常问答。

**标注** · 正常／异常回答 · 缺陷描述 · 可能原因与改进建议

**评估指标** · [Anomaly-OV · 表 4](<https://arxiv.org/pdf/2502.07601#page=8>)

| 指标 | 计分口径 |
| --- | --- |
| [Accuracy ↑](<metrics.md#metric-accuracy>) · [Precision ↑](<metrics.md#metric-precision>) · [Recall ↑](<metrics.md#metric-recall>) · [F1 ↑](<metrics.md#metric-f1>) | 单词回答用于判断是否存在异常。 |
| [ROUGE ↑](<metrics.md#metric-rouge>) · [SBERT ↑](<metrics.md#metric-sbert>) · [模型评分 ↑](<metrics.md#metric-judge>) | 缺陷描述看 ROUGE-L、SBERT 与 GPT-Score。复杂推理另报后两项。 |

<details>
<summary>划分与相关工作</summary>

检测使用准确率／精确率／召回率／F1；描述与复杂推理使用 ROUGE-L、SBERT 和 GPT-Score 分别评估。

获取 · 作者项目提供 Benchmark 下载入口，仓库提供独立检测与推理评测脚本；未下载整包。 [2026-10-03 核验](<https://xujiacong.github.io/Anomaly-OV/>)

相关工作：[Anomaly-OV](<catalog.md#paper-anomaly-ov>)

来源：[1](<https://openaccess.thecvf.com/content/CVPR2025/papers/Xu_Towards_Zero-Shot_Anomaly_Detection_and_Reasoning_with_Multimodal_Large_Language_CVPR_2025_paper.pdf>) · [2](<https://xujiacong.github.io/Anomaly-OV/>)

</details>

---

<a id="dataset-cuebench-data"></a>

### CueBench

[![AAAI](https://img.shields.io/badge/AAAI-2026-000080)](<https://ojs.aaai.org/index.php/AAAI/article/view/38209>) [![Data](https://img.shields.io/badge/Data-%E4%B8%8B%E8%BD%BD-537A7A)](<https://huggingface.co/datasets/CueBench/CueBench/tree/main>)

> 以场景与属性组织条件性和绝对异常，检验同一行为在不同上下文中的正常性，并覆盖识别、定位、检测与预判。

**标注** · 条件性／绝对异常 · 场景与属性层级 · 任务标注与推理

**评估指标** · [CueBench · 式 2–4](<https://ojs.aaai.org/index.php/AAAI/article/download/38209/42171#page=4>)

| 指标 | 计分口径 |
| --- | --- |
| [F1 ↑](<metrics.md#metric-f1>) | 检查结构化答案的字段是否齐全。内容另算语义及层级匹配分。 |
| [tIoU ↑](<metrics.md#metric-tiou>) | 时间定位和检测看预测时段与真值的重叠。 |

[![CueBench 统一上下文异常评测框架及任务示例](../assets/papers/cuebench.png)](../assets/papers/cuebench.png)

*Yu, Yating et al. / CueBench · [图片来源](<https://arxiv.org/html/2511.00613v1/evaluation_fig.png>)*

<details>
<summary>划分与相关工作</summary>

分别报告识别、时序定位、检测和预判；按场景／属性分析条件性异常。官方 Hugging Face 已提供训练、测试、推理标注与视频文件。

获取 · 官方仓库公开 train、test、videos 目录，以及 train\_cue\_reason.json 和 test\_cue\_reason.json。 [2026-12-31 核验](<https://huggingface.co/datasets/CueBench/CueBench/tree/main>)

相关工作：[CueBench / Cue-R1](<catalog.md#paper-cuebench>) · [CORE-VAD](<catalog.md#paper-core-vad>)

来源：[1](<https://ojs.aaai.org/index.php/AAAI/article/view/38209>) · [2](<https://huggingface.co/datasets/CueBench/CueBench>) · [3](<https://huggingface.co/datasets/CueBench/CueBench/tree/main>)

</details>

---

<a id="dataset-ecva"></a>

### ECVA

[![IJCV](https://img.shields.io/badge/IJCV-537A7A?style=flat)](<https://link.springer.com/article/10.1007/s11263-026-02983-0>) · 2026 [![Data](https://img.shields.io/badge/Data-%E4%B8%8B%E8%BD%BD-537A7A)](<https://github.com/Dulpy/ECVA>)

> 扩展 CUVA 的异常因果理解体系，以事件描述、原因、后果和关键证据重要性曲线支持更细致的解释评估。

**标注** · 异常类别与时间边界 · 事件及因果描述 · 证据重要性曲线

**评估指标** · [ECVA · 图 6、式 13–14](<https://arxiv.org/pdf/2412.07183#page=8>)

| 指标 | 计分口径 |
| --- | --- |
| [AnomEval ↑](<metrics.md#metric-anomeval>) | 分评推理、一致性与幻觉。移除关键帧后回答仍高度一致会被扣分。 |

[![ECVA 论文中异常因果理解的挑战与视频样例](../public/datasets/ecva.png)](../public/datasets/ecva.png)

*Hang Du et al. / ECVA · [图片来源](<https://arxiv.org/html/2412.07183v1/challenge_v7.png>)*

<details>
<summary>划分与相关工作</summary>

按作者发布版本分别评估描述、原因和后果；AnomEval 检查推理、回答一致性与幻觉，避免与 CUVA 的 MMEval 混用。

获取 · 作者仓库列出视频及标注的 ModelScope 获取入口；按发布版本使用。 [2026-10-03 核验](<https://github.com/Dulpy/ECVA>)

相关工作：[ECVA / AnomShield](<catalog.md#paper-ecva-anomshield>)

来源：[1](<https://link.springer.com/article/10.1007/s11263-026-02983-0>) · [2](<https://arxiv.org/abs/2412.07183>) · [3](<https://github.com/Dulpy/ECVA>) · [4](<https://www.modelscope.cn/datasets/gouchenyi/ECVA/files>) · [5](<https://arxiv.org/html/2412.07183v1#S3.SS2>)

</details>

---

<a id="dataset-expert-ad"></a>

### Expert-AD

[![AAAI](https://img.shields.io/badge/AAAI-2026-000080)](<https://ojs.aaai.org/index.php/AAAI/article/view/37588>) [![Data](https://img.shields.io/badge/Data-%E9%9C%80%E6%8E%88%E6%9D%83-61638C)](<https://huggingface.co/datasets/yanhui01/Expert-AD>) · [Hugging Face](<https://huggingface.co/datasets/yanhui01/Expert-AD>)

> 从工业异常图像构建带正常性、缺陷类型、位置和推理内容的训练数据，用于感知激活微调。

**标注** · 异常判断 · 缺陷类型 · 位置 · 思维链

**资源用途** · PA-SFT 的训练数据。跨数据集准确率和训练奖励分开记录。 [IAD-R1 · PA-SFT](<https://ojs.aaai.org/index.php/AAAI/article/download/37588/41550#page=4>)

<details>
<summary>划分与相关工作</summary>

作为 PA-SFT 训练数据；训练和跨数据集测试分别统计，不把结构化匹配奖励视作独立因果解释评分。

获取 · 需登录 Hugging Face 并申请访问。作者另有修订版描述，复现时核对版本。 [2026-12-31 核验](<https://huggingface.co/datasets/yanhui01/Expert-AD>)

相关工作：[IAD-R1](<catalog.md#paper-iad-r1>)

来源：[1](<https://ojs.aaai.org/index.php/AAAI/article/download/37588/41550>) · [2](<https://github.com/Yanhui-Lee/IAD-R1>) · [3](<https://huggingface.co/datasets/yanhui01/Expert-AD>)

</details>

---

<a id="dataset-finew3"></a>

### FineW3

[![AAAI](https://img.shields.io/badge/AAAI-2026-000080)](<https://ojs.aaai.org/index.php/AAAI/article/download/37790/41752>) [![Data](https://img.shields.io/badge/Data-%E4%B8%8B%E8%BD%BD-537A7A)](<https://huggingface.co/datasets/joao-cardeira/FineW3>) · [Hugging Face 标注](<https://huggingface.co/datasets/joao-cardeira/FineW3>)

> 围绕 What、Who、Where 增强异常事件、参与实体和位置事实，用于评估异常描述是否与关键视觉证据一致。

**标注** · 异常事件 · 参与实体 · 位置

**评估指标** · [FineVAU · 式 2](<https://ojs.aaai.org/index.php/AAAI/article/download/37790/41752#page=4>)

| 指标 | 计分口径 |
| --- | --- |
| [FV-Score ↑](<metrics.md#metric-fvscore>) | 逐项核对发生了什么、涉及谁、在哪里。事件可得半分。 |

**使用说明** · 论文基于 UCA 的 1,544 段视频，公开版本另含 ECVA 记录；复现时需固定数据版本。

[![FineVAU 论文中的细粒度异常描述和视觉要素对照](../public/datasets/finew3.png)](../public/datasets/finew3.png)

*细粒度描述与评价示例。 João Pereira et al. / FineVAU · [图片来源](<https://arxiv.org/html/2601.17258v2/figs/Teaser.png>)*

<details>
<summary>划分与相关工作</summary>

按事件、参与者、位置核对视觉事实，同时报告与人工评价的一致性。

获取 · 公开文本测试标注为 Parquet 文件，原视频按来源另取。 [2026-12-31 核验](<https://huggingface.co/datasets/joao-cardeira/FineW3>)

基础数据：[UCA](<#dataset-uca>) · [ECVA](<#dataset-ecva>)

相关工作：[FineVAU](<catalog.md#paper-finevau>)

来源：[1](<https://ojs.aaai.org/index.php/AAAI/article/download/37790/41752>) · [2](<https://finevau.github.io/>) · [3](<https://arxiv.org/html/2601.17258v2>) · [4](<https://huggingface.co/datasets/joao-cardeira/FineW3>)

</details>

---

<a id="dataset-pistachio-data"></a>

### Pistachio

[![ECCV](https://img.shields.io/badge/ECCV-2026-0B84FE)](<https://arxiv.org/abs/2511.19474>) [![Data](https://img.shields.io/badge/Data-%E4%B8%8B%E8%BD%BD-537A7A)](<https://huggingface.co/datasets/lizirulestheworld/Pistachio>) · [Hugging Face](<https://huggingface.co/datasets/lizirulestheworld/Pistachio>)

> 面向检测与理解的可控合成视频基准，分为 Pistachio-VAD 和 Pistachio-VAU，提供帧级标签及事件、视频级描述。

**标注** · 帧级标注 · 事件级描述 · 视频级描述

**评估指标** · [Pistachio · 表 2](<https://arxiv.org/pdf/2511.19474#page=11>) · [表 5](<https://arxiv.org/pdf/2511.19474#page=14>)

| 指标 | 计分口径 |
| --- | --- |
| [ROC-AUC ↑](<metrics.md#metric-auc>) · [AP ↑](<metrics.md#metric-ap>) | VAD 按帧评价异常排序。 |
| [F1 ↑](<metrics.md#metric-f1>) | VAU 用语义相似度阈值判定描述命中，事件级和视频级分别统计。 |

[![Pistachio：图 2：从场景和故事线生成异常视频及事件摘要。](../assets/papers/pistachio.png)](../assets/papers/pistachio.png)

*合成数据构建流程。 Li, Jie et al. / Pistachio · [图片来源](<https://arxiv.org/html/2511.19474v6/3.png>)*

<details>
<summary>划分与相关工作</summary>

分别报告 VAD 与 VAU 结果，区分合成、真实和多事件子集。

获取 · 作者分包提供 VAD 视频、标注、特征及 VAU 数据。 [2026-12-31 核验](<https://pistachio-video.github.io>)

相关工作：[Pistachio](<catalog.md#paper-pistachio>)

来源：[1](<https://arxiv.org/abs/2511.19474>) · [2](<https://arxiv.org/html/2511.19474v6>) · [3](<https://pistachio-video.github.io>) · [4](<https://huggingface.co/datasets/lizirulestheworld/Pistachio>)

</details>

---

<a id="dataset-seek-mv"></a>

### SEEK-M&V

[![CVPR](https://img.shields.io/badge/CVPR-2026-1E90FF)](<https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_ADSeeker_A_Knowledge-Grounded_Reasoning_Framework_for_Industry_Anomaly_Detection_and_CVPR_2026_paper.html>) [![Data](https://img.shields.io/badge/Data-%E9%A1%B9%E7%9B%AE%E5%85%A5%E5%8F%A3-537A7A)](<https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_ADSeeker_A_Knowledge-Grounded_Reasoning_Framework_for_Industry_Anomaly_Detection_and_CVPR_2026_paper.html>)

> 将 MVTec 和 VisA 场景的领域描述组织成图像—文档知识对，支撑异常知识检索与推理。

**标注** · 图像—文档配对 · 缺陷知识描述

**资源用途** · 检索知识库。须区分可检索的知识和用于测试的图像。 [ADSeeker · \`3–4](<https://arxiv.org/pdf/2508.03088#page=4>)

<details>
<summary>划分与相关工作</summary>

作为 Q2K RAG 的知识来源；检索知识与查询图像角色分开，按论文规定的知识库范围比较。

相关工作：[ADSeeker](<catalog.md#paper-adseeker>)

来源：[1](<https://openaccess.thecvf.com/content/CVPR2026/papers/Zhang_ADSeeker_A_Knowledge-Grounded_Reasoning_Framework_for_Industry_Anomaly_Detection_and_CVPR_2026_paper.pdf>)

</details>

---

<a id="dataset-tar-data"></a>

### TAR / TAR-Bench

[![NeurIPS](https://img.shields.io/badge/NeurIPS-2026-2DB55D)](<https://arxiv.org/abs/2608.10317>) [![Data](https://img.shields.io/badge/Data-%E9%83%A8%E5%88%86%E5%BC%80%E6%94%BE-A87938)](<https://huggingface.co/datasets/nvidia/PhysicalAI-Traffic-Anomaly-Reasoning>)

> 交通异常多任务推理资源，TAR 提供 44,040 条训练伪标注，TAR-Bench 以 960 条人工标注组成官方测试。

**标注** · 多任务问答 · 时序与因果推理 · 训练答案与推理过程

**评估指标** · [TAR-Bench · \`4.1](<https://arxiv.org/pdf/2608.10317#page=5>)

| 指标 | 计分口径 |
| --- | --- |
| [Accuracy ↑](<metrics.md#metric-accuracy>) | 判断题和选择题按答对比例计分。 |
| [BERTScore ↑](<metrics.md#metric-bertscore>) | 七项开放回答采用重标定后的 BERTScore F1。 |
| [mIoU ↑](<metrics.md#metric-miou>) | 时间定位取区间平均交并比。十项任务先换成百分数，再等权平均。 |

**使用说明** · 测试参考答案及本地评估脚本已公开，原视频按来源另行获取。

[![Figure 1: TAR 与 TAR-Bench 交通异常多任务标注示意（作者预印本）](../assets/papers/tar-bench.png)](../assets/papers/tar-bench.png)

*Han Zhang et al. / TAR / TAR-Bench · [图片来源](<https://arxiv.org/html/2608.10317v3/TAR-teaser-2a-.png>)*

<details>
<summary>划分与相关工作</summary>

训练部分为 3,670 段视频的 44,040 条伪标注；官方测试为 80 段视频的 960 条人工标注。2026-12 数据卡已公开测试参考答案及本地评估脚本；视频从原始来源单独获取。

获取 · 训练标注、测试参考答案及本地评估脚本已公开；原视频需另行获取。 [2026-12-31 核验](<https://huggingface.co/datasets/nvidia/PhysicalAI-Traffic-Anomaly-Reasoning>)

基础数据：[UCF-Crime](<#dataset-ucf-crime>) · [Vad-Reasoning](<#dataset-vad-reasoning>) · [TAD (Traffic Anomaly Dataset)](<#dataset-tad>)

相关工作：[TAR / TAR-Bench](<catalog.md#paper-tar-bench>)

来源：[1](<https://arxiv.org/abs/2608.10317>) · [2](<https://huggingface.co/datasets/nvidia/PhysicalAI-Traffic-Anomaly-Reasoning>) · [3](<https://huggingface.co/datasets/nvidia/PhysicalAI-Traffic-Anomaly-Reasoning#source-videos>)

</details>

---

<a id="dataset-tau-bench-data"></a>

### TAU-Bench

[![arXiv](https://img.shields.io/badge/arXiv-2026-b31b1b)](<https://arxiv.org/abs/2608.05699>) [![Data](https://img.shields.io/badge/Data-%E9%A1%B9%E7%9B%AE%E5%85%A5%E5%8F%A3-537A7A)](<https://yarkupa.github.io/tau-bench.github.io/>)

> 将异常实例轨迹和像素掩码与实例、事件、场景三级语义绑定，评估模型能否跟踪正确对象并解释其异常。

**标注** · 异常实例轨迹 · 像素级掩码 · 实例／事件／场景描述

**评估指标** · [TAU-Bench · Metric Design](<https://arxiv.org/pdf/2608.05699#page=6>)

| 指标 | 计分口径 |
| --- | --- |
| [Recall ↑](<metrics.md#metric-recall>) · [tIoU ↑](<metrics.md#metric-tiou>) | 视频级异常检出看召回率，定位看时间段重叠。 |
| [J&F ↑](<metrics.md#metric-jf>) | 在标注的异常时段内，平均掩码的区域和边界得分。 |
| [TraceScore ↑](<metrics.md#metric-tracescore>) | 分别评价实例、事件与场景描述，矛盾的回答计零。 |

[![TAU-Bench：图 1：关联异常实例轨迹与细粒度语义理解的基准概览。](../assets/papers/tau-bench.png)](../assets/papers/tau-bench.png)

*Yang, Kepeng et al. / TAU-Bench · [图片来源](<https://yarkupa.github.io/tau-bench.github.io/assets/overview.png>)*

<details>
<summary>划分与相关工作</summary>

在同一异常实例上分别检查轨迹和语义，区分实例、事件与场景层级。

获取 · 作者项目页的 Dataset 按钮尚无下载链接。 [2026-12-31 核验](<https://yarkupa.github.io/tau-bench.github.io/>)

相关工作：[TAU-Bench](<catalog.md#paper-tau-bench>)

来源：[1](<https://arxiv.org/abs/2608.05699>) · [2](<https://yarkupa.github.io/tau-bench.github.io/>)

</details>

---

<a id="dataset-vad-reasoning-plus"></a>

### Vad-Reasoning-Plus

[![arXiv](https://img.shields.io/badge/arXiv-2026-b31b1b)](<https://arxiv.org/abs/2601.10165>) [![Data](https://img.shields.io/badge/Data-%E5%BE%85%E5%8F%91%E5%B8%83-8A8A8A)](<https://github.com/wbfwonderful/Vad-R1-Plus>)

> 扩展 Vad-Reasoning，以感知、认知、行动三级开放式问答和推理链，连接异常理解、风险判断与行动建议。

**标注** · 分层开放式问答 · 感知—认知—行动推理链 · 风险判断与行动建议

**评估指标** · [Vad-R1-Plus · \`4.1.2](<https://arxiv.org/pdf/2601.10165#page=9>)

| 指标 | 计分口径 |
| --- | --- |
| [Accuracy ↑](<metrics.md#metric-accuracy>) | 多选项问答按答对比例计分。 |
| [BLEU ↑](<metrics.md#metric-bleu>) · [ROUGE ↑](<metrics.md#metric-rouge>) · [METEOR ↑](<metrics.md#metric-meteor>) | 开放回答按参考文本评估词面重合。 |
| [BERTScore ↑](<metrics.md#metric-bertscore>) · [模型评分 ↑](<metrics.md#metric-judge>) | 中间推理另看语义相似度与模型评分。 |

**使用说明** · 作者仓库尚未发布数据文件或下载入口。

<details>
<summary>划分与相关工作</summary>

按论文的训练与测试划分评估分层回答和推理；区分完整推理监督的 SFT 子集与弱监督 RL 子集。作者尚未在所链接仓库发布数据文件，暂不能按已开放资源使用。

获取 · 论文承诺公开数据与模型；截至核验日期，指定作者仓库仅有项目标题 README，未见数据文件或下载入口。 [2026-10-03 核验](<https://github.com/wbfwonderful/Vad-R1-Plus>)

基础数据：[Vad-Reasoning](<#dataset-vad-reasoning>) · [UCF-Crime](<#dataset-ucf-crime>) · [XD-Violence](<#dataset-xd-violence>) · [ECVA](<#dataset-ecva>) · [TAD (Traffic Anomaly Dataset)](<#dataset-tad>) · [ShanghaiTech Campus](<#dataset-shanghaitech>) · [UBnormal](<#dataset-ubnormal>)

相关工作：[Vad-R1-Plus](<catalog.md#paper-vad-r1-plus>)

来源：[1](<https://arxiv.org/html/2601.10165v1>) · [2](<https://github.com/wbfwonderful/Vad-R1-Plus>)

</details>

---

<a id="dataset-vagu-data"></a>

### VAGU

[![AAAI](https://img.shields.io/badge/AAAI-2026-000080)](<https://ojs.aaai.org/index.php/AAAI/article/view/42412>) [![Data](https://img.shields.io/badge/Data-%E9%A1%B9%E7%9B%AE%E5%85%A5%E5%8F%A3-537A7A)](<https://ojs.aaai.org/index.php/AAAI/article/view/42412>)

> 联合视频异常时间定位与语义理解，提供异常问答、解释和时间边界，用于检验模型能否同时定位并说明异常。

**标注** · 异常类别与时间边界 · 语义解释 · 异常问答

**评估指标** · [VAGU · 式 8–9](<https://ojs.aaai.org/index.php/AAAI/article/download/42412/46373#page=6>)

| 指标 | 计分口径 |
| --- | --- |
| [JeAUG ↑](<metrics.md#metric-jeaug>) | 用时间定位质量和视频长度对理解分加权。 |
| [模型评分 ↑](<metrics.md#metric-judge>) | 分别评估主体、场景、经过和影响。 |

<details>
<summary>划分与相关工作</summary>

原版 VAGU 分报定位、问答和 JeAUG 联合分数，扩展版 VAGU-T 单列。

相关工作：[VAGU & GtS](<catalog.md#paper-vagu-gts>)

来源：[1](<https://arxiv.org/abs/2507.21507>)

</details>

---

<a id="dataset-valu-data"></a>

### VALU

[![ACL](https://img.shields.io/badge/ACL-2026-537A7A)](<https://aclanthology.org/2026.acl-long.56/>) [![Data](https://img.shields.io/badge/Data-%E9%83%A8%E5%88%86%E5%BC%80%E6%94%BE-A87938)](<https://huggingface.co/datasets/NIRCVAD/VALU>) · [Hugging Face 视频](<https://huggingface.co/datasets/NIRCVAD/VALU>)

> 以五个语义层级组织异常事件的时间边界与细粒度文本，支持时序定位、异常定位及描述细节辨析。

**标注** · 五级异常语义 · 分层时间边界 · 细粒度描述

**评估指标** · [VALU · 表 2](<https://aclanthology.org/2026.acl-long.56.pdf#page=5>)

| 指标 | 计分口径 |
| --- | --- |
| [mIoU ↑](<metrics.md#metric-miou>) · [R@τ ↑](<metrics.md#metric-r-iou>) | 时序定位看平均重叠度与 0.3、0.5、0.7 三档召回。mR 取三档平均。 |
| [模型评分 ↑](<metrics.md#metric-judge>) | 定位与描述任务另评细节覆盖度和一致性。 |
| [Accuracy ↑](<metrics.md#metric-accuracy>) | 异常描述选择题按答对比例计分。 |

[![VALU：多层级异常标注示例原论文图](../assets/papers/valu.png)](../assets/papers/valu.png)

*Yixiao He et al. / VALU · [图片来源](<https://aclanthology.org/2026.acl-long.56.pdf>)*

<details>
<summary>划分与相关工作</summary>

按语义层级分别评估 temporal grounding、anomaly localization and description 及 anomaly description choice；作者公开 TDG、ALD、ADC 三组 Parquet 标注，UCF-Crime 与 ECVA 的掩码处理视频由 Hugging Face 提供，MSAD 视频需向原作者申请。

获取 · 标注表、UCF 和 ECVA 的掩码视频公开，MSAD 视频需另行申请。 [2026-12-31 核验](<https://github.com/Mr-xiu/VALU#data>)

相关工作：[VALU](<catalog.md#paper-valu>)

来源：[1](<https://aclanthology.org/2026.acl-long.56/>) · [2](<https://github.com/Mr-xiu/VALU#data>) · [3](<https://huggingface.co/datasets/NIRCVAD/VALU/tree/main>) · [4](<https://huggingface.co/datasets/NIRCVAD/VALU>)

</details>

---

<a id="retrieval-data"></a>

## 异常检索

<a id="dataset-ucfcrime-ar"></a>

### UCFCrime-AR

[![TIP](https://img.shields.io/badge/TIP-537A7A?style=flat)](<https://doi.org/10.1109/TIP.2024.3374070>) · 2024 [![Data](https://img.shields.io/badge/Data-%E4%B8%8B%E8%BD%BD-537A7A)](<https://github.com/Roc-Ng/VAR>)

> 在 UCF-Crime 长视频上增加事件文本与视频配对，支持以自然语言查询检索未裁剪的异常视频。

**标注** · 事件描述 · 视频—文本配对

**评估指标** · [VAR · \`V-A](<https://arxiv.org/pdf/2307.12545#page=7>)

| 指标 | 计分口径 |
| --- | --- |
| [R@K ↑](<metrics.md#metric-rk>) · [MdR ↓](<metrics.md#metric-mdr>) | 文本和视频双向检索，分别看前 1、5、10 名的命中率和正确配对的中位名次。 |
| [SumR ↑](<metrics.md#metric-sumr>) | 加总两个方向、三档 K 的六项召回率。 |

<details>
<summary>划分与相关工作</summary>

按作者检索划分进行文本—视频匹配，候选对象为未裁剪视频；作者资源页提供训练与测试文本。

获取 · 作者仓库提供训练／测试 caption 表及 I3D 特征入口；原视频沿用 UCF-Crime。 [2026-10-03 核验](<https://github.com/Roc-Ng/VAR>)

基础数据：[UCF-Crime](<#dataset-ucf-crime>)

相关工作：[VarCMP](<catalog.md#paper-varcmp>) · [ALAN / VAR](<catalog.md#paper-alan>)

来源：[1](<https://arxiv.org/html/2307.12545v2>) · [2](<https://github.com/Roc-Ng/VAR>)

</details>

---

<a id="dataset-xdviolence-ar"></a>

### XDViolence-AR

[![TIP](https://img.shields.io/badge/TIP-537A7A?style=flat)](<https://doi.org/10.1109/TIP.2024.3374070>) · 2024 [![Data](https://img.shields.io/badge/Data-%E9%83%A8%E5%88%86%E5%BC%80%E6%94%BE-A87938)](<https://github.com/Roc-Ng/VAR>)

> 将 XD-Violence 的同步音视频组织为异常检索基准，以音频作为查询，从长视频候选库中寻找匹配内容。

**标注** · 同步音视频配对

**评估指标** · [VAR · \`V-A](<https://arxiv.org/pdf/2307.12545#page=7>)

| 指标 | 计分口径 |
| --- | --- |
| [R@K ↑](<metrics.md#metric-rk>) · [MdR ↓](<metrics.md#metric-mdr>) | 音频和视频双向检索，分别看前 1、5、10 名的命中率和正确配对的中位名次。 |
| [SumR ↑](<metrics.md#metric-sumr>) | 加总两个方向、三档 K 的六项召回率。 |

<details>
<summary>划分与相关工作</summary>

按作者音视频检索设置评估配对检索；使用 AR 基准的划分和候选库，并与帧级检测评测分别报告。

获取 · 作者仓库提供 I3D／VGGish 特征入口；原视频与音频沿用 XD-Violence，当前入口未单独核实完整检索划分文件。 [2026-10-03 核验](<https://github.com/Roc-Ng/VAR>)

基础数据：[XD-Violence](<#dataset-xd-violence>)

相关工作：[VarCMP](<catalog.md#paper-varcmp>) · [ALAN / VAR](<catalog.md#paper-alan>)

来源：[1](<https://arxiv.org/html/2307.12545v2>) · [2](<https://github.com/Roc-Ng/VAR>)

</details>

---
