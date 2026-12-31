# 异常理解 · 评估指标

[网页示例](https://2-mo.github.io/Awesome-Thinking-with-VAD/?view=datasets&metric=all) · [数据集与评测](benchmarks.md) · [方法比较](comparison.md) · [结构化数据](../data/catalog.json)

[检测与分类](<#metrics-1>) · [定位与跟踪](<#metrics-2>) · [文本与推理](<#metrics-3>) · [检索与生成](<#metrics-4>)

<a id="auc-ap"></a>

## 相同的 AUC，不同的 AP

10 帧按异常分数从高到低排列，无并列。2 帧异常与 8 帧正常共有 16 个配对。

| 异常帧排名 | 排对的配对 | [ROC-AUC](#metric-auc) | [非插值 AP](#metric-ap) |
| --- | ---: | ---: | ---: |
| 第 1、6 位 | 12 / 16 | 75% | (1/1 + 2/6) / 2 = **66.7%** |
| 第 3、4 位 | 12 / 16 | 75% | (1/3 + 2/4) / 2 = **41.7%** |

两组排对的配对数相同。AP 取每个异常帧所在名次的精确率均值，第一组把异常帧排在首位，得分更高。

## 常见评测口径

| 数据集 | 指标 | 计分口径 |
| --- | --- | --- |
| [UCF-Crime](<benchmarks.md#dataset-ucf-crime>) | ROC-AUC ↑ | [帧级排序。异常帧的分数应高于正常帧。](<https://arxiv.org/pdf/1801.04264#page=5>) |
| [XD-Violence](<benchmarks.md#dataset-xd-violence>) | AP ↑ | [逐帧按暴力分数排序，越靠前的误报越影响精确率。正类为暴力帧。](<https://arxiv.org/pdf/2007.04687#page=11>) |
| [HIVAU-70k](<benchmarks.md#dataset-hivau-70k>) | ROC-AUC ↑ · AP ↑ | [Holmes-VAU 检测表按视频计分。UCF-Crime 报 AUC，XD-Violence 报 AP。](<https://arxiv.org/pdf/2412.06171#page=6>) |
| [A2Seek](<benchmarks.md#dataset-a2seek-data>) | APc ↑ | [取首个预测类别的准确率，含正常类。合并 ID 与 OOD 后，10 个场景等权平均。](<https://github.com/2-mo/A2Seek/blob/17a6378ba323ffd1d02dc853ad9cb361be184429/README.md#5-reproduce-table-3>) |
| [MMAD](<benchmarks.md#dataset-mmad-data>) | Accuracy ↑ | [七项任务分列。异常判断先算正常和异常两类的准确率，再等权平均。](<https://proceedings.iclr.cc/paper_files/paper/2025/file/d91ffbe9c126765755ff52d36b715683-Paper-Conference.pdf#page=7>) |

↑ 越高越好　↓ 越低越好。比较数值前，先对齐数据划分、可见帧、输入模态与统计单位。

<a id="metrics-1"></a>

## 检测与分类

| 指标 | 测什么 | 比较时看什么 | 相关数据集 |
| --- | --- | --- | --- |
| <a id="metric-auc"></a>[ROC-AUC ↑](<https://arxiv.org/pdf/2008.12328#page=8>) | 随机取一对异常和正常样本，异常得分更高的概率。同分计半。 | 帧级 Micro 拼接全部帧再算，Macro 逐视频算后等权平均。只有一类的视频无法单独算 AUC，须核对处理方式。 | [UCF-Crime](<benchmarks.md#dataset-ucf-crime>) · [HIVAU-70k](<benchmarks.md#dataset-hivau-70k>) · [UCA](<benchmarks.md#dataset-uca>) · [Pistachio](<benchmarks.md#dataset-pistachio-data>) · [UCSD Ped1 / Ped2](<benchmarks.md#dataset-ucsd-ped1-ped2>) · [ShanghaiTech Campus](<benchmarks.md#dataset-shanghaitech>) · [TAD (Traffic Anomaly Dataset)](<benchmarks.md#dataset-tad>) · [UBnormal](<benchmarks.md#dataset-ubnormal>) · [MSAD](<benchmarks.md#dataset-msad>) · [NWPU Campus](<benchmarks.md#dataset-nwpu-campus>) · [CUHK Avenue](<benchmarks.md#dataset-cuhk-avenue>) · [Phys-AD](<benchmarks.md#dataset-phys-ad-data>) · [DoTA](<benchmarks.md#dataset-dota>) |
| <a id="metric-ap"></a>[AP ↑](<https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html>) | 按异常分数从高到低排序，用召回率的增量加权每一步的精确率。 | 这里采用非插值 AP。异常占比、插值和并列分数的处理都会影响结果，梯形积分的 PR-AUC 可能不同。 | [XD-Violence](<benchmarks.md#dataset-xd-violence>) · [HIVAU-70k](<benchmarks.md#dataset-hivau-70k>) · [Pistachio](<benchmarks.md#dataset-pistachio-data>) · [MM-AU](<benchmarks.md#dataset-mm-au>) · [Phys-AD](<benchmarks.md#dataset-phys-ad-data>) |
| <a id="metric-far"></a>[FAR ↓](<https://arxiv.org/pdf/1801.04264#page=8>) | 在指定阈值下，正常样本被误报为异常的比例。 | 核对阈值与分母。按正常帧算的比例和每小时误报次数单位不同。 | [UCF-Crime](<benchmarks.md#dataset-ucf-crime>) |
| <a id="metric-accuracy"></a>[Accuracy ↑](<https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html>) | 预测正确的样本数占全部样本的比例。 | 逐题、逐视频和各类别等权平均会给出不同结果。正常样本多时还要看异常召回率。 | [Vad-Reasoning](<benchmarks.md#dataset-vad-reasoning>) · [VALU](<benchmarks.md#dataset-valu-data>) · [VANE-Bench](<benchmarks.md#dataset-vane-bench-data>) · [MM-AU](<benchmarks.md#dataset-mm-au>) · [TAR / TAR-Bench](<benchmarks.md#dataset-tar-data>) · [Vad-Reasoning-Plus](<benchmarks.md#dataset-vad-reasoning-plus>) · [Phys-AD](<benchmarks.md#dataset-phys-ad-data>) · [MMAD](<benchmarks.md#dataset-mmad-data>) · [VisA-D&R](<benchmarks.md#dataset-visa-dr>) · [SUTD-TrafficQA](<benchmarks.md#dataset-sutd-trafficqa>) · [BlackSwanSuite](<benchmarks.md#dataset-black-swan-suite>) |
| <a id="metric-precision"></a>[Precision ↑](<https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_fscore_support.html>) | 发出的警报里，有多少确实是异常。 | 先确认正类和报警阈值。少报也可能得到很高的精确率。 | [Vad-Reasoning](<benchmarks.md#dataset-vad-reasoning>) · [MMAD](<benchmarks.md#dataset-mmad-data>) · [VisA-D&R](<benchmarks.md#dataset-visa-dr>) |
| <a id="metric-recall"></a>[Recall ↑](<https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_fscore_support.html>) | 真实异常里，有多少被找到了。 | 帧、事件和整段视频的分母不同。一起看误报或精确率。 | [Vad-Reasoning](<benchmarks.md#dataset-vad-reasoning>) · [TAU-Bench](<benchmarks.md#dataset-tau-bench-data>) · [MMAD](<benchmarks.md#dataset-mmad-data>) · [VisA-D&R](<benchmarks.md#dataset-visa-dr>) |
| <a id="metric-f1"></a>[F1 ↑](<https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_fscore_support.html>) | 精确率和召回率的调和平均值，任一项偏低都会拉低分数。 | 固定判定阈值和平均方式。事件匹配还须固定时间重叠或语义相似度门槛。 | [Vad-Reasoning](<benchmarks.md#dataset-vad-reasoning>) · [CueBench](<benchmarks.md#dataset-cuebench-data>) · [Pistachio](<benchmarks.md#dataset-pistachio-data>) · [MMAD](<benchmarks.md#dataset-mmad-data>) · [VisA-D&R](<benchmarks.md#dataset-visa-dr>) |
| <a id="metric-a2-apc"></a>[APc ↑](<https://github.com/2-mo/A2Seek/blob/17a6378ba323ffd1d02dc853ad9cb361be184429/README.md#5-reproduce-table-3>) | A2Seek 表 3 的分类列。首个预测类别完全匹配才算对，含 Normal。先算场景准确率，再等权平均。 | 作者复现脚本合并 ID 和 OOD 后平均 10 个场景。这里不对置信度排序，不能按常规 AP 解读。 | [A2Seek](<benchmarks.md#dataset-a2seek-data>) |

<a id="metrics-2"></a>

## 定位与跟踪

| 指标 | 测什么 | 比较时看什么 | 相关数据集 |
| --- | --- | --- | --- |
| <a id="metric-miou"></a>[mIoU ↑](<https://aclanthology.org/2026.acl-long.56.pdf#page=5>) | 预测和真值的交集除以并集，再对指定样本取平均。 | 先看比较的是时间段、框还是掩码，再查缺失预测、无目标样本和平均方式。 | [Vad-Reasoning](<benchmarks.md#dataset-vad-reasoning>) · [VALU](<benchmarks.md#dataset-valu-data>) · [A2Seek](<benchmarks.md#dataset-a2seek-data>) · [TAR / TAR-Bench](<benchmarks.md#dataset-tar-data>) |
| <a id="metric-tiou"></a>[tIoU ↑](<https://arxiv.org/pdf/2608.05699#page=6>) | 预测时间段与真实时间段的重叠时长，除以两段的并集时长。 | 多事件要先确定如何配对。边界偏差相同时，短事件的分数下降更多。 | [CueBench](<benchmarks.md#dataset-cuebench-data>) · [TAU-Bench](<benchmarks.md#dataset-tau-bench-data>) |
| <a id="metric-r-iou"></a>[R@τ ↑](<https://aclanthology.org/2026.acl-long.56.pdf#page=5>) | 时间重叠 tIoU 达到阈值 τ 的目标或查询所占比例。 | R@0.5 中的 0.5 指重叠阈值。核对候选数和多事件匹配规则。 | [Vad-Reasoning](<benchmarks.md#dataset-vad-reasoning>) · [VALU](<benchmarks.md#dataset-valu-data>) |
| <a id="metric-rk-iou"></a>[R@K, IoU≥τ ↑](<https://arxiv.org/pdf/2309.13925#page=5>) | 每条查询的前 K 个时间段中，至少有一个与真值重叠达标的查询比例。 | K 是候选数，τ 是时间重叠阈值。固定二者再比较。 | [UCA](<benchmarks.md#dataset-uca>) |
| <a id="metric-a2-hit"></a>[AP@τ ↑](<https://github.com/2-mo/A2Seek/blob/17a6378ba323ffd1d02dc853ad9cb361be184429/README.md#5-reproduce-table-3>) | A2Seek 表 3 的定位列。首个预测框与首个真值框的 IoU 达到阈值的样本占比。 | 仅用 ID。缺预测计零，无有效真值框的样本排除。表头 0.00 对应阈值 0.0001。 | [A2Seek](<benchmarks.md#dataset-a2seek-data>) |
| <a id="metric-jf"></a>[J&F ↑](<https://arxiv.org/pdf/2608.05699#page=6>) | 掩码区域交并比 J 与轮廓 F 分数的平均，兼顾覆盖和边界。 | 核对跟踪区间和缺失掩码的计分。给定真值时间段会排除找错时段的影响。 | [TAU-Bench](<benchmarks.md#dataset-tau-bench-data>) |
| <a id="metric-rbdc"></a>[RBDC ↑](<https://arxiv.org/pdf/1902.05872#page=5>) | 按区域计分。每帧的真实异常区域与预测区域重叠达标才算检出。 | 比较检出率随每帧误报数的变化，核对 IoU 门槛与曲线积分范围。 | [UCSD Ped1 / Ped2](<benchmarks.md#dataset-ucsd-ped1-ped2>) · [ShanghaiTech Campus](<benchmarks.md#dataset-shanghaitech>) · [UBnormal](<benchmarks.md#dataset-ubnormal>) · [CUHK Avenue](<benchmarks.md#dataset-cuhk-avenue>) |
| <a id="metric-tbdc"></a>[TBDC ↑](<https://arxiv.org/pdf/1902.05872#page=5>) | 按轨迹计分。真实轨迹中被检出的区域比例达到门槛，才算找到整条轨迹。 | 要同时核对区域重叠门槛、轨迹覆盖比例和每帧误报的积分范围。 | [UCSD Ped1 / Ped2](<benchmarks.md#dataset-ucsd-ped1-ped2>) · [ShanghaiTech Campus](<benchmarks.md#dataset-shanghaitech>) · [UBnormal](<benchmarks.md#dataset-ubnormal>) · [CUHK Avenue](<benchmarks.md#dataset-cuhk-avenue>) |
| <a id="metric-stauc"></a>[STAUC ↑](<https://arxiv.org/pdf/2004.03044#page=9>) | 将命中帧中落在真实异常区域内的异常分数占比计入真阳性率，再对时空 ROC 曲线积分。 | 同样能找对时间的模型，若分数集中在背景，时空得分会更低。核对分数图和区域定义。 | [DoTA](<benchmarks.md#dataset-dota>) |

<a id="metrics-3"></a>

## 文本与推理

| 指标 | 测什么 | 比较时看什么 | 相关数据集 |
| --- | --- | --- | --- |
| <a id="metric-bleu"></a>[BLEU ↑](<https://aclanthology.org/P02-1040/>) | 统计生成文本中与参考答案吻合的连续词组，过短的回答会被扣分。 | BLEU-1 到 BLEU-4 的词组长度不同。还要核对分词、平滑与语料级汇总。 | [CUVA](<benchmarks.md#dataset-cuva-dataset>) · [HIVAU-70k](<benchmarks.md#dataset-hivau-70k>) · [HAWK](<benchmarks.md#dataset-hawk-dataset>) · [UCA](<benchmarks.md#dataset-uca>) · [Vad-Reasoning](<benchmarks.md#dataset-vad-reasoning>) · [A2Seek](<benchmarks.md#dataset-a2seek-data>) · [Vad-Reasoning-Plus](<benchmarks.md#dataset-vad-reasoning-plus>) · [AV-TAU](<benchmarks.md#dataset-av-tau>) |
| <a id="metric-meteor"></a>[METEOR ↑](<https://aclanthology.org/W05-0909/>) | 对齐候选与参考文本中的词，综合精确率、召回率和词序碎片化惩罚。 | 词干和同义词匹配取决于语言资源和版本。 | [HIVAU-70k](<benchmarks.md#dataset-hivau-70k>) · [UCA](<benchmarks.md#dataset-uca>) · [Vad-Reasoning](<benchmarks.md#dataset-vad-reasoning>) · [A2Seek](<benchmarks.md#dataset-a2seek-data>) · [Vad-Reasoning-Plus](<benchmarks.md#dataset-vad-reasoning-plus>) |
| <a id="metric-rouge"></a>[ROUGE ↑](<https://aclanthology.org/W04-1013/>) | 衡量生成文本与参考文本的重合。ROUGE-N 看连续词组，ROUGE-L 看最长公共子序列。 | 核对具体变体、召回率或 F 分数。相似措辞仍可能把因果方向说反。 | [CUVA](<benchmarks.md#dataset-cuva-dataset>) · [HIVAU-70k](<benchmarks.md#dataset-hivau-70k>) · [UCA](<benchmarks.md#dataset-uca>) · [Vad-Reasoning](<benchmarks.md#dataset-vad-reasoning>) · [A2Seek](<benchmarks.md#dataset-a2seek-data>) · [Vad-Reasoning-Plus](<benchmarks.md#dataset-vad-reasoning-plus>) · [VisA-D&R](<benchmarks.md#dataset-visa-dr>) · [AV-TAU](<benchmarks.md#dataset-av-tau>) |
| <a id="metric-cider"></a>[CIDEr ↑](<https://arxiv.org/abs/1411.5726>) | 按词组在语料中的稀有程度加权，衡量描述与参考描述的一致性。 | 参考描述数量、统计词频所用的语料和 CIDEr-D 版本都会影响分数。 | [HIVAU-70k](<benchmarks.md#dataset-hivau-70k>) · [UCA](<benchmarks.md#dataset-uca>) · [A2Seek](<benchmarks.md#dataset-a2seek-data>) |
| <a id="metric-bertscore"></a>[BERTScore ↑](<https://arxiv.org/abs/1904.09675>) | 用上下文向量匹配候选与参考中的词元，可报告精确率、召回率和 F1。 | 固定编码器、层、权重与重标定方式。语义相近的描述也可能含有事实错误。 | [TAR / TAR-Bench](<benchmarks.md#dataset-tar-data>) · [Vad-Reasoning-Plus](<benchmarks.md#dataset-vad-reasoning-plus>) · [AV-TAU](<benchmarks.md#dataset-av-tau>) |
| <a id="metric-sbert"></a>[SBERT ↑](<https://aclanthology.org/D19-1410/>) | 把两句文本分别编码为向量，再比较句子相似度。 | 核对模型和相似度函数。句子相似度无法单独验证视频中的证据。 | [VisA-D&R](<benchmarks.md#dataset-visa-dr>) |
| <a id="metric-moverscore"></a>[MoverScore ↑](<https://aclanthology.org/D19-1053/>) | 衡量把生成文本的上下文表示对齐到参考文本所需的移动成本，转成相似度分数。 | 固定词组长度、编码器和词频权重。 | [AV-TAU](<benchmarks.md#dataset-av-tau>) |
| <a id="metric-judge"></a>[模型评分 ↑](<https://proceedings.neurips.cc/paper_files/paper/2024/file/fca83589e85cb061631b7ebc5db5d6bd-Paper-Conference.pdf#page=8>) | 由指定模型按评分标准核对生成结果，可分别评价事实、细节或推理。 | 比较前固定评委版本、提示词、可见视频与参考答案、评分尺度。只看文本的评委无法核实画面。 | [HAWK](<benchmarks.md#dataset-hawk-dataset>) · [Vad-Reasoning](<benchmarks.md#dataset-vad-reasoning>) · [VAGU](<benchmarks.md#dataset-vagu-data>) · [VALU](<benchmarks.md#dataset-valu-data>) · [Vad-Reasoning-Plus](<benchmarks.md#dataset-vad-reasoning-plus>) · [VisA-D&R](<benchmarks.md#dataset-visa-dr>) · [AV-TAU](<benchmarks.md#dataset-av-tau>) · [BlackSwanSuite](<benchmarks.md#dataset-black-swan-suite>) |
| <a id="metric-mmeval"></a>[MMEval ↑](<https://arxiv.org/pdf/2405.00181#page=6>) | CUVA 用多模态评委结合视频和参考答案，对描述、原因和后果分别评分。 | 核对题型提示词、评委与关键片段采样。各项分数应分别阅读。 | [CUVA](<benchmarks.md#dataset-cuva-dataset>) |
| <a id="metric-anomeval"></a>[AnomEval ↑](<https://arxiv.org/pdf/2412.07183#page=8>) | ECVA 评估基本推理、回答一致性和幻觉，移除关键帧后还会检查回答变化。 | 分别看各分项与干预方式。不能把它和 CUVA 的 MMEval 按同一量表排名。 | [ECVA](<benchmarks.md#dataset-ecva>) |
| <a id="metric-fvscore"></a>[FV-Score ↑](<https://ojs.aaai.org/index.php/AAAI/article/download/37790/41752#page=4>) | FineW3 逐项检查事件、参与者与位置，再按三个维度的权重汇总。 | 事件允许部分得分，人物与位置按二值匹配。核对权重和评委。 | [FineW3](<benchmarks.md#dataset-finew3>) |
| <a id="metric-jeaug"></a>[JeAUG ↑](<https://ojs.aaai.org/index.php/AAAI/article/download/42412/46373#page=6>) | VAGU 将理解分乘以定位系数，系数由时间 IoU 和视频长度决定，上限为 1。 | 相同联合分可能来自不同的定位与描述表现，需并看两项。 | [VAGU](<benchmarks.md#dataset-vagu-data>) |
| <a id="metric-tracescore"></a>[TraceScore ↑](<https://arxiv.org/pdf/2608.05699#page=6>) | TAU-Bench 用语义评委打分。词面支持不足会扣分，与参考矛盾则置零。 | 分别看实例、事件和场景语义。轨迹掩码另看 J&F。 | [TAU-Bench](<benchmarks.md#dataset-tau-bench-data>) |
| <a id="metric-paeval"></a>[PAEval ↑](<https://arxiv.org/pdf/2503.03562#page=7>) | Phys-AD 分别评估异常判断、现象描述和物理原因解释。 | 描述对了现象仍可能解释错物理规律，需保留分项。 | [Phys-AD](<benchmarks.md#dataset-phys-ad-data>) |

<a id="metrics-4"></a>

## 检索与生成

| 指标 | 测什么 | 比较时看什么 | 相关数据集 |
| --- | --- | --- | --- |
| <a id="metric-rk"></a>[R@K ↑](<https://arxiv.org/pdf/2307.12545#page=7>) | 有多少查询能在前 K 个候选中找到正确配对。 | 固定检索方向、候选库与正例定义。这里的 K 是名次，和时序定位的 IoU 阈值含义不同。 | [UCFCrime-AR](<benchmarks.md#dataset-ucfcrime-ar>) · [XDViolence-AR](<benchmarks.md#dataset-xdviolence-ar>) |
| <a id="metric-mdr"></a>[MdR ↓](<https://arxiv.org/pdf/2307.12545#page=7>) | 正确配对在候选列表中的名次中位数。 | 先核对候选库大小、排序方向和多正例规则。中位数会掩盖排在末尾的失败样例。 | [UCFCrime-AR](<benchmarks.md#dataset-ucfcrime-ar>) · [XDViolence-AR](<benchmarks.md#dataset-xdviolence-ar>) |
| <a id="metric-sumr"></a>[SumR ↑](<https://arxiv.org/pdf/2307.12545#page=7>) | 把协议指定的多组召回率相加。 | 核对 K 的集合、检索方向与百分比单位。总和可以超过 100%。 | [UCFCrime-AR](<benchmarks.md#dataset-ucfcrime-ar>) · [XDViolence-AR](<benchmarks.md#dataset-xdviolence-ar>) |
| <a id="metric-fvd"></a>[FVD ↓](<https://arxiv.org/abs/1812.01717>) | 用视频特征分布之间的距离衡量生成视频与真实视频的总体差异。 | 固定特征网络、采样帧数和样本量。分布相近也可能没有按给定原因生成。 | [MM-AU](<benchmarks.md#dataset-mm-au>) |
