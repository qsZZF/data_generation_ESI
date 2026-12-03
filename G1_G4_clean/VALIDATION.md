## 2026-11-02: focused quality, production defaults and measured-noise contrast

Root: 604 tests, 602 passed and 2 skipped.
Isolated copy: 596 tests, 585 passed and 11 skipped.
Zero failures/errors; no imports from the original root. 184registered source/copy
hashes agree;16changed Python files parse successfully. ruff/mypy were unavailable.

Primary G1/unified NMM/period generation attaches explicit online-contract QC.
Full source/covariance audit remains separate to preserve training throughput.
Zero-variance covariance columns and failed-full-check aggregation have regressions.
New production recipes v4 default to IID sensor noise and explicitly configured
spectral-rest source background(or none). Actual1080recipe pilot:240fixed-stratified
samples fully audited,193passed,47intentionalnegative-SNRwarnings,0failures. No failed
sample replacement. An additional12actual NMM samples passed full checks;1224period
ancestries remained split-disjoint. Previous pilot artifacts were preserved.

G4 real-noise donors S003/S004/S005/S006 occupy distinct train/validation/calibration/test
groups and exclude real evaluation subjects1/10. Same2048source bank, seeds and inverse
settings; common205draw IID/real test inputs used for both models. Real heldout PSD
error1.656->0.969, but IID-domain parameter recovery worsened. Retain IID default and
registered-noise opt-in; this is not a covariance-only ablation or ESI localization
validation. No PCA/residual/posterior/trial expansion, new dependencies or remote push.
See [OPTIMIZATION_RESULTS.md](OPTIMIZATION_RESULTS.md) and [QUALITY_AND_TRAINING_POLICY.md](QUALITY_AND_TRAINING_POLICY.md).
Historical entries below retain their earlier scopes and counts.

## 2026-11-01: G4 bank export and new-configuration training

Root suite: 579 tests, 577 passed and 2 skipped.
Isolated copy: 571 tests, 560 passed and 11 skipped.
Zero failures/errors; copy imports do not use the source root. Changed Python files
parse successfully; all175 registered source/copy hashes verified.

Actual current configuration: 2048AAL78 membership draws,256Hz,independent regional
drive,10s retained+1s warmup. All cached draws validated without rewriting.
Fresh compact inverses trained for PhysioNet/arithmetic/FACED with best validation
epochs7/10/6, respectively. Two measured subjects per dataset; no full-corpus claim.
84conditional source records exported;1224period recipes replayed across train/val/test,
with all6subject groups kept within one fold. Actual64-channel sensor samples include
2-second baseline covariance(rank63) and matched selected-reference SNR.
Three saved checkpoints reloaded and reproduce a stored held-out prediction to float32
roundoff(maxabsolute~3.8e-6). Regional parameter-residual recovery remains weak.
Details: [G4_REFRESH_RESULTS.md](G4_REFRESH_RESULTS.md) and [G4_UNIFIED_EXPORT.md](G4_UNIFIED_EXPORT.md).
No new dependencies, old-bank overwrites or remote push. This is not physiological
validation, and no real-noise/PCA/residual training augmentation was introduced.
Historical entries below retain their earlier scope and counts.

## 2026-11-01: production sample contract and training throughput

Root: 568 tests, 566 passed, 2 skipped. Isolated copy: 560 tests,
549 passed, 11 skipped for external assets/optional integrations.
Zero failures/errors; no original-root imports. 169 registered source/copy hashes agree.
28 changed Python files pass AST parsing; ruff/mypy were not installed.

G1 now returns named training arrays and complete patch truth. All spectral paths
apply the cortex mask independently of residual fraction. New G1/NMM recipes record
active_rms defaults explicitly (v3/v5); legacy stored SNR definitions remain readable.
Sample publication is exclusive and transactional; resume verifies identity and
payloads. Windows competing-writer/failure tests passed; Linux publish branch was not run.
Measured-noise windows reuse bounded NPZ caches or NPY mmap, with explicit strict checks.
Cache, schema, source truth, SNR and save/resume regressions passed.

Actual fs5: 9 rest/ERP/ERSP configurations with fractions0/.1/.3, mask outside zero,
2-second baseline covariance closure about1e-16. Actual62-channel PhysioNet windows
and complete samples match cached/direct reads exactly; requestedactive SNR10dB,
globalSNR about0.21dB. These are different explicitly named definitions.
Detailed usage and limits: [PRODUCTION_SAMPLE_INTERFACE.md](PRODUCTION_SAMPLE_INTERFACE.md).
No new dependencies, old-bank rewrites, G4 retraining or remote push.
Historical validation entries below preserve their original scope.

## 2026-11-01: multiscale fields and registered measured noise

Root suite: 531 tests; 529 passed, 2 skipped, zero failures/errors.
Isolated clean-copy suite: 523 tests; 512 passed,
11 skipped for external assets/optional integrations, zero failures/errors.
No imports came from the original project root. All 162 registered file hashes agree.
Changed Python files pass AST parsing; ruff/mypy were not installed. The existing TVB
optional-geodesic-extension warning remains; no numerical RuntimeWarning was observed.

Actual fs5 audit: 18 configurations (rest/ERP/ERSP, fractions 0/.1/.3, vertex/mass metrics),
maximum component-fraction error 7.82e-11 and source decomposition relative error 2.05e-17.
Disabling the feature preserves exact source/sensor/noise/baseline/covariance arrays.
PhysioNet S001R01 smoke: 62 explicitly matched channels, 256 Hz, 1-second event + 2-second
baseline, target 10 dB measured 9.999999967 dB, baseline covariance relative error 9.39e-17.
These are numerical/interface checks, not proof of physiological realism or parameter recovery.

New options use shared existing temporal, amplitude and baseline helpers; no dependencies,
large-bank rebuilds, G4 retraining or remote push. Usage: [MULTISCALE_REAL_NOISE.md](MULTISCALE_REAL_NOISE.md).
Historical validation entries below retain their original scope and counts.

# 复制版验证

## 2026-11-01: geodesic geometry, physical amplitudes, observability

Root: 477 tests, 475 passed, 2 skipped. Isolated collection: 469 tests, 458 passed, 11 skipped; zero failures/errors. New regression coverage includes legacy geometry, folded and masked graphs, physical unit contracts, fixed-noise amplitude scaling, mixed sensor units, exact/near-null partitions, noise-dependent cache keys, v3 recipe contracts, and G4 regional filtering/cache identity.

Actual fs5 geometry/labels and an SI-declared MNE forward passed short validation. Timings and measured values are in GEOMETRY_UNITS_OBSERVABILITY.md. New labels are opt-in; G4 labels explicitly use regional PSP coordinates rather than full-vertex null space. No physiological prior calibration or real-data retraining is claimed. No packages installed, no old banks rewritten, and no remote push performed.

## 2026-10-31: correctness and realism release

Root suite: 442 tests, 440 passed, 2 skipped. Isolated collection: 434 tests, 423 passed, 11 skipped; zero failures or errors. Both contain the same 57 test files; collection imports exclude the original root.

Real fs5 probes verified random ERP spatial diversity, cortical patch eligibility, shared baseline/event gain and 12 dB vertex-mean source SNR. MEG covariance probes preserved projected rank and improved the independent held-out whitening error with optional OAS. An actual AAL membership NMM sample achieved 15 dB source / 10 dB sensor SNR. Legacy shared G4 trajectories and fixed spectral ERP regression fixtures remain reproducible.

New period plans use nmm-periods-v2; v1 remains supported with its original area-weighted fallback. Old banks/assets were not rewritten; code/checkpoint hash guards remain active. Source-only G4 bank drive changes require fresh banks and retraining. See GENERATION_REALISM_UPDATE.md for commands, measured values and limitations. No empirical physiological calibration or large network-asset rebuild is claimed.

## 2026-10-31: MEG / high-density EEG null-space pilot

The source workspace passed 364 of 366 tests, with 2 explicit skips. The isolated
collection passed 349 of 359 tests, with 10 explicit skips and no failures or
errors; the source workspace was absent from its import path. The additional
real-forward fixture check is skipped because downloaded study assets are not
included in this collection.

The pilot evaluated 468 configurations. Artifact projection and null-space
perturbation residuals were below 5e-15. These numerical checks support operator
consistency, not universal reconstruction accuracy or MEG device performance.
See [NULLSPACE_STUDY.md](NULLSPACE_STUDY.md) for the design, results, limitations,
and reproduction commands. Only study code, tests, and the report were copied;
downloaded FIF/NPZ data, generated results, and the publication Git clone remain
outside this update. This study has not been pushed to the remote repository.

## 2026-10-29：fsaverage5 派生资产发布与构建器修正

原目录共345项：343通过、2跳过；合集共338项：329通过、9跳过，均无失败或错误。
网络输出器新增 Unicode 标签；发布转换不读取 pickle，并对照 MATLAB cell 校验标签/路径顺序，
逐数组确认所有数值保持不变。真实 fsaverage5 G1 LBO-network 对照的源、sensor、baseline 和三种
协方差逐元素一致，只有容器与标签编码导致文件 SHA256 改变；原始输入未被覆盖。

合集新增200个 CLASS 和15个 motif 的两类权重（NPZ/MAT、QC CSV），以及原始20484×20484
float32 coactive 历史矩阵。后者1,492,922,912字节，原始SHA256保持不变，已逐块扫描全部矩阵值有限，
使用 Git LFS；资产独立清单记录源/发布哈希、维度与已知限制，不混入代码文件清单。
这些是派生统计图，不是原始受试者 EEG、已生成 NMM 时序或模型权重。

`build_fs_coactive.py` 已去除导入副作用、自动下载和交互绘图；显式构建时必须提供有效的
surface-RAS→mask-world 仿射矩阵，校验源空间 frame，安全处理无体素分桶，记录输入与方法来源。
测试使用微型依赖夹具验证变换和统计式，没有执行完整 NiMARE 数据重建。
旧 coactive 的坐标配准和 Brainstorm 对应仍未验证；其数值不是噪声协方差或统计检验 Z 值。
network 的网格行对应已经核对，但体积采样使用的历史轴变换/位移并非经过验证的 MNI 注册。
资产 README 与 provenance.json 显式说明这些边界。以下为历史验证记录。

## 2026-10-28：G1 LBO / 网络模态与真实信号特征试验

原目录共334项：332通过、2跳过；合集隔离测试共327项：318通过、9跳过，零失败和错误。
新增棱边cotangent FEM、面积质量矩阵、连通分量常数模态移除、模态正交/残差与资产身份验证；
rest/ERP/ERSP及可选beta时间过程、网络投影、每实例有界资产缓存、CLI与来源哈希均已覆盖。
ERP显式禁止负潜伏期，并限制因果支持，宽Gaussian不再污染事件前目标；active_vertices只标记
实际非零foreground，不把全脑background自动当作定位目标。新增下载校验防止覆盖已有记录身份。

真实fsaverage5的20484×256基底计算约16.7秒，双半球各128模态，最大相对残差3.7×10⁻¹³。
对原路径完整source/sensor接口实际运行纯LBO和网络rest、ERP、ERSP：20484×256源、64×256观测、
64×512 baseline均有限；重复种子逐元素一致，保存协方差与baseline直接计算一致。
本机两线程单条全顶点样本约0.64–0.92秒，仅为少量样本计时，不是训练吞吐保证。

真实对照使用16名EEGMAT受试者的554个静息窗口（8train/4val/4test），324组配置各8个种子；
另下载官方PhysioNet 8名受试者的24条原始记录，含112个EO/EC窗口及120次完整[-2,3)事件epoch，
固定S001–004 train、S005–008 test。下载约41MB，保留许可、URL与SHA256，未将这些数据打包。
状态比较54个配置，事件比较32个配置；test没有参与代码中的候选选择。
普通静息候选独立种子的alpha峰10.84Hz（test11.02）、alpha相对功率0.484（0.468），
拟合非周期指数1.50（1.23）。弱alpha/无额外alpha较适合这组EO；EC强alpha候选在保留被试上过估。
ERP/ERSP具有预期控制行为，但cue ERP及运动区alpha/beta的真实匹配仍有限。
网络先验未显示普遍优越性；未验证全脑FC、ESI恢复准确率、经典P300或临床真实性。
具体协议、指标定义、状态差异和复现命令见G1使用指南。

代码、配置、测试及文档同步校验通过；共享资产/真实数据/结果图未包含在合集。
本轮不增加依赖，也不重训G4。以下为历史验证记录，当前测试总数以本节为准。

## 2026-10-28：默认 baseline 统一为 2 秒

G1、legacy G2、统一 G2–G3、period 索引/读取及 G4 的默认 baseline 改为 2 秒，
包括对应 CLI 和 G4 无噪声重建的零 baseline。256 Hz 下为 512 点，200 Hz 下为 400 点。
显式给出的 baseline 时长仍优先；已有配置中明确保存的 1 秒值不自动改写。
新测试检查默认 NMM baseline 长度和分区背景非重叠窗口；保留显式短窗覆盖与来源划分测试。
原目录共 295 项测试：293 项通过、2 项跳过；合集共 288 项：279 项通过、9 项跳过，均无失败或错误。
源码同步、语法及清单校验通过。未重建已保存的样本或训练模型。

以下保留历史记录，当前默认时长和测试总数以本节为准。

## 2026-10-27：baseline 估计替代默认 oracle 协方差

原目录测试共 293 项：291 项通过、2 项跳过；合集隔离测试共 286 项：277 项通过、9 项跳过，均无失败或错误。
每个 sensor 样本生成默认 1 秒、无定位目标的 `baseline_sensor`；默认 `noise_covariance`
从保存的 baseline 估计，活动段已知成分协方差仅保留为 `oracle_noise_covariance` 诊断字段。
baseline 与活动段共享噪声设置、空间混合、标定增益、参考及归一化尺度，不单独调整 baseline 功率。
G1 和合成 sensor 噪声使用联合流中的非重叠区间；NMM source 背景来自同一 parent 的非重叠窗口，
记录边界及 split，长度不足报错。真实噪声输入需要完整 baseline 加活动段，不循环拼接。
G4 训练投影使用独立可复现随机流产生 baseline，按活动段的增益缩放后同样滤波；clean 重建
保留无噪声零 baseline，并标注其不含协方差估计信息。
公开五返回值接口、legacy G4 双返回接口保持兼容；新增 baseline、oracle 字段及 CLI 时长配置。
修复 legacy G2 无噪声时 SNR 除法溢出；标准导出检查 baseline/协方差维度与有限值。

真实 fsaverage5 验证：G1 的 64×512 baseline 与 AAL78 NMM 的 64×256 baseline 均检测到秩 63；
保存的协方差与 baseline 直接估计一致。白化 baseline 的单位阵误差分别约 9.6×10⁻¹⁵、1.8×10⁻¹⁵。
两例 baseline 协方差与活动段 oracle 的相对 Frobenius 差约 0.369 和 0.570；这是有限样本估计差异，
不是源恢复准确率证据。NMM replay 的 baseline 重复调用逐元素一致，并验证了背景非重叠窗口来源。
保留原有源背景、SNR、空间采样、period、训练和重建回归覆盖；源码与合集字节核对、语法、JSON 检查通过。
无新增依赖，未批量重写旧数据或重训真实数据模型；短窗 baseline 的统计估计仍有不确定性。
旧 G1 配方需要使用其冻结代码快照重现；新代码生成的配方记录更新后的代码身份。

以下是历史验证记录，当前行为与测试总数以本节为准。

## 2026-10-25：逐样本噪声协方差与白化支持

原目录测试共 275 项：273 项通过、2 项跳过；合集隔离测试共 268 项：259 项通过、9 项跳过，均无失败或错误。
G1、统一 G2–G3 及其 period/batch 接口提供总噪声和 sensor 噪声协方差；
legacy 接口保留五返回值，并在 metadata 中提供矩阵，保存时使用 float64 压缩 NPZ。
G4 训练投影按 draw 保存滤波后、输入标准化前的协方差；clean 重建明确保存无噪声零矩阵。
源轨迹 bank 尚未指定 sensor montage，不提前伪造传感器协方差。
新增 17 项测试覆盖归一化/SNR/峰值限制后的尺度、背景交叉项、平均参考降秩、零噪声、
batch 默认字段、保存接口、滤波及白化；G1 原信号数组与修改前检查的 16 组数组哈希一致。
原路径实际 fsaverage5 验证使用 20,484 顶点、64 通道、256 Hz、1 秒信号，
配置 source 背景与 mixed sensor 噪声，两个 64×64 协方差秩均为 63。
总噪声白化 W C Wᵀ 与单位阵最大绝对差约 7.4×10⁻¹⁵，sensor 噪声白化后约 6.8×10⁻¹⁵。
协方差是当前模拟噪声实现的经验估计，并非独立基线估计；短窗估计精度仍有限。
无新增依赖；没有批量重写旧样本或重训真实数据集，未自动修改输出信号为白化信号。
语法、JSON、合集来源校验和与独立导入检查均通过；未运行环境中不存在的 ruff/mypy。

以下保留此前验证记录，当前测试总数以本节为准。

## 2026-10-25：G4 256 Hz 适配

原目录测试共 258 项：256 项通过、2 项跳过；合集隔离测试共 251 项：242 项通过、9 项跳过，均无失败或错误。
新建 G4 bank 默认输出 256 Hz；训练及重建按 bank 配置使用对应采样率。
新增测试覆盖旧 100 Hz bank 的配置保护、160/200/250/256/500 Hz 实测网格转换、
时长与 10 Hz 测试节律保持、原始样本索引保留，以及 256 Hz 单 epoch 训练、checkpoint 重载和重建衔接。
训练衔接测试采用合成夹具和 mock 模拟器，不作为实测参数恢复证据。
原目录另用真实 AAL78 连接矩阵运行双时间尺度 JR：丢弃 1 秒 warm-up 后，
输出 1 秒、78×256 点的有限值轨迹，时间步长 1/256 秒。
未重新生成正式 bank 或重训真实数据集；1–40 Hz 分析频带保持原设定。
本轮修改了 bank.py、pipeline.py、两个测试文件和 G4 README；代码及测试在两个目录字节一致。
沿用现有重采样、滤波和 bank 配置传递流程，没有新增依赖或接口层。

以下保留此前各轮验证记录，测试总数以本节为准。


## 2026-10-31: inverse methods, anatomical supports, and nullspace dynamics

Isolated clean-copy suite: 390 tests; 380 passed, 10 explicitly skipped, zero failures/errors.
The original project root was absent from the import path. The root suite passed 395 tests with 2 explicit skips (397 total).
All 14 newly mirrored files were byte-identical at copy time; the collection now records 129 copied files and 112 Python files.
New coverage includes inverse estimators, observable/null recovery metrics, FEM LBO and full Green resolvents, experimental design, and dynamics.
No generated forward/basis archives, datasets, or experiment outputs were copied; no new dependencies were installed.
The pilot saved 4850 method/support estimates and 96 dynamic configurations. All 1150 SBL result records converged after targeted refinement.
See NULLSPACE_METHODS_STUDY.md for methods and the limits of the synthetic pilot.

- 更新日期：2026-10-24（NMM period 数据集、父身份划分、缓存与批量读取；G4方案）。
- Python源码：68个文件，全部语法解析通过；JSON 文件解析通过。
- 合集测试：共247项，238项通过，9项明确跳过；0失败、0错误。
- 原路径测试：共254项，252项通过，2项明确跳过；0失败、0错误。
- 测试在复制目录作为工作目录和首选导入路径的条件下运行；原项目根路径从导入搜索路径移除。
- 11个主要模块核对了实际`__file__`，全部来自本目录。
- 各轮代码同步详情见`COPY_MANIFEST.json`；本轮period功能12个代码／测试文件已核对原路径与合集字节一致。已更新来源及复制文件SHA256，文档保留合集专用说明。
- 没有在本目录生成模型、数据或字节码缓存；测试临时数据和编译缓存位于集合之外。

## 跳过项目

- `test_aal_cli.AtlasCLITests.test_aal_profile_selects_matching_connectivity_and_projection`：External AAL assets not supplied。
- `test_aal_cli.AtlasCLITests.test_custom_paths_remain_explicit_overrides`：External AAL assets not supplied。
- `test_aal_cli.AtlasCLITests.test_named_g2_atlas_rejects_custom_bank_identity_and_projection`：External AAL assets not supplied。
- `test_aal_cli.AtlasCLITests.test_same_size_reordered_projection_rejected_before_tvb`：External AAL assets not supplied。
- `test_aal_cli.AtlasCLITests.test_spike_preset_matches_core_defaults_and_accepts_overrides`：External AAL assets not supplied。
- `test_aal_tvb_assets.AALTVBTests.test_real_bundle_order_provenance_roundtrip_and_reproducibility`：Local AAL resources absent。
- `test_g3_generation.G3GenerationTests.test_real_tvb_seed_and_sampling`：Optional installed-TVB smoke test。
- `test_g4_atlas.AtlasTests.test_actual_bundle_preserves_sc_order_forward_projection_and_cortical_mask`：Local atlas not built。
- `test_simulation_pipeline.PipelineTests.test_real_high_level_engines`：Optional local anatomy/NMM/TVB integration。

## 验证范围

Period新增验证：整数采样点固定／滑动窗口、丢尾或报错、父身份连通分组、历史转换嵌套来源恢复、独立背景同fold且不同seed、选区／同轨迹分解／全网络模式、缓存字节预算、窗口局部解码、文件变更与校验和拒绝、pickle后worker缓存重置、线程batch和预取复现、区域PSP偏置不产生虚假动态空间活动。

实际AAL78低秩bank建立81条network配方、72条training-only partition配方及5条training-only独立背景配方。按10个相邻1秒窗解码再拼接，与完整10秒记录逐元素一致；抽样回放与batch检查通过，两级SNR吻合。缓存只限制保留的编码数组，不能视为总进程内存上限；NPZ冷读取仍解压整条编码载荷，未完成磁盘分块I/O或GPU吞吐优化。

G4仅新增明确标记PLANNED的适配与实测背景方案，未运行新的G4拟合、PCA或residual噪声模型，也未下载新EEG。

NMM存储新增验证：旧schema1兼容、新schema2的dense/int16/fixed-k解码、配置激活区及继承保护区完整保留、全记录抗混叠降采样、固定k只按矩阵维度截断、量化误差界、校验和和异常维度拒绝、原bank不可覆盖、派生视图保持父轨迹分组。

原路径用6条已有记录生成36个编码视图（AAL78、legacy994、旧G2单源尖波均覆盖），受保护区域均逐元素等于对应降采样float32参考；已验证旧G2压缩bank回放。当前64导EEG模型下计算了背景误差、PSD／协方差、可观测秩及source SNR条件误差。没有重新生成长NMM轨迹，也没有以这些误差直接宣称ESI准确率。sensor噪声编码保持原状。

配方新增验证：JSON往返与索引访问顺序无关的精确复现、五个随机流独立、显式空间支撑、同步波形、白噪声、峰值约束、配置生成不调用波形、按支撑划分、按划分随机访问、校验和及资源／版本冲突拒绝。原有配置四类输出数组在修改前后SHA256保持一致。

原路径实际生成128支撑／3,680配方（约6.1 MB，含代码快照）；约87.4%为多源。抽取33条实际生成、全部有限且重复读取一致；2条触发噪声峰值限制，实际SNR独立记录。该次单线程热读取与生成平均约0.46秒/条（2秒、250Hz），不是多worker或GPU训练吞吐测试。未生成默认标准规模72万配方、未启动训练，真实噪声未启用。

新增验证覆盖完整 patch 支撑不重叠、显式冲突与不可满足面积报错、随机种子复现、面积／邻接阶数阈值、扩散／收缩／扩散后回缩端点、配置映射、按指定 clip 选择旧 NMM 文件，以及空间调制后的 source/sensor SNR。

原路径的实际20,484顶点网格检查：3组各6个约12 cm²的G1 patch均无重叠；994区域与AAL78投影均保持设定3 dB源SNR。另实际运行G1六源与G2六源旧尖波回放CLI短样本，均无支撑重叠，设定参考定义下传感器SNR为10 dB。后者数据不打包进合集。

未安装新的lint／typecheck工具；环境未提供ruff或mypy，因此对应检查未运行。已执行语法解析、模块导入验证、完整单元测试及上述原路径实际资产短样本检查。

测试包含使用临时夹具的模拟、反演、bank、投影和SNR检查。
未复制真实解剖资产、EEG/NMM库或checkpoint，因此没有重新执行依赖这些资产的全规模实验。
Python依赖使用原工作区已有环境，没有重新安装；确切版本见`tested_environment.json`。
验证过程中的初始沙箱启动及Windows多进程测试启动器问题已经在集合外的验证脚本中处理；
上面报告的是修正启动器后的成功结果，不涉及修改复制版模型算法。

## 2026-11-12: opt-in G1 network presets

The exact publication tree passed isolated discovery: 617 tests, 606 passed,
11 optional/external-resource skips, zero failures or errors. Imports resolved
inside the published collection, without the original source tree.

The original and clean copies also passed real-fsaverage5 checks for all three
presets, two-second baselines, covariance reproduction, exact seeded replay and
18 metadata-only recipes. Corresponding source/sensor/baseline/covariance arrays
were byte-identical between the two copies. Existing defaults remain unchanged.

## 2026-11-12: opt-in G1 diversity sampling

Added Simulation_G1/diversity.py and opt-in spectral settings (rhythm_network_indices,
rhythm_network_fraction, network_lateralization, erp_polarity_mode). Existing presets and
legacy spectral modes (random/fixed ERP, ERSP with beta, multiscale) produced byte-identical
source, sensor and covariance arrays before and after the change on the fsaverage5 mesh.
The isolated suite ran 647 tests: 636 passed, 11 optional/external-resource skips, no failures.
160 diverse ERP samples (class200 and neuro_motifs) generated without error. Diversity
measurements and scope limits are in G1_NETWORK_PRESETS.md. Not tested here: the real
Gain_20k_FS leadfield and Desikan cortex mask (a placeholder leadfield and the fs5 flat-patch
mask were used); sampled settings are outside the presets' measured-EEG comparisons.
