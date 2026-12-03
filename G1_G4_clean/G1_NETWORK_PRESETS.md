# G1静息与分布式ERP预设

以下预设显式启用，普通G1调用的默认参数保持不变。

| 预设 | 用途 | 证据范围 |
|---|---|---|
| `rest_calibrated` | LBO＋network静息；空间长度40 mm、1/f指数1.6、alpha10.5 Hz/宽度1.5 Hz/相对功率0.2 | arithmetic有限受试者上选参及分开确认；综合误差改善约24.2%，不代表所有静息状态 |
| `rest_lbo` | 纯LBO静息，空间长度20 mm、同一频谱参数 | 有竞争力的家族候选，保留作比较 |
| `erp_network` | 共享network＋35 mm测地子区域、多个ERP时间成分、独立静息背景 | 机制验证：有效秩及拓扑变化改善；尚未完成标准ERP实测验证 |

默认256 Hz、2秒事件、2秒baseline、独立白measurement noise、active-RMS SNR20 dB、OAS covariance。`alpha_power_ratio=0.2`是相对非周期成分的生成参数，不是最终sensor中20%功率的保证。PhysioNet闭眼PSD在当前静息配置下反而偏差增大，应对强alpha状态另行标定。

## Python

```python
from Simulation_G1.presets import make_g1_config

config = make_g1_config(
    'rest_calibrated',
    resource_root=r'E:\SourceDataGeneration',
    random_seed=42,
    spectral={'alpha_power_ratio': 0.1},  # 显式覆盖，其余谱设置保留
)
sample = simulator.generate_sample(config)
```

`simulator`使用已有G1SourceSimulator，必须装载与basis/network顶点顺序一致的皮层和leadfield。资源默认相对当前代码项目根目录；代码合集单独使用时，通过`resource_root`指向外部资源所在项目根目录。构造配置不自动下载资源，生成时检查文件、网格与资源身份。

预设资源：`generated_simulation_dataset/G1_spectral_validation/fsaverage5_lbo256.npz`和`projected_source_priors/fsaverage5_20k/neuro_motifs/neuro_motifs_fsaverage5_20k_source_priors_signed_maxabs.npz`。可通过`spectral`显式替换路径及`network_indices`；替换后的组合不自动继承原验证结论。

## 统一CLI

```powershell
.\.venv\Scripts\python.exe simulate_source_sensor.py --engine g1 --g1-preset rest_calibrated --resource-root E:\SourceDataGeneration --random-seed 42 --sample-id rest_example
.\.venv\Scripts\python.exe simulate_source_sensor.py --engine g1 --g1-preset erp_network --resource-root E:\SourceDataGeneration --random-seed 43 --sample-id erp_example
```

显式`--srate-hz`、`--duration-s`、`--sensor-snr-db`、`--covariance-estimator`等参数优先于预设。`--g1-spectral-config`提供局部谱JSON覆盖。使用预设时不再同时传`--source-type`，两者冲突会报错；`--resource-root`仅供预设资源使用，普通调用仍使用`--anatomy-dir`等参数。

## 配方与监督目标

`python -m Simulation_G1.network_recipes`生成配置型数据集，可用已有`RecipeDataset`读取；生成组在train/val/test间隔离，同一组的预设和时间/噪声变体不跨组。这不代表解剖支撑或network map互不重叠，尤其静息目标覆盖同一皮层。具体可用参数见模块`--help`。

```powershell
python -m Simulation_G1.network_recipes --resource-root E:\SourceDataGeneration --output generated_simulation_dataset/network_recipes --n-groups 30 --variants-per-group 3
```

新配方冻结资源hash和生成器代码快照；读取旧配方时不要绕过版本校验，应使用其原代码快照。这个配方入口目前支持相对幅度和合成sensor噪声；物理幅度或注册真实噪声配置会明确报错。

`erp_network`以`erp_roi_power_ratio`控制主ROI中前景/背景功率比（预设8，即+9 dB；原为2，ERP在大部分皮层弱于背景）；不同时使用`erp_amplitude`。当前不支持与额外multiscale残差叠加，避免未经验证的混合被静默启用。

静息预设以整个静息场作为`source_foreground`目标，其baseline不含这一目标，只含measurement noise。ERP主、次级响应均属于前景，baseline含背景而无ERP。新模式的source空间ROI功率比、基线与中心化规则写入manifest；sensor参考和时间中心化可能带来事件前常量偏移，不能据此判定提前激活。

这些预设不更改G2–G4。真实单位仍需显式物理幅度标定；默认是相对活动。所有实测适配结论均限于报告中的图谱、head model、通道与预处理范围。

## 接入验证（2026-11-12）

原路径与`G1_G4_clean`均完成fsaverage5真实网格检查：三个预设各生成64×512 sensor、64×512 baseline及64×64 covariance，完整样本QC通过，相同种子精确复现。两份代码输出逐数组hash一致。另生成18条配置型配方并重放三类预设，确认生成组不跨train/val/test。

原路径G1测试105项、配方测试38项通过；合集G1测试101项、配方测试38项通过（合集不包含4项研究指标/选模测试）。共享CLI回归16项和事务保存7项通过。

接入前相关源码已归档到`reports/G1_WX_preintegration_sources_20261112`，原实验结果未覆盖。新模式生成器身份已更新；这不是自动迁移旧配方。


## 多样性采样（可选，2026-11-12）

上述预设各自固定一种频谱、一个空间尺度和network `[3,5,6]`；`erp_network`的主响应总在第一个map（Motif_04）。`Simulation_G1/diversity.py`按生成组采样空间设置、按样本采样时间/频谱设置。未调用时任何输出不变：现有预设和旧谱模式（random/fixed ERP、ERSP+beta、multiscale）的source、sensor、covariance逐字节一致。

| 层级 | 采样内容 | 默认范围 |
|---|---|---|
| 生成组 | network数及顺序（首个为ERP主network） | 静息1–4个，ERP取前1–3个 |
| 生成组 | `network_fraction`、`spatial_length_mm` | 0.1–0.6；12–48 mm（对数均匀） |
| 生成组 | 半球偏侧化`network_lateralization`（概率0.5） | 每个network −0.8…0.8 |
| 生成组 | 节律network`rhythm_network_indices`/`rhythm_network_fraction`（概率0.6） | 1–2个map；0.3–0.8 |
| 生成组 | `erp_local_width_mm` | 20–50 mm |
| 样本 | 1/f指数、alpha中心/宽度/功率比 | 1.0–2.0；8–12.5 Hz；0.8–2.5 Hz；0.03–1.5（对数） |
| 样本 | beta（概率0.5） | 14–26 Hz，宽2–5 Hz，功率比0.02–0.3（对数） |
| 样本 | ERP潜伏期、宽度、成分间隔、次级增益、ROI功率比、抖动 | 60–300 ms；30–100 ms；100–300 ms；0.05–0.5；2–32（对数）；0–30 ms |
| 样本 | ERP极性`erp_polarity_mode='random'` | 每列随机符号，幅度0.5–1；主共享map幅度1 |

范围是成人EEG的合理区间，不是拟合后验；三个预设的取值都在范围内。采样组合超出预设的实测EEG比较范围。`RANGES`可整体或逐项覆盖。

新增谱设置（均可单独使用，默认不启用）：

- `rhythm_network_indices`、`rhythm_network_fraction`：alpha/beta使用独立的network map和混合比例，不再与1/f背景同一空间分布；ERSP调制随之定位。
- `network_lateralization`：每个network一个值l∈[−1,1]，两个网格分量（Brainstorm顺序为左、右半球）幅度分别乘√(1+l)、√(1−l)，再归一化；需要两半球网格。
- `erp_polarity_mode`：`fixed`（默认，原`[1,−0.7,1]`模式）或`random`；随机极性来自waveform种子的独立子流，不改变其他抽样。

```python
from Simulation_G1.diversity import make_diverse_g1_config

config = make_diverse_g1_config('erp_network', seed=7, group_seed=3, library='class200',
                                resource_root=r'E:\SourceDataGeneration')
```

`group_seed`相同的样本共享network、空间尺度、偏侧化与节律map；显式`spectral`覆盖优先于采样值。`library`可选`neuro_motifs`（15个，默认）或`class200`（200个CLASS map，约45个有效独立方向）。

```powershell
python -m Simulation_G1.network_recipes --resource-root E:\SourceDataGeneration --output generated_simulation_dataset/network_recipes_diverse --n-groups 300 --variants-per-group 3 --diversity broad --network-library class200
```

配方中组级采样写入`supports.jsonl`的`diversity_group`，样本级取值写入每行`config.spectral`，manifest记录范围与版本。组仍整体划分到train/val/test；同一组的不同预设共享network（ERP取其前缀）。显式`network_indices`覆盖会丢弃采样的偏侧化，除非同时显式给出。

### 多样性测量（本地fsaverage5网格，256个LBO模态，fs5 flat-patch皮层掩膜，随机leadfield，仅source空间）

每个预设40个样本，每样本一个生成组。空间有效维数为前景场快照的参与率（面积加权）；峰值parcel为68个球面k-means parcel中时间平均功率最大者。基线中alpha峰标准差约0.5–0.7 Hz来自2秒窗口的估计噪声。

| 指标 | rest_calibrated 原→新 | rest_lbo 原→新 | erp_network 原→新 |
|---|---|---|---|
| 空间有效维数 | 18.5 → 36.9 | 61.5 → 52.9 | 3.0 → 21.9 |
| 功率图样本间平均相关 | 0.41 → 0.15 | 0.07 → 0.10 | 0.91 → 0.06 |
| 峰值parcel数（/68） | 16 → 20 | 16 → 12 | 2 → 28 |
| 1/f指数标准差 | 0.03 → 0.29 | 0.02 → 0.29 | 0.04 → 0.39 |
| alpha相对功率标准差 | 0.02 → 0.14 | 0.01 → 0.15 | 0.02 → 0.14 |
| ERP GFP峰潜伏期标准差 | – | – | 15 → 108 ms |

改用`class200`后，rest_calibrated空间有效维数为59.6，erp_network为28.0。rest_lbo的空间维数略降：采样尺度中位数约24 mm，比预设20 mm更平滑；它增加的是尺度与频谱多样性。ERP压力测试：两种库共160个完整样本（含sensor）均成功，实现的ROI功率比与请求值相对误差<1e-4。

局限：network map均较宽（一半能量覆盖约180 cm²），所以network级活动仍是大尺度；节律map从整个库中均匀抽取，会出现非后部alpha，提高覆盖面但不代表典型静息分布。局灶patch、更多时间动力学属于G2–G5。
