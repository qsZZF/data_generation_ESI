# G3 使用入口

本模块负责产生区域NMM轨迹。对外通常使用根目录的
[`nmm_simulation.py`](../nmm_simulation.py)，由统一接口处理缓存、投影和两级SNR。

```powershell
python -m Simulation_G3.g3_tvb_core --help
python -m Simulation_G3.generate_nmm_bank --help
python -m Simulation_G3.prepare_aal_tvb --help
```

准备好[外部资产](../EXTERNAL_ASSETS.md)后，使用`--atlas aal78`选择78个皮层分区；
不指定时保留原998→994方案。低层接口支持自定义连接文件和输出映射。

`--atlas full998`输出全部998个TVB区域（原始顺序，不做994重排）。原方案丢弃的区域
7（rLOF）、325（rPCUN）、921（lTP）、949（lMT）由`prepare_full998.py`在fsaverage5上恢复：
其余顶点保持原994映射，四个区域取最近TVB中心的顶点（共43个，各8–13个）。边界为近似，
来源与校验见`anatomy/FS_998_to_20k.manifest.json`。旧尖波库只有994列，G2使用full998需配合
`--nmm-bank`。

命名atlas的资产位置均可选：`--anatomy-dir`（代替`<root>/Anatomy`，含994映射与AAL包）、
`--projection-path`、`--connectivity-path`；bank计划可写`anatomy_dir`/`projection_path`，
`NMMSimulationConfig`有`anatomy_dir`/`projection_path`。换位置不换身份：映射须与命名atlas的
校验和一致（默认位置有文件时以其为准，否则用`atlas_profiles.PROJECTION_SHA256`）。

| 文件 | 用途 |
|---|---|
| `g3_tvb_core.py` | TVB轨迹生成、预热丢弃与采样 |
| `tvb_jr.py` | 稳定JR方程与保留延迟的稀疏耦合 |
| `atlas_profiles.py` | 命名分区、顺序和资产校验 |
| `prepare_aal_tvb.py` | 从已有AAL/SC资产导出TVB连接包 |
| `prepare_full998.py` | 由994映射与998连接构建全998区顶点映射 |
| `generate_nmm_bank.py` | 根据显式JSON计划生成并校验bank |
| `nmm_sources.py` | 统一接口的bank/cache/online provider |
| `compare_spike_bank.py` | 与旧G2库对比，需要另行提供旧库及区域选择JSON |
| `evaluate_aal_pilot.py` | 评估固定AAL三记录试验，需要先按计划生成bank |

`nmm_bank_plan.example.json`为通用计划；`aal78_pilot_plan.json`为AAL示例；
`spike_comparison_plan.json`保留先前固定六区对照参数；`nmm_unified_example.json`
由根目录统一入口读取。预设名不是对任意输出波形的检测结果。

历史结果图和生成数据不随本代码集合附带。重复运行实验需生成新数据或显式
指定外部bank。更改代码或参数后，原缓存若身份不匹配，应建立新bank。
