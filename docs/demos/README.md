# G1 仿真演示

GIF 来自 Unitree G1 策略在 CPU MuJoCo 中生成的保存轨迹。渲染逐帧读取实际状态，使用跟随相机和平面背景。时间标记使用原轨迹时钟，循环在片段结束后回到起点。

| GIF | 原轨迹片段（秒） | 对应任务与结果 |
| --- | --- | --- |
| [行走](walk.gif) | 245–250 | 优化模型执行完整 261.30 秒参考，平面 RMSE 为 0.19607 m。[行走优化报告](WALK_OPTIMIZATION.md) |
| [跳跃](jump.gif) | 6–11 | 原跳跃参考的首 120 秒作为单独任务，通过全部 23 项检查。[120 秒验收证据](https://github.com/chase6305/SuperMimic-Reproduced/blob/44e8c2ff97c86bf7d3fc4fe5e5247a807692e8d9/docs/tasks/jump120-20261117.json) |
| [固定姿态保持](stand.gif) | 594–599 | 复位扰动训练版在默认初始化下完成 600 秒复验，平面 RMSE 为 0.00411 m。[600 秒验收证据](https://github.com/chase6305/SuperMimic-Reproduced/blob/44e8c2ff97c86bf7d3fc4fe5e5247a807692e8d9/docs/tasks/static-reset-600s-20261117c.json) |
| [固定姿态扰动恢复](stand-recovery.gif) | 0–5 | 第 8 组独立扰动的开头，初始状态含平移、转角和水平速度。该组最后 5 秒的平面 RMSE 从 0.201 m 降到 0.081 m。[评测记录](manifest.json) |
| [舞蹈预览](dance.gif) | 105–110 | 131.46 秒完整参考的翻转片段，严格技能验收未通过。[任务证据](https://github.com/chase6305/SuperMimic-Reproduced/blob/44e8c2ff97c86bf7d3fc4fe5e5247a807692e8d9/docs/tasks/readiness-baseline.json) |
| [格斗预览](fight.gif) | 20–25 | 244.86 秒完整参考的片段，严格技能验收未通过。[任务证据](https://github.com/chase6305/SuperMimic-Reproduced/blob/44e8c2ff97c86bf7d3fc4fe5e5247a807692e8d9/docs/tasks/readiness-baseline.json) |

完整 244.42 秒跳跃参考要求 12,221 步和至少 80% 的腾空时间精度。一版跑完全段并通过其余检查，腾空精度为 71.28%。另一版达到 72.93%，最差 1 秒末端位置 RMSE 为 0.340 m。三步仿真预判的实验版本跑完全段，分别达到 73.04% 和 0.325 m，末端误差限值为 0.25 m。两条常规策略归档做恒定时钟偏移的诊断，腾空精度最大变化小于 0.09 个百分点。表中的验收和动画使用独立的首 120 秒任务及原始物理时间戳。

## 固定姿态扰动恢复

恢复策略共享原策略的编码器和解码器主干。投影重力、角速度或平面锚点误差超过标准初始化的观测范围时，平滑混入续训的末层动作。标准初始化下复跑 600 秒，30,000 步轨迹与原策略逐字节一致。

在 12 组事先锁定的独立扰动中，两种策略均完成 30 秒，非足部地面受力子步均为零。恢复策略最后 5 秒的平面 RMSE 中位数从 0.140 m 降到 0.095 m，最差值从 0.201 m 降到 0.170 m。7 组误差下降，5 组误差上升。使用导出脚本重建后，12 组开发扰动、12 组独立扰动及标准初始化共 25 条轨迹和评分与原结果一致。同路径并发导出只发布一个完整包和对应的资源记录，错误检查点被拒绝后可在原路径重试。[完整指纹和逐组结果](manifest.json)

后续两批共 48 组扰动，以每轴 ±0.075 m 的位置偏移和 ±0.18 m/s 的水平初速度为采样范围。发布的恢复策略完成全部 48 组，非足部地面受力子步均为零，两批各自的最差平面 RMSE 为 0.283 m 和 0.234 m。在第二批的 32 组配对复跑中，原策略也全部完成，非足部地面受力子步均为零。恢复策略将最后 5 秒的平面 RMSE 中位数由 0.085 m 降至 0.072 m、最差值由 0.292 m 降至 0.234 m，22 组误差下降，10 组上升。续训候选在同一批中的中位数和最差值均增加，未达到复验门槛。[两批测量和验收条件](manifest.json)

## 渲染验证

GIF 的离屏缓冲按目标画幅分配，阴影贴图上限为 2048 像素。五段 GIF 在 Mesa llvmpipe 下用相同输入重复渲染，两次的时钟、轨迹摘要和 GIF 字节一致。在独立目录使用实际安装的 wheel 部署，行走完成 13,065 步，轨迹字节及评分与原记录一致，重渲染的源 GIF 也与当时的生成记录逐字节一致。

六段 GIF 均为 384 × 288、50 帧、5 秒循环。64 色渲染输出合计 3.68 MiB，经无损发布压缩后为 3.40 MiB，减少 7.5%。逐帧核对了解码后的 RGBA 像素、100 毫秒帧时长和无限循环设置。六段重新渲染并压缩后，发布文件逐字节一致。最初的同轨迹样片从 128 色试制参数切换到 64 色编码时，体积减少约 32%。MP4 对照的首帧与原实现逐像素一致。另测了 12 秒、25 FPS 的跳跃 GIF，输出 300 帧，采样进程树 RSS 峰值约为 733 MiB。

对同一段行走轨迹交替渲染三对，5 秒 GIF 的中位用时由 6.70 秒降到 4.67 秒，采样峰值内存中位数由 708 MiB 降到 352 MiB。60 秒、640 × 480、50 FPS 的边界复验生成了 3,000 帧，每帧 20 毫秒，采样峰值内存约 434 MiB。该次渲染用时约 254 秒。使用实际安装的 wheel 再次渲染，3,000 帧的 GIF 文件逐字节一致。

软件渲染复用 RGB 输出缓冲和时间标记的字体。五段源 GIF 及首帧图片均与该改动前逐字节一致。在三对 50 帧行走渲染中，绘制时间文字的中位用时从 19.5 毫秒降到 11.6 毫秒。

用实际 CLI 验证了相同输出路径的并发请求。已有动画与边车文件保持完整。起点越界或轨迹摘要不匹配时会返回错误并清理临时文件。

调用进程已加载 MuJoCo 或 PyOpenGL 的图形后端时，渲染使用独立的软件 EGL 子进程。真实复验覆盖无显示器的 GLFW、预载的 PyOpenGL GLX 和正在使用的 EGL 上下文。EGL 调用方保留了当前上下文和环境变量，生成的行走 GIF 与渲染归档逐字节一致。资源监控覆盖子进程，中断时回收进程组。行走和固定姿态恢复均验证了起点越界后在原路径重试。

预载 GLFW 的调用在 FFmpeg 正在编码时收到中断。软件渲染和编码进程均退出，发布目录仅保留中断资源记录和测试日志。随后在原路径成功重试，行走 GIF 与渲染归档逐字节一致。

## 再生成

准备可信的导出包和对应部署轨迹。下例使用行走演示的本机源文件，其他片段使用表中的起点和各自输入。历史片段的输入路径相对于生成它们的工作区。使用独立工作树时可传入对应的绝对路径。

```bash
./supermimic render --bundle runs/opt-7h/walk-final/mixed-compact-tempo-child-075/bundle \
  --trajectory runs/opt-7h/walk-final/mixed-compact-tempo-child-075/deploy/trajectory.npz \
  --start-seconds 245 --seconds 5 --width 384 --fps 10 \
  --output runs/my-g1-demo/walk-render.gif

gifsicle -O3 -Okeep-empty \
  --output runs/my-g1-demo/walk.gif runs/my-g1-demo/walk-render.gif
```

README 发布文件使用 Gifsicle 1.93 压缩。可直接播放 `walk-render.gif`，或继续压缩以复现发布文件。 [Gifsicle 参数说明](https://www.lcdf.org/gifsicle/man.html)

| 演示 | `--bundle` | `--trajectory` |
| --- | --- | --- |
| 行走 | `runs/opt-7h/walk-final/mixed-compact-tempo-child-075/bundle` | `runs/opt-7h/walk-final/mixed-compact-tempo-child-075/deploy/trajectory.npz` |
| 跳跃 | `exports/g1-tasks-20261117b/jump120/bundle` | `exports/g1-tasks-20261117b/jump120/evidence/trajectory.npz` |
| 固定姿态保持 | `exports/g1-tasks-20261117c/stand-hold-600-reset040/bundle` | `exports/g1-tasks-20261117c/stand-hold-600-reset040/evidence/trajectory.npz` |
| 固定姿态扰动恢复 | `runs/opt-18h/release-standing/concurrent-published-source/bundle` | `runs/opt-18h/release-standing-concurrent/runs/fresh-08/trajectory.npz` |
| 舞蹈 | `exports/g1-tasks-20261117/dance-preview/bundle` | `exports/g1-tasks-20261117/dance-preview/evidence/trajectory.npz` |
| 格斗 | `exports/g1-tasks-20261117/fight-preview/bundle` | `exports/g1-tasks-20261117/fight-preview/evidence/trajectory.npz` |

[演示指纹](manifest.json)记录渲染参数，以及源 GIF、发布 GIF、解码像素、轨迹、部署结果、契约和检查点的 SHA-256。

使用可信的原固定姿态检查点和恢复头检查点可以重建恢复推理包。下例从本地原固定姿态参考生成第 8 组复位参考，只改动第 0 帧。12 组独立扰动参考均已用同一命令重建并核对文件指纹。各组初始偏移、速度和转角见 [演示指纹](manifest.json)。

```bash
.venv/bin/python -I scripts/export_stand_recovery.py \
  --base-bundle exports/g1-tasks-20261117c/stand-hold-600-reset040/bundle \
  --base-checkpoint runs/task-optimization-20261117c/stand-reset040-xy400-head-h32/training/ckpt_latest.pt \
  --recovery-checkpoint runs/opt-7h/walk-training/18h-standing-perturbed-recovery/training/ckpt_0019000.pt \
  --output runs/my-stand-recovery

.venv/bin/python -I scripts/data/prepare_stand_perturbation.py \
  --source exports/g1-tasks-20261117c/stand-hold-600-reset040/reference.npz \
  --initialization -0.06426 -0.04394 0.02967 -0.16439 0.1502 -2.32041 1.9147 \
  --output runs/my-stand-recovery/fresh-08.npz

./supermimic deploy --bundle runs/my-stand-recovery/bundle \
  --motion runs/my-stand-recovery/fresh-08.npz \
  --output runs/my-stand-recovery/fresh-08

./supermimic render --bundle runs/my-stand-recovery/bundle \
  --trajectory runs/my-stand-recovery/fresh-08/trajectory.npz \
  --start-seconds 0 --seconds 5 --width 384 --fps 10 \
  --output runs/my-stand-recovery/stand-recovery-render.gif

gifsicle -O3 -Okeep-empty \
  --output runs/my-stand-recovery/stand-recovery.gif \
  runs/my-stand-recovery/stand-recovery-render.gif
```

动作参考来源于 Ubisoft La Forge 的 LAFAN1 动作集及 Unitree 重定向版本。机器人和场景资产来自 Unitree 与固定版本的 mjlab。来源和许可见 [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)、[Unitree 重定向版](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)和[机器人资产许可](../../src/supermimic/licenses/Unitree-BSD-3-Clause.txt)。
