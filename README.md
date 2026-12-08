# COMP0212 — Base ODE + Independent Parallel Factors (94 sessions)

## 这次已完成的范围
仅完成 **Baseline ODE**，和 **六类独立 Factor**：Course、Sunny、Rain、Temperature、Afternoon、Exam Distance。
**没有任何 Combined Model（两个或更多不同 Factor 共同拟合）**。每次拟合都从同一个基础 ODE 出发，独立估计该 Factor 系数。

## 怎么运行
把压缩包解压后，进入本文件夹，在 VS Code Terminal 输入：

```bash
pip install numpy scipy matplotlib
python parallel_ode_only.py
```

程序会重新生成 `Parallel_Results/`。输入文件保持同级：
- `combined_courses.csv`：**最后确定的 94 节课**及 Sunny、温度、上下午、考试距离、四个课程 One-hot 等因素。
- `RAI_attendance_clean_96.csv`：早期 96 节原始签到数据；只取与最终 94 节匹配的行。这并不意味着用 96 节训练。
- `UCL_East_class_weather.csv`：早期 96 节天气表；只匹配 94 节。`rain_at_start_hour` 决定 Rain=1/0；与 `rain>0` 逐行核验一致。

三张输入表利用 **日期 + 课程 + 上午/下午** 一一对应。若有重复或漏项，程序会直接报错，不默默错配。

## 数学方法
基础 ODE：

`A(t) = A_eq + (A0-A_eq) * exp(-k*t)`，其中 `t = teaching_week - 1`。

利用第 1–8 周的 **weekly pooled** 实际签到率拟合 `A0, A_eq, k`。

每个独立 Factor 分别拟合：

`p_i = sigmoid(logit(A(t_i)) + X_i @ beta_factor)`

使用第 1–8 周每节课的 `(Attended, Total)`，以二项似然估计独立 Factor 系数；以第 9–10 周的 **逐节课堂签到率** 计算 MAE/RMSE。这些系数是 **log-odds 调整项**，不能直接作为“签到率加/减多少个百分点”。

- Course：4 个课程独立 offsets，每节课恰有一个课程取 1。
- Sunny：1=晴天，0=非晴天。
- Rain：1=上课开始的对应小时下雨，0=未下雨（来源 `rain_at_start_hour`）。
- Temperature：体感温度（°C），用**第 1–8 周训练平均温度**进行中心化；每 1°C 一单位。
- Afternoon：上课开始时间 >= 12:00 为 1，否则为 0；上午为基准。
- Exam Distance：照原表使用 `classes_until_exam` 原始数值（单位是**剩余课堂数量，不是周**）；**0 的业务含义仍需与组员确认**，可能不等于“当天考试”。目前是探索性连续变量，不做额外解释。

请注意：一个 Factor 的独立系数，与将它和 Course、其他 Factor 一起联合拟合的系数**可能不同**。将来组合时需重新联合拟合。

## 划分与验证
- 最终 94 节：第 1–8 周 76 节（用于拟合）；第 9–10 周 18 节（测试）。
- 没有基于测试结果筛选组合，也没有拟合任何 Combined Models。
- MAE：每节课预测签到率的平均绝对差（0.10 = 10 个百分点）。
- RMSE：更强调少量较大的预测误差。
- 第 9–10 周 **没有雨天记录（18/18 节 Rain=0）**，因此 ODE+Rain 在测试集上的预测与 Baseline 完全相同；**不能从这个结果断言雨天没有影响**。
- 课程和上下午可能相关；各单因素系数不能理解为控制其他因素后的因果影响。
- 不应将前八周的拟合评价当作最终泛化验证。

## 输出文件如何使用
`Parallel_Results/`：
- `01_Baseline_4_courses.png`：Baseline 逐节课预测，四门课各一个面板。
- `02_Course_4_courses.png` ~ `07_Exam_Distance_4_courses.png`：6 个 Parallel 模型的逐节课堂图，包含灰色 Baseline 参考线。
- `08_Parallel_Model_Comparison.png`：第 9–10 周 MAE/RMSE 模型对比。
- `parallel_factor_coefficients.csv`：各模型独立 Factor 的 log-odds 系数、odds ratio。
- `holdout_model_comparison.csv`：7 个模型的 MAE/RMSE。
- `session_predictions.csv`：94 行，含原始真实签到率、每节真实人数、六类输入特征、七个预测概率列，方便交给组员做模型比较或 Monte Carlo。
- `model_parameters.json`：基础 ODE 参数、各个 Parallel 模型分别的系数、定义与测试误差，方便程序读取。**不是组合后的总系数**。

## 模型拟合结果（这次实际运行）

| Model | MAE | RMSE |
|---|---:|---:|
| Baseline | 0.13016 | 0.15452 |
| Course | 0.10238 | 0.12750 |
| Sunny | 0.13174 | 0.15522 |
| Rain | 0.13016 | 0.15452 |
| Temperature | 0.13083 | 0.15484 |
| Afternoon | 0.13732 | 0.15747 |
| Exam Distance | 0.14912 | 0.16892 |

在这份数据的最后两周，Course 独立模型误差最小；这并不自动决定未来要组合哪些 Factor。

## 后续（本次没有执行）
你与组员讨论希望组合哪些 Factor 后，另外新建 Combined 模型并联合重新拟合；不要直接混合独立模型参数。
