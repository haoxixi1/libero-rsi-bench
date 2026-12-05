# DeepSeek 开发交互

按原始回复 ID 去重，共 72 次调用，370 个图片附件位置，194 张不同 PNG。下表中的输入为当时用户文字。每个调用目录还保存了系统指令、采样参数、图片标签与顺序、原始回执，以及实际留存的模型附加输出。图片按字节哈希共用一份，避免在历轮请求中重复提交。运行 [inspect_call.py](../inspect_call.py) 可恢复每个请求的完整 JSON，并与发送前的 SHA-256 对照。V6 和 V6.1 的 seed-static-repair 均有原始请求与回答。对应的两个 SQLite 账本中，state 和 trials 表都为零行，无法从这些账本查到试运行结果。

[版本进程](history.md) · [机器可读调用总表](calls.csv) · [最终六轮逐轮决定](promotion.csv) · [逐起点比较](development-pairs.csv)

## V2

| 调用 | 用途 | 印证材料 |
|---|---|---|
| seed | 生成初版 | [输入](calls/V2/seed/input.txt) · [系统与图序](calls/V2/seed/request-parts.json) · [回答](calls/V2/seed/response.txt) · [当时的开发记录](outcomes/V2/seed.json) |
| v0-static-contract-fix | 静态修正 | [输入](calls/V2/v0-static-contract-fix/input.txt) · [系统与图序](calls/V2/v0-static-contract-fix/request-parts.json) · [回答](calls/V2/v0-static-contract-fix/response.txt) · [当时的开发记录](outcomes/V2/seed.json) |
| round-01 | RSI 策略候选 | [输入](calls/V2/round-01/input.txt) · [系统与图序](calls/V2/round-01/request-parts.json) · [回答](calls/V2/round-01/response.txt) · [当时的开发记录](outcomes/V2/seed.json) |
| round-02 | RSI 策略候选 | [输入](calls/V2/round-02/input.txt) · [系统与图序](calls/V2/round-02/request-parts.json) · [回答](calls/V2/round-02/response.txt) · [当时的开发记录](outcomes/V2/seed.json) |
| round-03 | RSI 策略候选 | [输入](calls/V2/round-03/input.txt) · [系统与图序](calls/V2/round-03/request-parts.json) · [回答](calls/V2/round-03/response.txt) · [当时的开发记录](outcomes/V2/seed.json) |
| round-04 | RSI 策略候选 | [输入](calls/V2/round-04/input.txt) · [系统与图序](calls/V2/round-04/request-parts.json) · [回答](calls/V2/round-04/response.txt) · [当时的开发记录](outcomes/V2/seed.json) |
| round-05 | RSI 策略候选 | [输入](calls/V2/round-05/input.txt) · [系统与图序](calls/V2/round-05/request-parts.json) · [回答](calls/V2/round-05/response.txt) · [当时的开发记录](outcomes/V2/seed.json) |
| round-06 | RSI 策略候选 | [输入](calls/V2/round-06/input.txt) · [系统与图序](calls/V2/round-06/request-parts.json) · [回答](calls/V2/round-06/response.txt) · [当时的开发记录](outcomes/V2/seed.json) |
| round-07 | RSI 策略候选 | [输入](calls/V2/round-07/input.txt) · [系统与图序](calls/V2/round-07/request-parts.json) · [回答](calls/V2/round-07/response.txt) · [当时的开发记录](outcomes/V2/seed.json) |
| round-08 | RSI 策略候选 | [输入](calls/V2/round-08/input.txt) · [系统与图序](calls/V2/round-08/request-parts.json) · [回答](calls/V2/round-08/response.txt) · [当时的开发记录](outcomes/V2/seed.json) |
| round-09 | RSI 策略候选 | [输入](calls/V2/round-09/input.txt) · [系统与图序](calls/V2/round-09/request-parts.json) · [回答](calls/V2/round-09/response.txt) · [当时的开发记录](outcomes/V2/seed.json) |
| round-10 | RSI 策略候选 | [输入](calls/V2/round-10/input.txt) · [系统与图序](calls/V2/round-10/request-parts.json) · [回答](calls/V2/round-10/response.txt) · [当时的开发记录](outcomes/V2/seed.json) |

## V3

| 调用 | 用途 | 印证材料 |
|---|---|---|
| seed | 生成初版 | [输入](calls/V3/seed/input.txt) · [系统与图序](calls/V3/seed/request-parts.json) · [回答](calls/V3/seed/response.txt) · [当时的开发记录](outcomes/V3/seed.json) |
| round-01 | RSI 策略候选 | [输入](calls/V3/round-01/input.txt) · [系统与图序](calls/V3/round-01/request-parts.json) · [回答](calls/V3/round-01/response.txt) · [当时的开发记录](outcomes/V3/round-01.json) |

## V3.1

| 调用 | 用途 | 印证材料 |
|---|---|---|
| round-01 | RSI 策略候选 | [输入](calls/V3.1/round-01/input.txt) · [系统与图序](calls/V3.1/round-01/request-parts.json) · [回答](calls/V3.1/round-01/response.txt) · [当时的开发记录](outcomes/V3.1/round-01.json) |
| round-02 | RSI 策略候选 | [输入](calls/V3.1/round-02/input.txt) · [系统与图序](calls/V3.1/round-02/request-parts.json) · [回答](calls/V3.1/round-02/response.txt) · [当时的开发记录](outcomes/V3.1/round-02.json) |
| round-03 | RSI 策略候选 | [输入](calls/V3.1/round-03/input.txt) · [系统与图序](calls/V3.1/round-03/request-parts.json) · [回答](calls/V3.1/round-03/response.txt) · [当时的开发记录](outcomes/V3.1/round-03.json) |
| round-04 | RSI 策略候选 | [输入](calls/V3.1/round-04/input.txt) · [系统与图序](calls/V3.1/round-04/request-parts.json) · [回答](calls/V3.1/round-04/response.txt) · [当时的开发记录](outcomes/V3.1/round-04.json) |
| round-05 | RSI 策略候选 | [输入](calls/V3.1/round-05/input.txt) · [系统与图序](calls/V3.1/round-05/request-parts.json) · [回答](calls/V3.1/round-05/response.txt) · [当时的开发记录](outcomes/V3.1/round-05.json) |

## V4

| 调用 | 用途 | 印证材料 |
|---|---|---|
| seed | 生成初版 | [输入](calls/V4/seed/input.txt) · [系统与图序](calls/V4/seed/request-parts.json) · [回答](calls/V4/seed/response.txt) · [当时的开发记录](outcomes/V4/seed.json) |
| round-01 | RSI 策略候选 | [输入](calls/V4/round-01/input.txt) · [系统与图序](calls/V4/round-01/request-parts.json) · [回答](calls/V4/round-01/response.txt) · [当时的开发记录](outcomes/V4/round-01.json) |
| round-02 | RSI 策略候选 | [输入](calls/V4/round-02/input.txt) · [系统与图序](calls/V4/round-02/request-parts.json) · [回答](calls/V4/round-02/response.txt) · [当时的开发记录](outcomes/V4/round-02.json) |
| round-03 | RSI 策略候选 | [输入](calls/V4/round-03/input.txt) · [系统与图序](calls/V4/round-03/request-parts.json) · [回答](calls/V4/round-03/response.txt) · [当时的开发记录](outcomes/V4/round-03.json) |
| round-04 | RSI 策略候选 | [输入](calls/V4/round-04/input.txt) · [系统与图序](calls/V4/round-04/request-parts.json) · [回答](calls/V4/round-04/response.txt) · [当时的开发记录](outcomes/V4/round-04.json) |
| round-05 | RSI 策略候选 | [输入](calls/V4/round-05/input.txt) · [系统与图序](calls/V4/round-05/request-parts.json) · [回答](calls/V4/round-05/response.txt) · [当时的开发记录](outcomes/V4/round-05.json) |
| round-06 | RSI 策略候选 | [输入](calls/V4/round-06/input.txt) · [系统与图序](calls/V4/round-06/request-parts.json) · [回答](calls/V4/round-06/response.txt) · [当时的开发记录](outcomes/V4/round-06.json) |
| round-07 | RSI 策略候选 | [输入](calls/V4/round-07/input.txt) · [系统与图序](calls/V4/round-07/request-parts.json) · [回答](calls/V4/round-07/response.txt) · [当时的开发记录](outcomes/V4/round-07.json) |
| round-08 | RSI 策略候选 | [输入](calls/V4/round-08/input.txt) · [系统与图序](calls/V4/round-08/request-parts.json) · [回答](calls/V4/round-08/response.txt) · [当时的开发记录](outcomes/V4/round-08.json) |
| round-09 | RSI 策略候选 | [输入](calls/V4/round-09/input.txt) · [系统与图序](calls/V4/round-09/request-parts.json) · [回答](calls/V4/round-09/response.txt) · [当时的开发记录](outcomes/V4/round-09.json) |
| round-10 | RSI 策略候选 | [输入](calls/V4/round-10/input.txt) · [系统与图序](calls/V4/round-10/request-parts.json) · [回答](calls/V4/round-10/response.txt) · [当时的开发记录](outcomes/V4/round-10.json) |

## V5

| 调用 | 用途 | 印证材料 |
|---|---|---|
| seed | 生成初版 | [输入](calls/V5/seed/input.txt) · [系统与图序](calls/V5/seed/request-parts.json) · [回答](calls/V5/seed/response.txt) · [当时的开发记录](outcomes/V5/seed.json) |
| round-01 | RSI 策略候选 | [输入](calls/V5/round-01/input.txt) · [系统与图序](calls/V5/round-01/request-parts.json) · [回答](calls/V5/round-01/response.txt) · [当时的开发记录](outcomes/V5/round-01.json) |
| round-02 | RSI 策略候选 | [输入](calls/V5/round-02/input.txt) · [系统与图序](calls/V5/round-02/request-parts.json) · [回答](calls/V5/round-02/response.txt) · [当时的开发记录](outcomes/V5/round-02.json) |
| round-03 | RSI 策略候选 | [输入](calls/V5/round-03/input.txt) · [系统与图序](calls/V5/round-03/request-parts.json) · [回答](calls/V5/round-03/response.txt) · [当时的开发记录](outcomes/V5/round-03.json) |
| round-04 | RSI 策略候选 | [输入](calls/V5/round-04/input.txt) · [系统与图序](calls/V5/round-04/request-parts.json) · [回答](calls/V5/round-04/response.txt) · [当时的开发记录](outcomes/V5/round-04.json) |
| round-05 | RSI 策略候选 | [输入](calls/V5/round-05/input.txt) · [系统与图序](calls/V5/round-05/request-parts.json) · [回答](calls/V5/round-05/response.txt) · [当时的开发记录](outcomes/V5/round-05.json) |
| round-06 | RSI 策略候选 | [输入](calls/V5/round-06/input.txt) · [系统与图序](calls/V5/round-06/request-parts.json) · [回答](calls/V5/round-06/response.txt) · [当时的开发记录](outcomes/V5/round-06.json) |
| round-07 | RSI 策略候选 | [输入](calls/V5/round-07/input.txt) · [系统与图序](calls/V5/round-07/request-parts.json) · [回答](calls/V5/round-07/response.txt) · [当时的开发记录](outcomes/V5/round-07.json) |
| round-08 | RSI 策略候选 | [输入](calls/V5/round-08/input.txt) · [系统与图序](calls/V5/round-08/request-parts.json) · [回答](calls/V5/round-08/response.txt) · [当时的开发记录](outcomes/V5/round-08.json) |
| round-09 | RSI 策略候选 | [输入](calls/V5/round-09/input.txt) · [系统与图序](calls/V5/round-09/request-parts.json) · [回答](calls/V5/round-09/response.txt) · [当时的开发记录](outcomes/V5/round-09.json) |
| round-10 | RSI 策略候选 | [输入](calls/V5/round-10/input.txt) · [系统与图序](calls/V5/round-10/request-parts.json) · [回答](calls/V5/round-10/response.txt) · [当时的开发记录](outcomes/V5/round-10.json) |

## V6

| 调用 | 用途 | 印证材料 |
|---|---|---|
| seed | 生成初版 | [输入](calls/V6/seed/input.txt) · [系统与图序](calls/V6/seed/request-parts.json) · [回答](calls/V6/seed/response.txt) · [当时的开发记录](outcomes/V6/seed.json) |
| seed-static-repair | 静态修正 | [输入](calls/V6/seed-static-repair/input.txt) · [系统与图序](calls/V6/seed-static-repair/request-parts.json) · [回答](calls/V6/seed-static-repair/response.txt) · [当时的开发记录](outcomes/V6/seed-static-repair.sqlite) |

## V6.1

| 调用 | 用途 | 印证材料 |
|---|---|---|
| seed | 生成初版 | [输入](calls/V6.1/seed/input.txt) · [系统与图序](calls/V6.1/seed/request-parts.json) · [回答](calls/V6.1/seed/response.txt) · [当时的开发记录](outcomes/V6.1/seed.json) |
| seed-static-repair | 静态修正 | [输入](calls/V6.1/seed-static-repair/input.txt) · [系统与图序](calls/V6.1/seed-static-repair/request-parts.json) · [回答](calls/V6.1/seed-static-repair/response.txt) · [当时的开发记录](outcomes/V6.1/seed-static-repair.sqlite) |

## V6.2

| 调用 | 用途 | 印证材料 |
|---|---|---|
| seed | 生成初版 | [输入](calls/V6.2/seed/input.txt) · [系统与图序](calls/V6.2/seed/request-parts.json) · [回答](calls/V6.2/seed/response.txt) · [当时的开发记录](outcomes/V6.2/seed.json) |
| round-01 | RSI 策略候选 | [输入](calls/V6.2/round-01/input.txt) · [系统与图序](calls/V6.2/round-01/request-parts.json) · [回答](calls/V6.2/round-01/response.txt) · [当时的开发记录](outcomes/V6.2/round-01.json) |
| round-02 | RSI 策略候选 | [输入](calls/V6.2/round-02/input.txt) · [系统与图序](calls/V6.2/round-02/request-parts.json) · [回答](calls/V6.2/round-02/response.txt) · [当时的开发记录](outcomes/V6.2/round-02.json) |
| round-03 | RSI 策略候选 | [输入](calls/V6.2/round-03/input.txt) · [系统与图序](calls/V6.2/round-03/request-parts.json) · [回答](calls/V6.2/round-03/response.txt) · [当时的开发记录](outcomes/V6.2/round-03.json) |

## V7

| 调用 | 用途 | 印证材料 |
|---|---|---|
| seed | 生成初版 | [输入](calls/V7/seed/input.txt) · [系统与图序](calls/V7/seed/request-parts.json) · [回答](calls/V7/seed/response.txt) · [当时的开发记录](outcomes/V7/seed.json) |
| round-01 | RSI 策略候选 | [输入](calls/V7/round-01/input.txt) · [系统与图序](calls/V7/round-01/request-parts.json) · [回答](calls/V7/round-01/response.txt) · [当时的开发记录](outcomes/V7/round-01.json) |
| round-02 | RSI 策略候选 | [输入](calls/V7/round-02/input.txt) · [系统与图序](calls/V7/round-02/request-parts.json) · [回答](calls/V7/round-02/response.txt) · [当时的开发记录](outcomes/V7/round-02.json) |
| round-03 | RSI 策略候选 | [输入](calls/V7/round-03/input.txt) · [系统与图序](calls/V7/round-03/request-parts.json) · [回答](calls/V7/round-03/response.txt) · [当时的开发记录](outcomes/V7/round-03.json) |

## V7.1

| 调用 | 用途 | 印证材料 |
|---|---|---|
| round-04 | RSI 策略候选 | [输入](calls/V7.1/round-04/input.txt) · [系统与图序](calls/V7.1/round-04/request-parts.json) · [回答](calls/V7.1/round-04/response.txt) · [当时的开发记录](outcomes/V7.1/round-04.json) |
| round-05 | RSI 策略候选 | [输入](calls/V7.1/round-05/input.txt) · [系统与图序](calls/V7.1/round-05/request-parts.json) · [回答](calls/V7.1/round-05/response.txt) · [当时的开发记录](outcomes/V7.1/round-05.json) |

## V8

| 调用 | 用途 | 印证材料 |
|---|---|---|
| seed | 生成初版 | [输入](calls/V8/seed/input.txt) · [系统与图序](calls/V8/seed/request-parts.json) · [回答](calls/V8/seed/response.txt) · [当时的开发记录](outcomes/V8/seed.json) |
| seed-static-repair | 静态修正 | [输入](calls/V8/seed-static-repair/input.txt) · [系统与图序](calls/V8/seed-static-repair/request-parts.json) · [回答](calls/V8/seed-static-repair/response.txt) · [当时的开发记录](outcomes/V8/seed.json) |
| rsi-01-object | RSI 策略候选 | [输入](calls/V8/rsi-01-object/input.txt) · [系统与图序](calls/V8/rsi-01-object/request-parts.json) · [回答](calls/V8/rsi-01-object/response.txt) · [当时的开发记录](outcomes/V8/rsi-01-object.json) |
| rsi-01-object__static-repair | 静态修正 | [输入](calls/V8/rsi-01-object__static-repair/input.txt) · [系统与图序](calls/V8/rsi-01-object__static-repair/request-parts.json) · [回答](calls/V8/rsi-01-object__static-repair/response.txt) · [当时的开发记录](outcomes/V8/rsi-01-object.json) |
| rsi-02-long | RSI 策略候选 | [输入](calls/V8/rsi-02-long/input.txt) · [系统与图序](calls/V8/rsi-02-long/request-parts.json) · [回答](calls/V8/rsi-02-long/response.txt) · [当时的开发记录](outcomes/V8/rsi-02-long.json) |
| rsi-02-long__static-repair | 静态修正 | [输入](calls/V8/rsi-02-long__static-repair/input.txt) · [系统与图序](calls/V8/rsi-02-long__static-repair/request-parts.json) · [回答](calls/V8/rsi-02-long__static-repair/response.txt) · [当时的开发记录](outcomes/V8/rsi-02-long.json) |
| rsi-03-goal | RSI 策略候选 | [输入](calls/V8/rsi-03-goal/input.txt) · [系统与图序](calls/V8/rsi-03-goal/request-parts.json) · [回答](calls/V8/rsi-03-goal/response.txt) · [当时的开发记录](outcomes/V8/rsi-03-goal.json) |

## V8.1

| 调用 | 用途 | 印证材料 |
|---|---|---|
| seed | 生成初版 | [输入](calls/V8.1/seed/input.txt) · [系统与图序](calls/V8.1/seed/request-parts.json) · [回答](calls/V8.1/seed/response.txt) · [当时的开发记录](outcomes/V8.1/seed.json) |
| seed-static-repair | 静态修正 | [输入](calls/V8.1/seed-static-repair/input.txt) · [系统与图序](calls/V8.1/seed-static-repair/request-parts.json) · [回答](calls/V8.1/seed-static-repair/response.txt) · [当时的开发记录](outcomes/V8.1/seed.json) |

## V8.1-RSI

| 调用 | 用途 | 印证材料 |
|---|---|---|
| rsi-01-long | RSI 策略候选 | [输入](calls/V8.1-RSI/rsi-01-long/input.txt) · [系统与图序](calls/V8.1-RSI/rsi-01-long/request-parts.json) · [回答](calls/V8.1-RSI/rsi-01-long/response.txt) · [当时的开发记录](outcomes/V8.1-RSI/rsi-01-long.json) |
| rsi-02-long | RSI 策略候选 | [输入](calls/V8.1-RSI/rsi-02-long/input.txt) · [系统与图序](calls/V8.1-RSI/rsi-02-long/request-parts.json) · [回答](calls/V8.1-RSI/rsi-02-long/response.txt) · [当时的开发记录](outcomes/V8.1-RSI/rsi-02-long.json) |
| rsi-03-goal | RSI 策略候选 | [输入](calls/V8.1-RSI/rsi-03-goal/input.txt) · [系统与图序](calls/V8.1-RSI/rsi-03-goal/request-parts.json) · [回答](calls/V8.1-RSI/rsi-03-goal/response.txt) · [当时的开发记录](outcomes/V8.1-RSI/rsi-03-goal.json) |
| rsi-03-goal__static-repair | 静态修正 | [输入](calls/V8.1-RSI/rsi-03-goal__static-repair/input.txt) · [系统与图序](calls/V8.1-RSI/rsi-03-goal__static-repair/request-parts.json) · [回答](calls/V8.1-RSI/rsi-03-goal__static-repair/response.txt) · [当时的开发记录](outcomes/V8.1-RSI/rsi-03-goal.json) |
| rsi-04-goal | RSI 策略候选 | [输入](calls/V8.1-RSI/rsi-04-goal/input.txt) · [系统与图序](calls/V8.1-RSI/rsi-04-goal/request-parts.json) · [回答](calls/V8.1-RSI/rsi-04-goal/response.txt) · [当时的开发记录](outcomes/V8.1-RSI/rsi-04-goal.json) |
| outcome-readback | 冻结后读回 | [输入](calls/V8.1-RSI/outcome-readback/input.txt) · [系统与图序](calls/V8.1-RSI/outcome-readback/request-parts.json) · [回答](calls/V8.1-RSI/outcome-readback/response.txt) · [当时的开发记录](outcomes/V8.1-RSI/outcome-readback.json) |

## V8.2

| 调用 | 用途 | 印证材料 |
|---|---|---|
| rsi-05-goal | RSI 策略候选 | [输入](calls/V8.2/rsi-05-goal/input.txt) · [系统与图序](calls/V8.2/rsi-05-goal/request-parts.json) · [回答](calls/V8.2/rsi-05-goal/response.txt) · [当时的开发记录](outcomes/V8.2/rsi-05-goal.json) |
| rsi-06-goal | RSI 策略候选 | [输入](calls/V8.2/rsi-06-goal/input.txt) · [系统与图序](calls/V8.2/rsi-06-goal/request-parts.json) · [回答](calls/V8.2/rsi-06-goal/response.txt) · [当时的开发记录](outcomes/V8.2/rsi-06-goal.json) |
