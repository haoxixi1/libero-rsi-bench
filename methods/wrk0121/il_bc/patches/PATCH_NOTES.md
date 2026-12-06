# 对基准仓库的 1 行补丁说明

> 目标文件：`harness/env_adapter.py`
> 改动量：**1 行**
> 影响范围：仅 `test_ood`；`dev` / `test_id` 不受影响；**不改变任何评分逻辑**

---

## 1. 补丁内容

```diff
@@ -885,7 +885,7 @@
             for item in tc.get(suite_name, [])
             if item.get("category") in target_cats
             and str(item.get("name", "")).startswith(clean_base_name)
-            and int(item.get("difficulty_level", 0)) in (2, 3, 4)
+            and int(item.get("difficulty_level") or 0) in (2, 3, 4)
         ]
```

---

## 2. 为什么必须改

### 2.1 崩溃

```
TypeError: int() argument must be a string, a bytes-like object or a real number, not 'NoneType'
  File "harness/env_adapter.py", line 888, in <listcomp>
```

### 2.2 根因

`LIBERO-plus/.../benchmark/task_classification.json` 中部分条目的 `difficulty_level` 为 `null`：

```json
{"id": 123, "name": "..._camera_viewpoint_2", "category": "Camera Viewpoints", "difficulty_level": null}
```

而 Python 的 `dict.get(key, default)` **只在键不存在时**返回默认值；键存在但值为 `null` 时返回 `None`：

```python
d = {"difficulty_level": None}
d.get("difficulty_level", 0)        # → None（不是 0）
int(d.get("difficulty_level") or 0) # → 0  ✅
```

### 2.3 触发条件

| split | `ood_axis` | 走的分支 | 结果 |
| :--- | :--- | :--- | :--- |
| `burned` / `dev` / `test_id` | `None` | `if ood_axis is None:` 直接加载 clean BDDL | ✅ 正常 |
| **`test_ood`** | `objects_layout` 等 | `else:` → `_resolve_ood_variant()` | ❌ **崩溃** |

### 2.4 为什么官方自测没覆盖

`tests/verify_all.py` 的 9 项测试**全部使用 `--env-backend mock`**，而 `_resolve_ood_variant`
是真实仿真适配器 `LiberoPlusEnvAdapter` 的私有方法，mock 里没有等价实现。

---

## 3. 影响面

| 问题 | 回答 |
| :--- | :--- |
| 改了评分逻辑？ | 否。成功率判定、步数统计、1.0x/1.5x 口径原样 |
| 影响哪些 split？ | 仅 `test_ood` |
| 修复后的变体选择 | `null` 视为 0，被 `in (2,3,4)` 过滤；若该轴候选为空，走官方自带 fallback（不做难度过滤） |
| 可复现？ | 可。`patch -p0 < harness_patch.diff`，30 秒 |

---

## 4. 应用与回滚

```bash
cd <repo>
cp harness/env_adapter.py harness/env_adapter.py.bak
patch -p0 < methods/il_bc/patches/harness_patch.diff
grep -n 'difficulty_level' harness/env_adapter.py     # 应为 int(item.get("difficulty_level") or 0)
python -c "import ast; ast.parse(open('harness/env_adapter.py').read()); print('语法通过')"

# 回滚
mv harness/env_adapter.py.bak harness/env_adapter.py
```

---

## 5. 建议

**建议合入组内共用基准**：其他组员跑 `test_ood` 时一定会撞上同一个崩溃，早改早省事。
