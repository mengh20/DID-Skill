## 1. 技能安装

- [ ] 安装 `diff-in-diff` 技能，安装在 .SmartWork/skills（或如 .claude/skills, .codex/skills, .agents/skills 等，取决于当前所用的智能体环境）目录下

## 2. 依赖检查 & 缺失 python 库安装

要求：

- [ ] Python **3.10 及以上** 版本（重要：若不满足，**必须安装或升级** python3）
- [ ] 需要的 python 库：

| 库           | 状态    |
| ----------- | ----- |
| pandas      | ✅ 已安装 |
| numpy       | ✅ 已安装 |
| scipy       | ✅ 已安装 |
| matplotlib  | ✅ 已安装 |
| pyfixest    | ✅ 已安装 |

如果缺失，帮用户安装：

```bash
pip install pandas numpy scipy matplotlib pyfixest
```
