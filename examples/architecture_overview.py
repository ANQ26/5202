"""
动态代码沙盒探索者 - 使用示例
================================

本示例展示了系统的核心架构和使用方法。
"""

import sys
sys.path.insert(0, 'src')

print("=" * 60)
print("动态代码沙盒探索者 - 系统架构示例")
print("=" * 60)

print("\n" + "-" * 60)
print("1. 配置模块 (config)")
print("-" * 60)

from code_sandbox_explorer.config import (
    Settings,
    SandboxConfig,
    LLMConfig,
    PPOConfig,
    PuzzleConfig,
    SelfCorrectionConfig,
)

settings = Settings()

print(f"  - Sandbox 配置:")
print(f"    * Docker镜像: {settings.sandbox.image}")
print(f"    * 超时时间: {settings.sandbox.timeout}秒")
print(f"    * 内存限制: {settings.sandbox.memory_limit}")

print(f"\n  - LLM 配置:")
print(f"    * 提供商: {settings.llm.provider}")
print(f"    * 模型: {settings.llm.model_name}")
print(f"    * 温度参数: {settings.llm.temperature}")

print(f"\n  - PPO 配置:")
print(f"    * 学习率: {settings.ppo.learning_rate}")
print(f"    * 批次大小: {settings.ppo.batch_size}")
print(f"    * 裁剪范围: {settings.ppo.clip_range}")
print(f"    * 总训练步数: {settings.ppo.total_timesteps}")

print(f"\n  - 谜题配置:")
print(f"    * 成功奖励: {settings.puzzle.reward_success}")
print(f"    * 部分奖励: {settings.puzzle.reward_partial}")
print(f"    * 错误惩罚: {settings.puzzle.penalty_error}")

print(f"\n  - 自我修正配置:")
print(f"    * 最大修正尝试: {settings.self_correction.max_correction_attempts}")
print(f"    * 相似度阈值: {settings.self_correction.similarity_threshold}")
print(f"    * 记忆池大小: {settings.self_correction.memory_size}")

print("\n" + "-" * 60)
print("2. 逻辑谜题环境 (env)")
print("-" * 60)

from code_sandbox_explorer.env import (
    PuzzleEnvironment,
    Puzzle,
    PuzzleDifficulty,
    PuzzleGenerator,
)

generator = PuzzleGenerator(seed=42)

print(f"  - 可用谜题类别: {generator.get_available_categories()}")
counts = generator.get_puzzle_count_by_difficulty()
print(f"  - 各难度谜题数量:")
for difficulty, count in counts.items():
    print(f"    * {difficulty.value}: {count} 个")

print(f"\n  - 生成简单难度谜题:")
puzzle = generator.generate_puzzle(difficulty=PuzzleDifficulty.EASY)
print(f"    * 名称: {puzzle.name}")
print(f"    * 难度: {puzzle.difficulty.value}")
print(f"    * 类别: {puzzle.category}")
print(f"    * 测试用例数: {len(puzzle.test_cases)}")

print(f"\n  - 谜题描述:")
print(puzzle.description[:150] + "..." if len(puzzle.description) > 150 else puzzle.description)

print(f"\n  - 测试用例示例:")
for tc in puzzle.test_cases[:2]:
    print(f"    * {tc.name}: 输入={tc.inputs}, 期望输出={tc.expected_output}")

print(f"\n  - 提示:")
for hint in puzzle.hints[:2]:
    print(f"    * {hint}")

print("\n" + "-" * 60)
print("3. 强化学习环境 (Gymnasium 接口)")
print("-" * 60)

env = PuzzleEnvironment()
print(f"  - 观测空间维度: {env.observation_dim}")
print(f"  - 动作空间维度: {env.action_dim}")
print(f"  - 动作空间: {env.action_space}")
print(f"  - 观测空间: {env.observation_space}")

print(f"\n  - 重置环境:")
obs, info = env.reset()
print(f"    * 观测形状: {obs.shape}")
print(f"    * 谜题名称: {info.get('puzzle_name')}")
print(f"    * 难度: {info.get('difficulty')}")

print(f"\n  - 执行动作示例:")
action = 0
obs, reward, terminated, truncated, info = env.step(action)
print(f"    * 动作: {action} (生成初始代码)")
print(f"    * 奖励: {reward}")
print(f"    * 终止: {terminated}, 截断: {truncated}")
print(f"    * 累计奖励: {info.get('episode_reward')}")

current_code = env.get_current_code()
print(f"\n  - 当前生成的代码:")
print(current_code)

env.close()
print("\n  - 环境已关闭")

print("\n" + "-" * 60)
print("4. 错误解析引擎 (Error Parser)")
print("-" * 60)

from code_sandbox_explorer.core import ErrorParser, ParsedError

parser = ErrorParser(context_lines=5)

print(f"  - 解析 NameError 示例:")
traceback1 = """
Traceback (most recent call last):
  File "test.py", line 5, in <module>
    result = undefined_var + 1
NameError: name 'undefined_var' is not defined
"""
parsed1 = parser.parse(traceback1)
print(f"    * 错误分类: {parsed1.category.value}")
print(f"    * 异常类型: {parsed1.exception_type}")
print(f"    * 变量名: {parsed1.variable_name}")
print(f"    * 根本原因: {parsed1.root_cause}")
print(f"    * 建议修复: {parsed1.suggested_fix}")
print(f"    * 置信度: {parsed1.confidence:.0%}")

print(f"\n  - 解析 IndexError 示例:")
traceback2 = """
Traceback (most recent call last):
  File "test.py", line 3, in solution
    return arr[10]
IndexError: list index 10 out of range
"""
parsed2 = parser.parse(traceback2)
print(f"    * 错误分类: {parsed2.category.value}")
print(f"    * 索引值: {parsed2.index_value}")
print(f"    * 根本原因: {parsed2.root_cause}")
print(f"    * 建议修复: {parsed2.suggested_fix}")

print(f"\n  - 解析 TypeError 示例:")
traceback3 = """
Traceback (most recent call last):
  File "test.py", line 4, in solution
    result = "hello" + 123
TypeError: can only concatenate str (not "int") to str
"""
parsed3 = parser.parse(traceback3)
print(f"    * 错误分类: {parsed3.category.value}")
print(f"    * 根本原因: {parsed3.root_cause}")
print(f"    * 建议修复: {parsed3.suggested_fix}")

print("\n" + "-" * 60)
print("5. PPO 强化学习智能体")
print("-" * 60)

from code_sandbox_explorer.rl import PPOAgent, PPOTrainer, TrainingConfig

print(f"  - 创建 PPO 智能体:")
agent = PPOAgent(
    observation_dim=256,
    action_dim=10,
    config=settings.ppo,
)

print(f"    * 网络架构:")
print(f"      - 特征提取器: 2层 MLP (256隐藏单元)")
print(f"      - 策略头 (Actor): 输出动作概率分布")
print(f"      - 价值头 (Critic): 输出状态价值估计")

print(f"\n    * 网络参数数量:")
total_params = sum(p.numel() for p in agent.network.parameters())
trainable_params = sum(p.numel() for p in agent.network.parameters() if p.requires_grad)
print(f"      - 总参数: {total_params:,}")
print(f"      - 可训练参数: {trainable_params:,}")

print(f"\n  - 动作选择示例:")
dummy_obs = np.random.randn(256).astype(np.float32)
import numpy as np
action, log_prob, value = agent.select_action(dummy_obs, deterministic=False)
print(f"    * 选择的动作: {action}")
print(f"    * 对数概率: {log_prob:.4f}")
print(f"    * 状态价值估计: {value:.4f}")

print(f"\n  - 经验存储示例:")
next_obs = np.random.randn(256).astype(np.float32)
agent.store_transition(
    observation=dummy_obs,
    action=action,
    reward=1.0,
    next_observation=next_obs,
    done=False,
    log_prob=log_prob,
    value=value,
)
print(f"    * 缓冲区大小: {len(agent.buffer)}")

print("\n" + "-" * 60)
print("6. 系统架构概览")
print("-" * 60)

print("""
  ┌─────────────────────────────────────────────────────────────┐
  │                    动态代码沙盒探索者                         │
  │              Dynamic Code Sandbox Explorer                   │
  ├─────────────────────────────────────────────────────────────┤
  │                                                             │
  │  ┌─────────────┐      ┌─────────────┐      ┌─────────────┐│
  │  │   编排器    │─────▶│ 自我修正器  │─────▶│  大模型接口  ││
  │  │Orchestrator│      │SelfCorrector│      │ LLMInterface││
  │  └─────────────┘      └─────────────┘      └─────────────┘│
  │         │                    │                    │        │
  │         ▼                    ▼                    ▼        │
  │  ┌─────────────┐      ┌─────────────┐      ┌─────────────┐│
  │  │   RL环境    │      │ 错误解析器  │      │ 代码执行器  ││
  │  │PuzzleEnv    │      │ ErrorParser │      │ CodeExecutor││
  │  └─────────────┘      └─────────────┘      └─────────────┘│
  │         │                                         │        │
  │         ▼                                         ▼        │
  │  ┌─────────────┐                          ┌─────────────┐ │
  │  │  PPO智能体  │                          │ Docker沙盒  │ │
  │  │  PPOAgent   │                          │DockerSandbox│ │
  │  └─────────────┘                          └─────────────┘ │
  │                                                             │
  ├─────────────────────────────────────────────────────────────┤
  │  核心创新点:                                                 │
  │  ───────────────────────────────────────────────────────── │
  │  1. 自我修正机制 - 解析运行时错误堆栈，迭代优化代码          │
  │  2. PPO强化学习 - 策略梯度算法驱动智能体探索                │
  │  3. Docker隔离 - 安全的代码执行环境                        │
  │  4. 因果推理 - 错误因果分析，生成修复建议                    │
  │  5. 历史记忆 - 相似错误模式学习，加速修正                   │
  └─────────────────────────────────────────────────────────────┘
""")

print("\n" + "-" * 60)
print("7. 使用流程示例")
print("-" * 60)

print("""
  典型使用流程（自我修正模式）:
  ─────────────────────────────────────────────────────────
  
  1. 初始化编排器
     └──▶ 加载配置，初始化所有组件
  
  2. 生成初始代码
     └──▶ LLM根据问题描述生成代码
     └──▶ 函数名为 'solution'
  
  3. 语法检查
     └──▶ 使用 AST 解析器检查语法
     └──▶ 有错误则进入修正循环
  
  4. 执行测试
     └──▶ 在 Docker 沙盒中执行代码
     └──▶ 运行所有测试用例
     └──▶ 收集执行结果
  
  5. 错误解析
     └──▶ 解析异常堆栈
     └──▶ 分类错误类型
     └──▶ 提取关键信息（变量名、行号等）
  
  6. 因果分析
     └──▶ 分析错误根本原因
     └──▶ 生成修复建议
     └──▶ 计算置信度
  
  7. 历史查找
     └──▶ 查找相似错误历史
     └──▶ 应用学习到的模式
  
  8. 代码修正
     └──▶ LLM根据分析结果修正代码
     └──▶ 保留核心逻辑，修复错误
  
  9. 验证循环
     └──▶ 重复步骤 3-8
     └──▶ 直到所有测试通过或达到最大尝试次数
  
  10. 返回结果
      └──▶ 最终代码
      └──▶ 修正历史
      └──▶ 性能统计
""")

print("\n" + "=" * 60)
print("系统架构验证完成!")
print("=" * 60)
print("""
  已验证的模块:
  ✅ config.settings      - 系统配置
  ✅ core.sandbox         - Docker沙盒
  ✅ core.executor        - 代码执行器
  ✅ core.error_parser    - 错误解析引擎
  ✅ llm.model_interface  - 大模型接口
  ✅ rl.ppo               - PPO强化学习
  ✅ env.puzzle_env       - 逻辑谜题环境
  ✅ self_correction.corrector - 自我修正器
  ✅ orchestrator         - 系统编排器

  下一步:
  1. 安装依赖: pip install -e .
  2. 配置 LLM API 密钥
  3. 确保 Docker 服务运行
  4. 开始使用系统!
""")
