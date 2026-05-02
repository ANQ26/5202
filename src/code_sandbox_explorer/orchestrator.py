"""
编排器模块
协调系统所有组件，提供统一的接口
"""

import os
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from loguru import logger

from code_sandbox_explorer.config import Settings
from code_sandbox_explorer.core.executor import CodeExecutor, TestCase
from code_sandbox_explorer.core.sandbox import DockerSandbox
from code_sandbox_explorer.env.puzzle_env import (
    PuzzleEnvironment,
    Puzzle,
    PuzzleDifficulty,
    PuzzleGenerator,
)
from code_sandbox_explorer.llm.model_interface import LLMInterface
from code_sandbox_explorer.rl.ppo import PPOAgent, PPOTrainer, TrainingConfig
from code_sandbox_explorer.self_correction.corrector import (
    SelfCorrector,
    CorrectionAttempt,
    CorrectionResult,
)


class OrchestratorMode(Enum):
    """编排器运行模式"""
    
    SINGLE_SHOT = "single_shot"
    SELF_CORRECTION = "self_correction"
    REINFORCEMENT_LEARNING = "reinforcement_learning"
    BATCH_PROCESSING = "batch_processing"


@dataclass
class OrchestratorResult:
    """编排器执行结果"""
    
    success: bool
    mode: OrchestratorMode
    code: str = ""
    test_pass_rate: float = 0.0
    attempts: int = 0
    total_time: float = 0.0
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def get_summary(self) -> str:
        """获取摘要"""
        parts = [
            f"模式: {self.mode.value}",
            f"状态: {'成功' if self.success else '失败'}",
            f"测试通过率: {self.test_pass_rate:.1%}",
            f"尝试次数: {self.attempts}",
            f"总耗时: {self.total_time:.2f}秒",
        ]
        
        if self.error_message:
            parts.append(f"错误: {self.error_message[:100]}")
        
        return " | ".join(parts)


class Orchestrator:
    """
    系统编排器
    协调所有组件，提供统一的接口
    """
    
    def __init__(
        self,
        settings: Optional[Settings] = None,
        working_dir: Optional[str] = None,
    ):
        """
        初始化编排器
        
        Args:
            settings: 全局配置
            working_dir: 工作目录
        """
        self.settings = settings or Settings()
        self.working_dir = working_dir or os.getcwd()
        
        # 组件引用
        self._sandbox: Optional[DockerSandbox] = None
        self._executor: Optional[CodeExecutor] = None
        self._llm: Optional[LLMInterface] = None
        self._corrector: Optional[SelfCorrector] = None
        self._puzzle_generator: Optional[PuzzleGenerator] = None
        self._env: Optional[PuzzleEnvironment] = None
        self._agent: Optional[PPOAgent] = None
        self._trainer: Optional[PPOTrainer] = None
        
        # 运行状态
        self._initialized = False
        self._running = False
        
        # 统计
        self._stats: Dict[str, Any] = {
            "total_problems": 0,
            "successful_problems": 0,
            "total_attempts": 0,
            "total_time": 0.0,
        }
        
        logger.info("编排器初始化完成")
    
    def initialize(self) -> None:
        """初始化所有组件"""
        if self._initialized:
            logger.warning("编排器已经初始化")
            return
        
        logger.info("开始初始化系统组件...")
        
        # 1. 初始化Docker沙盒（如果需要）
        # 注意：沙盒在需要时才会创建，避免启动时间过长
        
        # 2. 初始化大模型接口
        if not self._llm:
            self._llm = LLMInterface(config=self.settings.llm)
        
        # 3. 初始化代码执行器
        if not self._executor:
            self._executor = CodeExecutor(config=self.settings.sandbox)
        
        # 4. 初始化自我修正器
        if not self._corrector:
            self._corrector = SelfCorrector(
                llm_interface=self._llm,
                code_executor=self._executor,
                config=self.settings.self_correction,
            )
        
        # 5. 初始化谜题生成器
        if not self._puzzle_generator:
            self._puzzle_generator = PuzzleGenerator(seed=self.settings.random_seed)
        
        self._initialized = True
        
        logger.info("所有组件初始化完成")
    
    def solve_problem(
        self,
        problem_description: str,
        test_cases: Optional[List[TestCase]] = None,
        mode: OrchestratorMode = OrchestratorMode.SELF_CORRECTION,
        initial_code: Optional[str] = None,
        callback: Optional[Callable[[CorrectionAttempt], None]] = None,
    ) -> OrchestratorResult:
        """
        解决一个编程问题
        
        Args:
            problem_description: 问题描述
            test_cases: 测试用例列表
            mode: 运行模式
            initial_code: 初始代码（可选）
            callback: 每轮尝试的回调
            
        Returns:
            OrchestratorResult: 执行结果
        """
        import time
        
        start_time = time.time()
        
        if not self._initialized:
            self.initialize()
        
        self._stats["total_problems"] += 1
        
        logger.info(f"开始解决问题，模式: {mode.value}")
        
        try:
            if mode == OrchestratorMode.SINGLE_SHOT:
                return self._solve_single_shot(
                    problem_description=problem_description,
                    test_cases=test_cases,
                    initial_code=initial_code,
                    start_time=start_time,
                )
            
            elif mode == OrchestratorMode.SELF_CORRECTION:
                return self._solve_with_self_correction(
                    problem_description=problem_description,
                    test_cases=test_cases,
                    initial_code=initial_code,
                    callback=callback,
                    start_time=start_time,
                )
            
            elif mode == OrchestratorMode.REINFORCEMENT_LEARNING:
                return self._solve_with_rl(
                    problem_description=problem_description,
                    test_cases=test_cases,
                    start_time=start_time,
                )
            
            else:
                raise ValueError(f"不支持的模式: {mode}")
                
        except Exception as e:
            logger.error(f"解决问题时出错: {e}")
            total_time = time.time() - start_time
            
            return OrchestratorResult(
                success=False,
                mode=mode,
                code=initial_code or "",
                test_pass_rate=0.0,
                attempts=0,
                total_time=total_time,
                error_message=str(e),
            )
    
    def _solve_single_shot(
        self,
        problem_description: str,
        test_cases: Optional[List[TestCase]],
        initial_code: Optional[str],
        start_time: float,
    ) -> OrchestratorResult:
        """单次生成模式"""
        import time
        
        # 生成代码
        if initial_code is None:
            code = self._llm.generate_code(problem_description)
        else:
            code = initial_code
        
        # 执行测试
        pass_rate = 0.0
        success = False
        
        if test_cases and self._executor:
            report = self._executor.execute_with_test(
                code=code,
                test_cases=test_cases,
            )
            pass_rate = report.get_success_rate()
            success = report.all_tests_passed
        
        total_time = time.time() - start_time
        
        # 更新统计
        self._stats["total_attempts"] += 1
        self._stats["total_time"] += total_time
        if success:
            self._stats["successful_problems"] += 1
        
        return OrchestratorResult(
            success=success,
            mode=OrchestratorMode.SINGLE_SHOT,
            code=code,
            test_pass_rate=pass_rate,
            attempts=1,
            total_time=total_time,
        )
    
    def _solve_with_self_correction(
        self,
        problem_description: str,
        test_cases: Optional[List[TestCase]],
        initial_code: Optional[str],
        callback: Optional[Callable[[CorrectionAttempt], None]],
        start_time: float,
    ) -> OrchestratorResult:
        """自我修正模式"""
        import time
        
        if self._corrector is None:
            raise RuntimeError("自我修正器未初始化")
        
        # 执行自我修正循环
        correction_result = self._corrector.correct(
            problem_description=problem_description,
            initial_code=initial_code,
            test_cases=test_cases,
            callback=callback,
        )
        
        total_time = time.time() - start_time
        
        # 更新统计
        self._stats["total_attempts"] += correction_result.attempts
        self._stats["total_time"] += total_time
        if correction_result.success:
            self._stats["successful_problems"] += 1
        
        return OrchestratorResult(
            success=correction_result.success,
            mode=OrchestratorMode.SELF_CORRECTION,
            code=correction_result.final_code,
            test_pass_rate=correction_result.test_pass_rate,
            attempts=correction_result.attempts,
            total_time=total_time,
            metadata={
                "improvement_made": correction_result.improvement_made,
                "error_resolved": correction_result.error_resolved,
                "history": correction_result.history.to_dict(),
            },
        )
    
    def _solve_with_rl(
        self,
        problem_description: str,
        test_cases: Optional[List[TestCase]],
        start_time: float,
    ) -> OrchestratorResult:
        """强化学习模式（简化版）"""
        import time
        
        logger.warning("强化学习模式当前使用简化实现，实际需要训练环境")
        
        # 简化：使用自我修正作为RL的替代
        # 实际实现需要完整的RL训练循环
        
        total_time = time.time() - start_time
        
        return OrchestratorResult(
            success=False,
            mode=OrchestratorMode.REINFORCEMENT_LEARNING,
            code="",
            test_pass_rate=0.0,
            attempts=0,
            total_time=total_time,
            error_message="RL模式需要完整的训练环境配置",
        )
    
    def solve_random_puzzle(
        self,
        difficulty: PuzzleDifficulty = PuzzleDifficulty.MEDIUM,
        mode: OrchestratorMode = OrchestratorMode.SELF_CORRECTION,
        callback: Optional[Callable[[CorrectionAttempt], None]] = None,
    ) -> Tuple[Puzzle, OrchestratorResult]:
        """
        解决一个随机生成的谜题
        
        Args:
            difficulty: 难度级别
            mode: 运行模式
            callback: 回调函数
            
        Returns:
            (谜题, 结果)
        """
        if not self._initialized:
            self.initialize()
        
        if self._puzzle_generator is None:
            raise RuntimeError("谜题生成器未初始化")
        
        # 生成谜题
        puzzle = self._puzzle_generator.generate_puzzle(difficulty=difficulty)
        
        logger.info(f"生成谜题: {puzzle.name} ({difficulty.value})")
        
        # 解决谜题
        result = self.solve_problem(
            problem_description=puzzle.to_prompt_string(),
            test_cases=puzzle.test_cases,
            mode=mode,
            callback=callback,
        )
        
        return puzzle, result
    
    def train_rl_agent(
        self,
        total_timesteps: Optional[int] = None,
        callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        """
        训练强化学习智能体
        
        Args:
            total_timesteps: 总训练步数
            callback: 训练回调
        """
        import time
        
        if not self._initialized:
            self.initialize()
        
        # 创建环境
        if self._env is None:
            self._env = PuzzleEnvironment(
                config=self.settings.puzzle,
                puzzle_generator=self._puzzle_generator,
                code_executor=self._executor,
            )
        
        # 创建智能体
        if self._agent is None:
            self._agent = PPOAgent(
                observation_dim=self._env.observation_dim,
                action_dim=self._env.action_dim,
                config=self.settings.ppo,
            )
        
        # 创建训练器
        training_config = TrainingConfig(
            total_timesteps=total_timesteps or self.settings.ppo.total_timesteps,
            checkpoint_dir=self.settings.checkpoint_dir,
            tensorboard_dir=self.settings.ppo.tensorboard_log,
        )
        
        self._trainer = PPOTrainer(
            env=self._env,
            agent=self._agent,
            config=training_config,
        )
        
        # 开始训练
        logger.info(f"开始RL训练，总步数: {training_config.total_timesteps}")
        
        self._running = True
        try:
            self._trainer.train(callback=callback)
        finally:
            self._running = False
        
        logger.info("RL训练完成")
    
    def batch_solve(
        self,
        problems: List[Dict[str, Any]],
        mode: OrchestratorMode = OrchestratorMode.SELF_CORRECTION,
        callback: Optional[Callable[[int, OrchestratorResult], None]] = None,
    ) -> List[OrchestratorResult]:
        """
        批量解决多个问题
        
        Args:
            problems: 问题列表，每个问题包含 'description' 和可选的 'test_cases'
            mode: 运行模式
            callback: 每完成一个问题的回调
            
        Returns:
            结果列表
        """
        if not self._initialized:
            self.initialize()
        
        results = []
        
        for i, problem in enumerate(problems):
            logger.info(f"处理问题 {i+1}/{len(problems)}")
            
            result = self.solve_problem(
                problem_description=problem["description"],
                test_cases=problem.get("test_cases"),
                mode=mode,
            )
            
            results.append(result)
            
            if callback:
                callback(i, result)
        
        return results
    
    def get_stats(self) -> Dict[str, Any]:
        """获取运行统计"""
        stats = dict(self._stats)
        
        # 计算成功率
        if stats["total_problems"] > 0:
            stats["success_rate"] = stats["successful_problems"] / stats["total_problems"]
        else:
            stats["success_rate"] = 0.0
        
        # 计算平均尝试次数
        if stats["total_problems"] > 0:
            stats["avg_attempts_per_problem"] = stats["total_attempts"] / stats["total_problems"]
        else:
            stats["avg_attempts_per_problem"] = 0.0
        
        # 自我修正器统计
        if self._corrector:
            stats["corrector_memory"] = self._corrector.get_memory_stats()
        
        return stats
    
    def reset_stats(self) -> None:
        """重置统计"""
        self._stats = {
            "total_problems": 0,
            "successful_problems": 0,
            "total_attempts": 0,
            "total_time": 0.0,
        }
        logger.info("统计已重置")
    
    def cleanup(self) -> None:
        """清理所有资源"""
        logger.info("开始清理系统资源...")
        
        # 关闭训练器
        if self._trainer:
            self._trainer.close()
            self._trainer = None
        
        # 关闭环境
        if self._env:
            self._env.close()
            self._env = None
        
        # 关闭执行器
        if self._executor:
            self._executor.cleanup()
            self._executor = None
        
        # 清除记忆
        if self._corrector:
            self._corrector.clear_memory()
            self._corrector = None
        
        self._llm = None
        self._puzzle_generator = None
        self._agent = None
        self._initialized = False
        
        logger.info("系统资源清理完成")
    
    def __enter__(self) -> "Orchestrator":
        """上下文管理器入口"""
        self.initialize()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """上下文管理器退出"""
        self.cleanup()


def create_orchestrator(
    settings: Optional[Settings] = None,
    working_dir: Optional[str] = None,
) -> Orchestrator:
    """
    创建编排器实例的便捷函数
    
    Args:
        settings: 配置
        working_dir: 工作目录
        
    Returns:
        Orchestrator: 编排器实例
    """
    return Orchestrator(settings=settings, working_dir=working_dir)
