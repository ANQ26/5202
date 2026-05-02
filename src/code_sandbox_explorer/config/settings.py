"""
系统配置模块
使用 Pydantic 定义所有配置项
"""

from typing import Optional
from pydantic import BaseModel, Field


class SandboxConfig(BaseModel):
    """Docker沙盒配置"""
    
    image: str = Field(default="python:3.10-slim", description="Docker镜像")
    timeout: int = Field(default=30, ge=1, le=300, description="执行超时时间(秒)")
    memory_limit: str = Field(default="512m", description="内存限制")
    cpu_limit: float = Field(default=1.0, ge=0.1, le=8.0, description="CPU限制")
    network_disabled: bool = Field(default=True, description="是否禁用网络")
    read_only: bool = Field(default=True, description="只读文件系统")
    work_dir: str = Field(default="/app", description="工作目录")


class LLMConfig(BaseModel):
    """大模型配置"""
    
    provider: str = Field(default="openai", description="模型提供商: openai/huggingface")
    model_name: str = Field(default="gpt-3.5-turbo", description="模型名称")
    api_key: Optional[str] = Field(default=None, description="API密钥")
    base_url: Optional[str] = Field(default=None, description="API基础URL")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0, description="采样温度")
    max_tokens: int = Field(default=2048, ge=64, le=8192, description="最大生成token数")
    top_p: float = Field(default=1.0, ge=0.0, le=1.0, description="Top-p采样参数")
    frequency_penalty: float = Field(default=0.0, ge=-2.0, le=2.0, description="频率惩罚")
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0, description="存在惩罚")


class PPOConfig(BaseModel):
    """PPO算法配置"""
    
    learning_rate: float = Field(default=3e-4, description="学习率")
    n_steps: int = Field(default=2048, description="每轮步数")
    batch_size: int = Field(default=64, description="批次大小")
    n_epochs: int = Field(default=10, description="优化轮数")
    gamma: float = Field(default=0.99, ge=0.0, le=1.0, description="折扣因子")
    gae_lambda: float = Field(default=0.95, ge=0.0, le=1.0, description="GAE lambda")
    clip_range: float = Field(default=0.2, description="裁剪范围")
    clip_range_vf: Optional[float] = Field(default=None, description="价值函数裁剪范围")
    ent_coef: float = Field(default=0.0, description="熵系数")
    vf_coef: float = Field(default=0.5, description="价值函数系数")
    max_grad_norm: float = Field(default=0.5, description="梯度裁剪")
    target_kl: Optional[float] = Field(default=None, description="目标KL散度")
    total_timesteps: int = Field(default=100000, description="总训练步数")
    verbose: int = Field(default=1, ge=0, le=2, description="日志详细程度")
    tensorboard_log: Optional[str] = Field(default="./tensorboard_logs", description="TensorBoard日志目录")


class PuzzleConfig(BaseModel):
    """逻辑谜题配置"""
    
    max_code_length: int = Field(default=4096, description="最大代码长度")
    max_attempts: int = Field(default=10, description="最大尝试次数")
    reward_success: float = Field(default=100.0, description="成功奖励")
    reward_partial: float = Field(default=10.0, description="部分正确奖励")
    penalty_error: float = Field(default=-1.0, description="错误惩罚")
    penalty_timeout: float = Field(default=-5.0, description="超时惩罚")
    penalty_infinite_loop: float = Field(default=-10.0, description="无限循环惩罚")
    code_quality_factor: float = Field(default=0.1, description="代码质量因子")
    efficiency_factor: float = Field(default=0.2, description="效率因子")


class SelfCorrectionConfig(BaseModel):
    """自我修正配置"""
    
    max_correction_attempts: int = Field(default=5, description="最大修正尝试次数")
    error_context_lines: int = Field(default=5, description="错误上下文行数")
    enable_causal_analysis: bool = Field(default=True, description="启用因果分析")
    enable_history_learning: bool = Field(default=True, description="启用历史学习")
    similarity_threshold: float = Field(default=0.8, ge=0.0, le=1.0, description="相似度阈值")
    memory_size: int = Field(default=100, description="记忆池大小")


class Settings(BaseModel):
    """全局配置"""
    
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    ppo: PPOConfig = Field(default_factory=PPOConfig)
    puzzle: PuzzleConfig = Field(default_factory=PuzzleConfig)
    self_correction: SelfCorrectionConfig = Field(default_factory=SelfCorrectionConfig)
    
    log_level: str = Field(default="INFO", description="日志级别")
    random_seed: int = Field(default=42, description="随机种子")
    device: str = Field(default="auto", description="计算设备: auto/cuda/cpu")
    output_dir: str = Field(default="./output", description="输出目录")
    checkpoint_dir: str = Field(default="./checkpoints", description="检查点目录")
    
    class Config:
        validate_assignment = True
