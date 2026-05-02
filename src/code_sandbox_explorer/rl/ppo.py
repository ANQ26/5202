"""
PPO强化学习算法模块
实现基于近端策略优化（Proximal Policy Optimization）的代码生成智能体
"""

import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from gymnasium import Env, spaces
from loguru import logger

from code_sandbox_explorer.config import PPOConfig


@dataclass
class TrainingConfig:
    """训练配置"""
    
    total_timesteps: int = 100000
    save_freq: int = 10000
    eval_freq: int = 1000
    log_freq: int = 100
    checkpoint_dir: str = "./checkpoints"
    tensorboard_dir: Optional[str] = "./tensorboard_logs"
    verbose: int = 1


@dataclass
class Transition:
    """经验转移数据"""
    
    observation: np.ndarray
    action: np.ndarray
    reward: float
    next_observation: np.ndarray
    done: bool
    log_prob: Optional[float] = None
    value: Optional[float] = None
    advantage: Optional[float] = None
    return_: Optional[float] = None


@dataclass
class EpisodeResult:
    """回合结果"""
    
    episode_id: int
    total_reward: float
    success_rate: float
    code_length: int
    execution_time: float
    correction_attempts: int
    success: bool
    code: str = ""
    error_messages: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class ActorCriticNetwork(nn.Module):
    """
    演员-评论家网络
    使用共享的特征提取器，分别输出策略和价值
    """
    
    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
    ):
        """
        初始化网络
        
        Args:
            observation_dim: 观测维度
            action_dim: 动作维度
            hidden_dim: 隐藏层维度
            num_layers: 隐藏层数
        """
        super().__init__()
        
        # 特征提取器（共享）
        layers: List[nn.Module] = []
        input_dim = observation_dim
        
        for _ in range(num_layers):
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim),
            ])
            input_dim = hidden_dim
        
        self.feature_extractor = nn.Sequential(*layers)
        
        # 策略头（演员）
        self.actor_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        
        # 价值头（评论家）
        self.critic_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        
        # 初始化权重
        self._initialize_weights()
        
        logger.info(
            f"演员-评论家网络初始化完成: "
            f"observation_dim={observation_dim}, action_dim={action_dim}, hidden_dim={hidden_dim}"
        )
    
    def _initialize_weights(self) -> None:
        """初始化网络权重"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.zeros_(module.bias)
    
    def forward(
        self, 
        observation: torch.Tensor
    ) -> Tuple[torch.distributions.Distribution, torch.Tensor]:
        """
        前向传播
        
        Args:
            observation: 观测张量
            
        Returns:
            (动作分布, 价值估计)
        """
        features = self.feature_extractor(observation)
        
        # 策略输出
        logits = self.actor_head(features)
        distribution = torch.distributions.Categorical(logits=logits)
        
        # 价值输出
        value = self.critic_head(features).squeeze(-1)
        
        return distribution, value
    
    def get_value(self, observation: torch.Tensor) -> torch.Tensor:
        """
        获取价值估计
        
        Args:
            observation: 观测张量
            
        Returns:
            价值估计
        """
        features = self.feature_extractor(observation)
        value = self.critic_head(features).squeeze(-1)
        return value


class PPOAgent:
    """
    PPO智能体
    基于近端策略优化算法的代码生成智能体
    """
    
    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        config: Optional[PPOConfig] = None,
        device: Optional[str] = None,
    ):
        """
        初始化PPO智能体
        
        Args:
            observation_dim: 观测空间维度
            action_dim: 动作空间维度
            config: PPO配置
            device: 计算设备（'cpu' 或 'cuda'）
        """
        self.config = config or PPOConfig()
        
        # 设置设备
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        # 初始化网络
        self.network = ActorCriticNetwork(
            observation_dim=observation_dim,
            action_dim=action_dim,
            hidden_dim=256,
            num_layers=2,
        ).to(self.device)
        
        # 优化器
        self.optimizer = torch.optim.Adam(
            self.network.parameters(),
            lr=self.config.learning_rate,
            eps=1e-5,
        )
        
        # 经验缓冲区
        self.buffer: List[Transition] = []
        self.max_buffer_size = self.config.n_steps
        
        # 训练统计
        self.total_timesteps = 0
        self.total_episodes = 0
        
        logger.info(
            f"PPO智能体初始化完成: device={self.device}, "
            f"observation_dim={observation_dim}, action_dim={action_dim}"
        )
    
    def select_action(
        self, 
        observation: np.ndarray,
        deterministic: bool = False
    ) -> Tuple[int, float, float]:
        """
        根据观测选择动作
        
        Args:
            observation: 观测数组
            deterministic: 是否确定性选择（用于评估）
            
        Returns:
            (动作索引, 对数概率, 价值估计)
        """
        self.network.eval()
        
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(observation).unsqueeze(0).to(self.device)
            distribution, value = self.network(obs_tensor)
            
            if deterministic:
                action = torch.argmax(distribution.logits, dim=-1)
            else:
                action = distribution.sample()
            
            log_prob = distribution.log_prob(action)
            
            action_int = int(action.item())
            log_prob_float = float(log_prob.item())
            value_float = float(value.item())
        
        return action_int, log_prob_float, value_float
    
    def store_transition(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        done: bool,
        log_prob: Optional[float] = None,
        value: Optional[float] = None,
    ) -> None:
        """
        存储转移到经验缓冲区
        
        Args:
            observation: 当前观测
            action: 动作
            reward: 奖励
            next_observation: 下一观测
            done: 是否结束
            log_prob: 对数概率
            value: 价值估计
        """
        transition = Transition(
            observation=observation,
            action=np.array(action),
            reward=reward,
            next_observation=next_observation,
            done=done,
            log_prob=log_prob,
            value=value,
        )
        self.buffer.append(transition)
        
        # 检查缓冲区大小
        if len(self.buffer) >= self.max_buffer_size:
            self._process_buffer()
    
    def _process_buffer(self) -> None:
        """处理缓冲区中的数据（计算优势和回报）"""
        if not self.buffer:
            return
        
        # 计算最后一个状态的价值
        last_transition = self.buffer[-1]
        if not last_transition.done:
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(last_transition.next_observation).unsqueeze(0).to(self.device)
                last_value = self.network.get_value(obs_tensor).item()
        else:
            last_value = 0.0
        
        # 广义优势估计 (GAE)
        next_value = last_value
        next_advantage = 0.0
        
        for transition in reversed(self.buffer):
            if transition.value is None:
                transition.value = 0.0
            
            # 计算TD误差
            if transition.done:
                next_value = 0.0
                next_advantage = 0.0
            
            delta = transition.reward + self.config.gamma * next_value - transition.value
            advantage = (
                delta + self.config.gamma * self.config.gae_lambda * next_advantage
            )
            
            transition.advantage = advantage
            transition.return_ = advantage + transition.value
            
            next_value = transition.value
            next_advantage = advantage
    
    def train_step(self) -> Dict[str, float]:
        """
        执行一个训练步
        
        Returns:
            训练统计信息字典
        """
        if len(self.buffer) == 0:
            return {}
        
        self.network.train()
        
        # 准备数据
        observations = torch.FloatTensor(
            np.array([t.observation for t in self.buffer])
        ).to(self.device)
        
        actions = torch.LongTensor(
            np.array([t.action for t in self.buffer])
        ).to(self.device)
        
        log_probs_old = torch.FloatTensor(
            np.array([t.log_prob for t in self.buffer if t.log_prob is not None])
        ).to(self.device)
        
        advantages = torch.FloatTensor(
            np.array([t.advantage for t in self.buffer if t.advantage is not None])
        ).to(self.device)
        
        returns = torch.FloatTensor(
            np.array([t.return_ for t in self.buffer if t.return_ is not None])
        ).to(self.device)
        
        # 标准化优势
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # 训练循环
        total_loss = 0.0
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        
        n_samples = len(self.buffer)
        batch_size = min(self.config.batch_size, n_samples)
        n_batches = n_samples // batch_size
        
        for epoch in range(self.config.n_epochs):
            # 随机打乱索引
            indices = torch.randperm(n_samples).to(self.device)
            
            for batch_start in range(0, n_samples, batch_size):
                batch_indices = indices[batch_start:batch_start + batch_size]
                
                # 提取批次数据
                batch_obs = observations[batch_indices]
                batch_actions = actions[batch_indices]
                batch_log_probs_old = log_probs_old[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                
                # 前向传播
                distribution, values = self.network(batch_obs)
                
                # 计算新的对数概率
                log_probs_new = distribution.log_prob(batch_actions)
                
                # 计算熵
                entropy = distribution.entropy().mean()
                
                # 计算策略损失（PPO裁剪）
                ratio = torch.exp(log_probs_new - batch_log_probs_old)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(
                    ratio,
                    1.0 - self.config.clip_range,
                    1.0 + self.config.clip_range,
                ) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # 计算价值损失
                value_loss = nn.functional.mse_loss(values, batch_returns)
                
                # 总损失
                loss = (
                    policy_loss 
                    + self.config.vf_coef * value_loss 
                    - self.config.ent_coef * entropy
                )
                
                # 反向传播
                self.optimizer.zero_grad()
                loss.backward()
                
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(
                    self.network.parameters(),
                    self.config.max_grad_norm,
                )
                
                self.optimizer.step()
                
                # 累积损失
                total_loss += loss.item()
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.item()
        
        # 计算平均损失
        total_updates = self.config.n_epochs * max(1, n_batches)
        stats = {
            "loss": total_loss / total_updates,
            "policy_loss": total_policy_loss / total_updates,
            "value_loss": total_value_loss / total_updates,
            "entropy": total_entropy / total_updates,
            "buffer_size": len(self.buffer),
            "timesteps": self.total_timesteps,
        }
        
        # 清空缓冲区
        self.buffer = []
        
        logger.debug(f"训练步完成: loss={stats['loss']:.4f}, policy_loss={stats['policy_loss']:.4f}")
        
        return stats
    
    def save(self, path: str) -> None:
        """
        保存模型
        
        Args:
            path: 保存路径
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        checkpoint = {
            "network_state_dict": self.network.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": self.config.model_dump(),
            "total_timesteps": self.total_timesteps,
            "total_episodes": self.total_episodes,
        }
        
        torch.save(checkpoint, path)
        logger.info(f"模型已保存到: {path}")
    
    def load(self, path: str) -> None:
        """
        加载模型
        
        Args:
            path: 模型路径
        """
        checkpoint = torch.load(path, map_location=self.device)
        
        self.network.load_state_dict(checkpoint["network_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        
        if "total_timesteps" in checkpoint:
            self.total_timesteps = checkpoint["total_timesteps"]
        if "total_episodes" in checkpoint:
            self.total_episodes = checkpoint["total_episodes"]
        
        logger.info(f"模型已从加载: {path}")


class PPOTrainer:
    """
    PPO训练器
    负责管理整个训练流程
    """
    
    def __init__(
        self,
        env: Env,
        agent: PPOAgent,
        config: Optional[TrainingConfig] = None,
    ):
        """
        初始化训练器
        
        Args:
            env: 环境实例
            agent: PPO智能体
            config: 训练配置
        """
        self.env = env
        self.agent = agent
        self.config = config or TrainingConfig()
        
        # 训练统计
        self.episode_rewards: List[float] = []
        self.episode_success_rates: List[float] = []
        self.best_mean_reward = -float("inf")
        
        # 创建目录
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        if self.config.tensorboard_dir:
            os.makedirs(self.config.tensorboard_dir, exist_ok=True)
        
        # TensorBoard写入器
        self.writer: Optional[Any] = None
        if self.config.tensorboard_dir:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(self.config.tensorboard_dir)
                logger.info(f"TensorBoard日志目录: {self.config.tensorboard_dir}")
            except ImportError:
                logger.warning("TensorBoard未安装，无法记录日志")
        
        logger.info("PPO训练器初始化完成")
    
    def train(self, callback: Optional[Callable] = None) -> None:
        """
        开始训练
        
        Args:
            callback: 训练回调函数，每步都会调用
        """
        logger.info(
            f"开始训练: total_timesteps={self.config.total_timesteps}"
        )
        
        observation, _ = self.env.reset()
        episode_start_time = time.time()
        
        while self.agent.total_timesteps < self.config.total_timesteps:
            # 选择动作
            action, log_prob, value = self.agent.select_action(observation)
            
            # 执行动作
            next_observation, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            
            # 存储转移
            self.agent.store_transition(
                observation=observation,
                action=action,
                reward=reward,
                next_observation=next_observation,
                done=done,
                log_prob=log_prob,
                value=value,
            )
            
            # 更新统计
            self.agent.total_timesteps += 1
            
            # 检查是否需要训练
            if len(self.agent.buffer) >= self.agent.config.n_steps:
                train_stats = self.agent.train_step()
                
                # 记录到TensorBoard
                if self.writer:
                    for key, value in train_stats.items():
                        self.writer.add_scalar(f"train/{key}", value, self.agent.total_timesteps)
            
            # 回合结束处理
            if done:
                self.agent.total_episodes += 1
                
                episode_reward = info.get("episode_reward", 0.0)
                success = info.get("success", False)
                success_rate = 1.0 if success else 0.0
                
                self.episode_rewards.append(episode_reward)
                self.episode_success_rates.append(success_rate)
                
                # 计算移动平均
                if len(self.episode_rewards) >= 10:
                    mean_reward = np.mean(self.episode_rewards[-100:])
                    mean_success = np.mean(self.episode_success_rates[-100:])
                    
                    # 保存最佳模型
                    if mean_reward > self.best_mean_reward:
                        self.best_mean_reward = mean_reward
                        self.agent.save(
                            os.path.join(self.config.checkpoint_dir, "best_model.pt")
                        )
                    
                    # 记录
                    if self.writer:
                        self.writer.add_scalar(
                            "eval/mean_reward", mean_reward, self.agent.total_timesteps
                        )
                        self.writer.add_scalar(
                            "eval/mean_success_rate", mean_success, self.agent.total_timesteps
                        )
                        self.writer.add_scalar(
                            "eval/episode_count", self.agent.total_episodes, self.agent.total_timesteps
                        )
                    
                    # 日志输出
                    if self.config.verbose >= 1:
                        if self.agent.total_episodes % self.config.log_freq == 0:
                            logger.info(
                                f"Episode {self.agent.total_episodes} | "
                                f"Timesteps {self.agent.total_timesteps} | "
                                f"Mean Reward: {mean_reward:.2f} | "
                                f"Mean Success Rate: {mean_success:.1%} | "
                                f"Best Reward: {self.best_mean_reward:.2f}"
                            )
                
                # 定期保存检查点
                if self.agent.total_timesteps % self.config.save_freq == 0:
                    self.agent.save(
                        os.path.join(
                            self.config.checkpoint_dir, 
                            f"checkpoint_{self.agent.total_timesteps}.pt"
                        )
                    )
                
                # 重置环境
                observation, _ = self.env.reset()
                episode_start_time = time.time()
            else:
                observation = next_observation
            
            # 调用回调
            if callback is not None:
                callback({
                    "timestep": self.agent.total_timesteps,
                    "episode": self.agent.total_episodes,
                    "observation": observation,
                    "reward": reward,
                    "done": done,
                    "info": info,
                })
        
        # 保存最终模型
        self.agent.save(
            os.path.join(self.config.checkpoint_dir, "final_model.pt")
        )
        
        logger.info(f"训练完成: total_timesteps={self.agent.total_timesteps}")
    
    def close(self) -> None:
        """关闭训练器"""
        if self.writer:
            self.writer.close()
        self.env.close()
        logger.info("训练器已关闭")
