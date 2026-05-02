"""
大模型接口模块
提供代码生成、自我修正、对话管理等功能
"""

import json
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from loguru import logger

from code_sandbox_explorer.config import LLMConfig


class Role(Enum):
    """对话角色枚举"""
    
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    FUNCTION = "function"


@dataclass
class Message:
    """对话消息"""
    
    role: Role
    content: str
    name: Optional[str] = None
    function_call: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为OpenAI API格式的字典"""
        result: Dict[str, Any] = {
            "role": self.role.value,
            "content": self.content,
        }
        if self.name:
            result["name"] = self.name
        if self.function_call:
            result["function_call"] = self.function_call
        return result


@dataclass
class ModelResponse:
    """模型响应"""
    
    content: str
    model: str
    finish_reason: str
    usage: Dict[str, int] = field(default_factory=dict)
    function_call: Optional[Dict[str, Any]] = None
    raw_response: Any = None
    
    def extract_code_blocks(self) -> List[str]:
        """
        从响应中提取代码块
        
        Returns:
            代码块列表
        """
        # 匹配 ```python ... ``` 或 ``` ... ```
        pattern = r'```(?:python)?\s*\n?(.*?)```'
        matches = re.findall(pattern, self.content, re.DOTALL | re.IGNORECASE)
        
        if matches:
            return [m.strip() for m in matches]
        
        # 如果没有找到代码块，尝试提取整个响应
        return [self.content.strip()]
    
    def extract_first_code_block(self) -> Optional[str]:
        """
        提取第一个代码块
        
        Returns:
            第一个代码块，如果没有则返回None
        """
        codes = self.extract_code_blocks()
        return codes[0] if codes else None
    
    def extract_json(self) -> Optional[Dict[str, Any]]:
        """
        从响应中提取JSON
        
        Returns:
            解析后的JSON字典，如果没有则返回None
        """
        # 尝试直接解析
        try:
            return json.loads(self.content)
        except json.JSONDecodeError:
            pass
        
        # 尝试提取代码块中的JSON
        for code in self.extract_code_blocks():
            try:
                return json.loads(code)
            except json.JSONDecodeError:
                pass
        
        # 尝试从文本中提取JSON对象
        json_match = re.search(r'\{.*\}', self.content, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except json.JSONDecodeError:
                pass
        
        return None


class LLMInterface:
    """
    大模型接口
    提供统一的API调用接口，支持OpenAI兼容的服务
    """
    
    def __init__(self, config: Optional[LLMConfig] = None):
        """
        初始化大模型接口
        
        Args:
            config: 模型配置，如果为None则使用默认配置
        """
        self.config = config or LLMConfig()
        self._client: Any = None
        self._conversation_history: List[Message] = []
        self._retry_count: int = 3
        self._retry_delay: float = 1.0
        
        self._initialize_client()
        
        logger.info(
            f"大模型接口初始化完成: provider={self.config.provider}, "
            f"model={self.config.model_name}"
        )
    
    def _initialize_client(self) -> None:
        """初始化API客户端"""
        provider = self.config.provider.lower()
        
        if provider == "openai":
            try:
                from openai import OpenAI
                
                client_kwargs: Dict[str, Any] = {}
                
                if self.config.api_key:
                    client_kwargs["api_key"] = self.config.api_key
                if self.config.base_url:
                    client_kwargs["base_url"] = self.config.base_url
                
                self._client = OpenAI(**client_kwargs)
                logger.debug("OpenAI客户端初始化成功")
                
            except ImportError:
                raise RuntimeError(
                    "OpenAI SDK未安装，请运行: pip install openai"
                )
        
        elif provider == "huggingface":
            # TODO: 实现HuggingFace支持
            logger.warning("HuggingFace提供程序尚未完全实现")
            self._client = None
        
        else:
            raise ValueError(f"不支持的模型提供商: {provider}")
    
    def reset_conversation(self) -> None:
        """重置对话历史"""
        self._conversation_history = []
        logger.debug("对话历史已重置")
    
    def add_message(self, message: Message) -> None:
        """
        添加消息到对话历史
        
        Args:
            message: 消息对象
        """
        self._conversation_history.append(message)
    
    def add_system_message(self, content: str) -> None:
        """
        添加系统消息
        
        Args:
            content: 消息内容
        """
        self.add_message(Message(role=Role.SYSTEM, content=content))
    
    def add_user_message(self, content: str) -> None:
        """
        添加用户消息
        
        Args:
            content: 消息内容
        """
        self.add_message(Message(role=Role.USER, content=content))
    
    def add_assistant_message(self, content: str) -> None:
        """
        添加助手消息
        
        Args:
            content: 消息内容
        """
        self.add_message(Message(role=Role.ASSISTANT, content=content))
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        use_history: bool = True,
    ) -> ModelResponse:
        """
        生成响应
        
        Args:
            prompt: 用户提示
            system_prompt: 系统提示（可选）
            max_tokens: 最大token数（可选，覆盖配置）
            temperature: 温度参数（可选，覆盖配置）
            use_history: 是否使用对话历史
            
        Returns:
            ModelResponse: 模型响应
        """
        messages: List[Message] = []
        
        # 添加系统提示
        if system_prompt:
            messages.append(Message(role=Role.SYSTEM, content=system_prompt))
        
        # 添加历史消息
        if use_history:
            messages.extend(self._conversation_history)
        
        # 添加当前用户提示
        messages.append(Message(role=Role.USER, content=prompt))
        
        # 调用API
        response = self._call_api(
            messages=messages,
            max_tokens=max_tokens or self.config.max_tokens,
            temperature=temperature if temperature is not None else self.config.temperature,
        )
        
        # 更新对话历史
        if use_history:
            self.add_user_message(prompt)
            self.add_assistant_message(response.content)
        
        return response
    
    def _call_api(
        self,
        messages: List[Message],
        max_tokens: int,
        temperature: float,
    ) -> ModelResponse:
        """
        调用API（带重试机制）
        
        Args:
            messages: 消息列表
            max_tokens: 最大token数
            temperature: 温度参数
            
        Returns:
            ModelResponse: 模型响应
        """
        last_error: Optional[Exception] = None
        
        for attempt in range(self._retry_count):
            try:
                if self.config.provider.lower() == "openai":
                    return self._call_openai_api(messages, max_tokens, temperature)
                else:
                    raise ValueError(f"不支持的提供商: {self.config.provider}")
                    
            except Exception as e:
                last_error = e
                logger.warning(
                    f"API调用失败 (尝试 {attempt + 1}/{self._retry_count}): {e}"
                )
                
                if attempt < self._retry_count - 1:
                    delay = self._retry_delay * (2 ** attempt)  # 指数退避
                    time.sleep(delay)
        
        # 所有重试都失败
        logger.error(f"API调用最终失败: {last_error}")
        raise RuntimeError(f"API调用失败: {last_error}") from last_error
    
    def _call_openai_api(
        self,
        messages: List[Message],
        max_tokens: int,
        temperature: float,
    ) -> ModelResponse:
        """
        调用OpenAI API
        
        Args:
            messages: 消息列表
            max_tokens: 最大token数
            temperature: 温度参数
            
        Returns:
            ModelResponse: 模型响应
        """
        if self._client is None:
            raise RuntimeError("OpenAI客户端未初始化")
        
        # 转换消息格式
        api_messages = [msg.to_dict() for msg in messages]
        
        logger.debug(
            f"调用OpenAI API: model={self.config.model_name}, "
            f"messages={len(api_messages)}, max_tokens={max_tokens}"
        )
        
        # 调用API
        response = self._client.chat.completions.create(
            model=self.config.model_name,
            messages=api_messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=self.config.top_p,
            frequency_penalty=self.config.frequency_penalty,
            presence_penalty=self.config.presence_penalty,
        )
        
        # 解析响应
        choice = response.choices[0]
        
        result = ModelResponse(
            content=choice.message.content or "",
            model=response.model,
            finish_reason=choice.finish_reason,
            usage={
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            },
            function_call=choice.message.function_call,
            raw_response=response,
        )
        
        logger.info(
            f"API调用成功: model={result.model}, "
            f"tokens={result.usage.get('total_tokens', 0)}, "
            f"finish_reason={result.finish_reason}"
        )
        
        return result
    
    def generate_code(
        self,
        problem_description: str,
        function_name: str = "solution",
        context: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        生成代码
        
        Args:
            problem_description: 问题描述
            function_name: 期望的函数名
            context: 额外的上下文信息
            
        Returns:
            生成的代码
        """
        system_prompt = self._get_code_generation_system_prompt()
        
        user_prompt = self._build_code_generation_prompt(
            problem_description=problem_description,
            function_name=function_name,
            context=context,
        )
        
        response = self.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=0.7,
            use_history=False,
        )
        
        code = response.extract_first_code_block()
        
        if code is None:
            logger.warning("无法从响应中提取代码，使用完整响应")
            code = response.content
        
        return code
    
    def correct_code(
        self,
        original_code: str,
        error_message: str,
        error_analysis: Dict[str, Any],
        test_results: Optional[List[Dict[str, Any]]] = None,
        attempt: int = 1,
        max_attempts: int = 5,
    ) -> str:
        """
        基于错误信息修正代码
        
        Args:
            original_code: 原始代码
            error_message: 错误消息
            error_analysis: 错误分析结果
            test_results: 测试结果（可选）
            attempt: 当前是第几次尝试
            max_attempts: 最大尝试次数
            
        Returns:
            修正后的代码
        """
        system_prompt = self._get_correction_system_prompt()
        
        user_prompt = self._build_correction_prompt(
            original_code=original_code,
            error_message=error_message,
            error_analysis=error_analysis,
            test_results=test_results,
            attempt=attempt,
            max_attempts=max_attempts,
        )
        
        response = self.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=0.6,  # 稍微降低温度以获得更保守的修正
            use_history=False,
        )
        
        code = response.extract_first_code_block()
        
        if code is None:
            logger.warning("无法从修正响应中提取代码，使用完整响应")
            code = response.content
        
        return code
    
    def _get_code_generation_system_prompt(self) -> str:
        """获取代码生成的系统提示"""
        return """你是一个专业的Python程序员，擅长解决各种编程问题。

重要规则：
1. 只输出Python代码，不要输出其他解释性文字
2. 使用标准的Python 3语法
3. 确保代码可以直接运行
4. 定义一个名为'solution'的函数作为入口
5. 代码应该简洁、高效、可读性好

输出格式：
```python
# 你的代码
def solution(...):
    pass
```

请严格按照以上格式输出。"""
    
    def _build_code_generation_prompt(
        self,
        problem_description: str,
        function_name: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> str:
        """构建代码生成提示"""
        prompt_parts = [
            "请根据以下问题描述编写Python代码。",
            "",
            "问题描述：",
            problem_description,
            "",
            f"请定义一个名为 '{function_name}' 的函数来解决这个问题。",
        ]
        
        if context:
            prompt_parts.extend(["", "额外上下文信息："])
            for key, value in context.items():
                prompt_parts.append(f"- {key}: {value}")
        
        prompt_parts.extend([
            "",
            "请直接输出代码，不要包含任何解释。",
        ])
        
        return "\n".join(prompt_parts)
    
    def _get_correction_system_prompt(self) -> str:
        """获取代码修正的系统提示"""
        return """你是一个专业的Python代码审核和修复专家。

你的任务是分析有问题的代码，理解错误信息，然后提供修正后的代码。

重要规则：
1. 仔细分析错误信息和原始代码
2. 修复所有发现的问题
3. 保持代码的核心逻辑不变，只修复错误
4. 只输出Python代码，不要输出其他解释性文字
5. 如果有多个问题，请一并修复

输出格式：
```python
# 修正后的完整代码
def solution(...):
    pass
```

请严格按照以上格式输出。"""
    
    def _build_correction_prompt(
        self,
        original_code: str,
        error_message: str,
        error_analysis: Dict[str, Any],
        test_results: Optional[List[Dict[str, Any]]] = None,
        attempt: int = 1,
        max_attempts: int = 5,
    ) -> str:
        """构建代码修正提示"""
        prompt_parts = [
            f"这是第 {attempt} 次尝试修正代码（最多 {max_attempts} 次）。",
            "",
            "原始代码：",
            "```python",
            original_code,
            "```",
            "",
            "错误信息：",
            error_message,
            "",
        ]
        
        if error_analysis:
            prompt_parts.extend(["错误分析："])
            root_cause = error_analysis.get('root_cause', '')
            suggested_fix = error_analysis.get('suggested_fix', '')
            
            if root_cause:
                prompt_parts.append(f"- 根本原因: {root_cause}")
            if suggested_fix:
                prompt_parts.append(f"- 建议修复: {suggested_fix}")
            prompt_parts.append("")
        
        if test_results:
            prompt_parts.extend(["测试结果："])
            for i, result in enumerate(test_results, 1):
                passed = result.get('passed', False)
                status = "通过" if passed else "失败"
                prompt_parts.append(f"测试 {i}: {status}")
                if not passed:
                    actual = result.get('actual_output', 'N/A')
                    expected = result.get('expected_output', 'N/A')
                    prompt_parts.append(f"  期望: {expected}")
                    prompt_parts.append(f"  实际: {actual}")
            prompt_parts.append("")
        
        prompt_parts.extend([
            "请分析以上信息，提供修正后的完整代码。",
            "请直接输出代码，不要包含任何解释。",
        ])
        
        return "\n".join(prompt_parts)
