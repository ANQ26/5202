"""
Docker沙盒管理模块
提供隔离的Python代码执行环境，确保安全性和可观测性
"""

import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

import docker
from docker.errors import APIError, ContainerError, ImageNotFound, NotFound
from docker.models.containers import Container
from loguru import logger

from code_sandbox_explorer.config import SandboxConfig


class ExecutionStatus(Enum):
    """代码执行状态枚举"""
    
    SUCCESS = "success"
    TIMEOUT = "timeout"
    RUNTIME_ERROR = "runtime_error"
    COMPILE_ERROR = "compile_error"
    MEMORY_LIMIT = "memory_limit"
    INFINITE_LOOP = "infinite_loop"
    SECURITY_VIOLATION = "security_violation"
    UNKNOWN_ERROR = "unknown_error"


@dataclass
class ExecutionResult:
    """代码执行结果数据类"""
    
    status: ExecutionStatus
    stdout: str = ""
    stderr: str = ""
    return_code: int = 0
    execution_time: float = 0.0
    memory_usage: float = 0.0
    output: Any = None
    error_message: Optional[str] = None
    exception_type: Optional[str] = None
    exception_traceback: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def is_success(self) -> bool:
        """检查执行是否成功"""
        return self.status == ExecutionStatus.SUCCESS
    
    def has_error(self) -> bool:
        """检查是否有错误"""
        return self.status not in [ExecutionStatus.SUCCESS]
    
    def get_error_summary(self) -> str:
        """获取错误摘要"""
        if self.is_success():
            return "执行成功"
        parts = [f"状态: {self.status.value}"]
        if self.error_message:
            parts.append(f"错误: {self.error_message}")
        if self.exception_type:
            parts.append(f"异常类型: {self.exception_type}")
        return " | ".join(parts)


class DockerSandbox:
    """
    Docker沙盒管理器
    负责创建和管理隔离的代码执行环境
    """
    
    def __init__(self, config: Optional[SandboxConfig] = None):
        """
        初始化Docker沙盒
        
        Args:
            config: 沙盒配置，如果为None则使用默认配置
        """
        self.config = config or SandboxConfig()
        self._client: Optional[docker.DockerClient] = None
        self._container_pool: Dict[str, Container] = {}
        self._temp_files: List[str] = []
        
        self._initialize_client()
        self._ensure_image_available()
        
        logger.info(f"Docker沙盒初始化完成，镜像: {self.config.image}")
    
    def _initialize_client(self) -> None:
        """初始化Docker客户端"""
        try:
            self._client = docker.from_env()
            self._client.ping()
            logger.info("成功连接到Docker守护进程")
        except Exception as e:
            logger.error(f"无法连接到Docker: {e}")
            raise RuntimeError(f"Docker连接失败: {e}") from e
    
    def _ensure_image_available(self) -> None:
        """确保Docker镜像可用"""
        try:
            self._client.images.get(self.config.image)
            logger.debug(f"镜像 {self.config.image} 已存在")
        except ImageNotFound:
            logger.info(f"镜像 {self.config.image} 不存在，正在拉取...")
            self._client.images.pull(self.config.image)
            logger.info(f"镜像 {self.config.image} 拉取成功")
    
    def _create_execution_script(self, code: str) -> str:
        """
        创建执行脚本，包装用户代码
        
        Args:
            code: 用户代码
            
        Returns:
            包装后的执行脚本
        """
        wrapper_script = f'''
import sys
import json
import traceback
import time
import resource
import psutil

start_time = time.time()
max_memory = 0

def memory_monitor():
    global max_memory
    process = psutil.Process()
    while True:
        try:
            current = process.memory_info().rss / (1024 * 1024)
            if current > max_memory:
                max_memory = current
            time.sleep(0.1)
        except:
            break

import threading
monitor_thread = threading.Thread(target=memory_monitor, daemon=True)
monitor_thread.start()

result = {{
    'success': False,
    'output': None,
    'error': None,
    'exception_type': None,
    'traceback': None,
    'execution_time': 0,
    'memory_usage': 0,
    'warnings': [],
}}

try:
    # 创建独立的执行命名空间
    exec_globals = {{
        '__builtins__': __builtins__,
        '__name__': '__main__',
    }}
    
    # 执行用户代码
    exec("""
{code}
""", exec_globals, exec_globals)
    
    result['success'] = True
    
    # 尝试获取输出
    if 'solution' in exec_globals:
        try:
            import inspect
            solution = exec_globals['solution']
            if callable(solution):
                result['output'] = 'function_defined'
                result['function_signature'] = inspect.signature(solution).__str__()
            else:
                result['output'] = repr(solution)
        except Exception as e:
            result['output'] = 'unable_to_retrieve'
    else:
        result['output'] = 'code_executed'
        
except Exception as e:
    result['error'] = str(e)
    result['exception_type'] = type(e).__name__
    result['traceback'] = traceback.format_exc()

result['execution_time'] = time.time() - start_time
result['memory_usage'] = max_memory

print(json.dumps(result, default=str))
'''
        return wrapper_script
    
    def _prepare_temp_file(self, code: str) -> str:
        """
        准备临时文件用于执行
        
        Args:
            code: 要执行的代码
            
        Returns:
            临时文件路径
        """
        wrapped_code = self._create_execution_script(code)
        
        with tempfile.NamedTemporaryFile(
            mode='w', 
            suffix='.py', 
            delete=False,
            encoding='utf-8'
        ) as f:
            f.write(wrapped_code)
            temp_file = f.name
        
        self._temp_files.append(temp_file)
        return temp_file
    
    def _cleanup_temp_files(self) -> None:
        """清理临时文件"""
        for temp_file in self._temp_files:
            try:
                if os.path.exists(temp_file):
                    os.unlink(temp_file)
            except Exception as e:
                logger.warning(f"清理临时文件失败: {temp_file}, 错误: {e}")
        self._temp_files = []
    
    def execute(self, code: str, timeout: Optional[int] = None) -> ExecutionResult:
        """
        在Docker沙盒中执行代码
        
        Args:
            code: 要执行的Python代码
            timeout: 超时时间(秒)，覆盖配置中的默认值
            
        Returns:
            ExecutionResult: 执行结果
        """
        start_time = time.time()
        actual_timeout = timeout if timeout is not None else self.config.timeout
        
        try:
            temp_file = self._prepare_temp_file(code)
            container_name = f"sandbox_{int(time.time() * 1000000)}"
            
            try:
                # 创建并运行容器
                container = self._client.containers.run(
                    self.config.image,
                    f"python {self.config.work_dir}/code.py",
                    name=container_name,
                    detach=True,
                    volumes={
                        temp_file: {
                            'bind': f"{self.config.work_dir}/code.py",
                            'mode': 'ro'
                        }
                    },
                    working_dir=self.config.work_dir,
                    network_disabled=self.config.network_disabled,
                    read_only=self.config.read_only,
                    mem_limit=self.config.memory_limit,
                    nano_cpus=int(self.config.cpu_limit * 1e9),
                    environment={
                        'PYTHONDONTWRITEBYTECODE': '1',
                        'PYTHONUNBUFFERED': '1',
                    },
                    user='nobody',
                )
                
                self._container_pool[container_name] = container
                
                # 等待执行完成
                wait_result = container.wait(timeout=actual_timeout)
                exit_code = wait_result['StatusCode']
                
                # 获取输出
                stdout = container.logs(stdout=True, stderr=False).decode('utf-8', errors='replace')
                stderr = container.logs(stdout=False, stderr=True).decode('utf-8', errors='replace')
                
                execution_time = time.time() - start_time
                
                # 解析JSON输出
                result = self._parse_execution_output(
                    stdout, stderr, exit_code, execution_time
                )
                
                # 清理容器
                self._cleanup_container(container_name)
                
                return result
                
            except APIError as e:
                if 'timeout' in str(e).lower():
                    logger.warning(f"执行超时: {e}")
                    self._cleanup_container(container_name)
                    return ExecutionResult(
                        status=ExecutionStatus.TIMEOUT,
                        execution_time=time.time() - start_time,
                        error_message=f"执行超时，超过 {actual_timeout} 秒",
                    )
                else:
                    logger.error(f"Docker API错误: {e}")
                    self._cleanup_container(container_name)
                    return ExecutionResult(
                        status=ExecutionStatus.UNKNOWN_ERROR,
                        execution_time=time.time() - start_time,
                        error_message=f"Docker API错误: {str(e)}",
                    )
                    
        except Exception as e:
            logger.error(f"执行代码时发生错误: {e}")
            return ExecutionResult(
                status=ExecutionStatus.UNKNOWN_ERROR,
                execution_time=time.time() - start_time,
                error_message=f"执行错误: {str(e)}",
            )
        finally:
            self._cleanup_temp_files()
    
    def _parse_execution_output(
        self, 
        stdout: str, 
        stderr: str, 
        exit_code: int,
        execution_time: float
    ) -> ExecutionResult:
        """
        解析执行输出
        
        Args:
            stdout: 标准输出
            stderr: 标准错误
            exit_code: 退出代码
            execution_time: 执行时间
            
        Returns:
            解析后的执行结果
        """
        import json
        
        try:
            # 尝试解析JSON输出
            json_match = re.search(r'\{.*\}', stdout, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                result_data = json.loads(json_str)
                
                if result_data.get('success', False):
                    return ExecutionResult(
                        status=ExecutionStatus.SUCCESS,
                        stdout=stdout,
                        stderr=stderr,
                        return_code=exit_code,
                        execution_time=result_data.get('execution_time', execution_time),
                        memory_usage=result_data.get('memory_usage', 0),
                        output=result_data.get('output'),
                        warnings=result_data.get('warnings', []),
                    )
                else:
                    # 有异常
                    error_msg = result_data.get('error', stderr)
                    exception_type = result_data.get('exception_type')
                    traceback_str = result_data.get('traceback')
                    
                    status = ExecutionStatus.RUNTIME_ERROR
                    
                    # 检测特殊错误类型
                    if exception_type:
                        if 'MemoryError' in exception_type:
                            status = ExecutionStatus.MEMORY_LIMIT
                        elif 'TimeoutError' in exception_type:
                            status = ExecutionStatus.TIMEOUT
                    
                    return ExecutionResult(
                        status=status,
                        stdout=stdout,
                        stderr=stderr,
                        return_code=exit_code,
                        execution_time=result_data.get('execution_time', execution_time),
                        memory_usage=result_data.get('memory_usage', 0),
                        error_message=error_msg,
                        exception_type=exception_type,
                        exception_traceback=traceback_str,
                    )
            else:
                # 没有JSON输出
                if exit_code != 0:
                    return ExecutionResult(
                        status=ExecutionStatus.COMPILE_ERROR,
                        stdout=stdout,
                        stderr=stderr,
                        return_code=exit_code,
                        execution_time=execution_time,
                        error_message=f"编译错误，退出代码: {exit_code}",
                    )
                else:
                    return ExecutionResult(
                        status=ExecutionStatus.SUCCESS,
                        stdout=stdout,
                        stderr=stderr,
                        return_code=exit_code,
                        execution_time=execution_time,
                        output=stdout.strip(),
                    )
                    
        except json.JSONDecodeError as e:
            logger.error(f"JSON解析错误: {e}, stdout: {stdout[:500]}")
            return ExecutionResult(
                status=ExecutionStatus.UNKNOWN_ERROR,
                stdout=stdout,
                stderr=stderr,
                return_code=exit_code,
                execution_time=execution_time,
                error_message=f"输出解析错误: {str(e)}",
            )
    
    def _cleanup_container(self, container_name: str) -> None:
        """
        清理容器
        
        Args:
            container_name: 容器名称
        """
        try:
            if container_name in self._container_pool:
                container = self._container_pool[container_name]
                container.stop(timeout=2)
                container.remove(force=True)
                del self._container_pool[container_name]
                logger.debug(f"容器已清理: {container_name}")
        except Exception as e:
            logger.warning(f"清理容器失败 {container_name}: {e}")
            try:
                # 尝试强制清理
                if self._client:
                    container = self._client.containers.get(container_name)
                    container.remove(force=True)
            except:
                pass
    
    def cleanup(self) -> None:
        """清理所有资源"""
        logger.info("开始清理Docker沙盒资源...")
        
        # 清理所有容器
        for container_name in list(self._container_pool.keys()):
            self._cleanup_container(container_name)
        
        # 清理临时文件
        self._cleanup_temp_files()
        
        # 关闭Docker客户端
        if self._client:
            try:
                self._client.close()
            except:
                pass
        
        logger.info("Docker沙盒资源清理完成")
    
    def __enter__(self) -> 'DockerSandbox':
        """上下文管理器入口"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """上下文管理器退出"""
        self.cleanup()
