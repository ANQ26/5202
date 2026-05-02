"""
代码执行器模块
在Docker沙盒之上提供更高级的代码执行、测试和验证功能
"""

import ast
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

from loguru import logger

from code_sandbox_explorer.config import SandboxConfig
from code_sandbox_explorer.core.sandbox import DockerSandbox, ExecutionResult, ExecutionStatus


class CodeType(Enum):
    """代码类型枚举"""
    
    FUNCTION = "function"
    CLASS = "class"
    SCRIPT = "script"
    MODULE = "module"
    EXPRESSION = "expression"


@dataclass
class TestCase:
    """测试用例数据类"""
    
    name: str
    inputs: Dict[str, Any]
    expected_output: Any
    description: str = ""
    timeout: Optional[int] = None
    hidden: bool = False


@dataclass
class TestResult:
    """测试结果数据类"""
    
    test_case: TestCase
    passed: bool
    actual_output: Optional[Any] = None
    execution_time: float = 0.0
    error_message: Optional[str] = None
    exception_type: Optional[str] = None


@dataclass
class ExecutionReport:
    """完整的执行报告"""
    
    code: str
    code_type: CodeType
    compilation_success: bool
    execution_success: bool
    all_tests_passed: bool
    test_results: List[TestResult]
    execution_result: ExecutionResult
    syntax_errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def get_success_rate(self) -> float:
        """计算测试成功率"""
        if not self.test_results:
            return 1.0 if self.execution_success else 0.0
        passed = sum(1 for r in self.test_results if r.passed)
        return passed / len(self.test_results)
    
    def get_error_summary(self) -> str:
        """获取错误摘要"""
        errors = []
        
        if self.syntax_errors:
            errors.append(f"语法错误: {len(self.syntax_errors)} 个")
        
        if self.test_results:
            failed = [r for r in self.test_results if not r.passed]
            if failed:
                errors.append(f"测试失败: {len(failed)}/{len(self.test_results)}")
                for i, r in enumerate(failed[:3]):  # 只显示前3个
                    err = r.error_message or str(r.actual_output)
                    errors.append(f"  {r.test_case.name}: {err[:100]}")
        
        if not self.execution_success and self.execution_result.error_message:
            errors.append(f"执行错误: {self.execution_result.error_message[:200]}")
        
        return " | ".join(errors) if errors else "无错误"


class CodeExecutor:
    """
    代码执行器
    提供高级代码执行、语法检查、测试验证功能
    """
    
    def __init__(
        self, 
        sandbox: Optional[DockerSandbox] = None,
        config: Optional[SandboxConfig] = None
    ):
        """
        初始化代码执行器
        
        Args:
            sandbox: 可选的Docker沙盒实例
            config: 沙盒配置（如果没有提供sandbox）
        """
        self._owns_sandbox = False
        if sandbox is None:
            self.sandbox = DockerSandbox(config)
            self._owns_sandbox = True
        else:
            self.sandbox = sandbox
        
        self._syntax_cache: Dict[str, Tuple[bool, List[str]]] = {}
        self._code_type_cache: Dict[str, CodeType] = {}
        
        logger.info("代码执行器初始化完成")
    
    def check_syntax(self, code: str) -> Tuple[bool, List[str]]:
        """
        检查代码语法
        
        Args:
            code: Python代码字符串
            
        Returns:
            (是否合法, 错误列表)
        """
        if code in self._syntax_cache:
            return self._syntax_cache[code]
        
        errors = []
        try:
            ast.parse(code)
            result = (True, [])
        except SyntaxError as e:
            error_info = f"语法错误: 第{e.lineno}行, 第{e.offset}列: {e.msg}"
            if e.text:
                error_info += f"\n{e.text.strip()}"
            errors.append(error_info)
            result = (False, errors)
        except Exception as e:
            errors.append(f"解析错误: {type(e).__name__}: {e}")
            result = (False, errors)
        
        self._syntax_cache[code] = result
        return result
    
    def detect_code_type(self, code: str) -> CodeType:
        """
        检测代码类型
        
        Args:
            code: Python代码字符串
            
        Returns:
            CodeType: 代码类型
        """
        if code in self._code_type_cache:
            return self._code_type_cache[code]
        
        try:
            tree = ast.parse(code)
        except SyntaxError:
            # 语法错误时默认按脚本处理
            self._code_type_cache[code] = CodeType.SCRIPT
            return CodeType.SCRIPT
        
        has_function = False
        has_class = False
        has_module_level_code = False
        
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # 检查是否是模块级别的函数定义
                if node in tree.body:
                    has_function = True
            elif isinstance(node, ast.ClassDef):
                if node in tree.body:
                    has_class = True
            elif isinstance(node, (ast.Expr, ast.Assign, ast.AugAssign, ast.AnnAssign,
                                   ast.If, ast.For, ast.While, ast.Try, ast.With,
                                   ast.Raise, ast.Import, ast.ImportFrom)):
                # 检查是否是模块级别的执行代码
                if any(node in stmt.body for stmt in tree.body if hasattr(stmt, 'body')):
                    continue
                if node in tree.body:
                    has_module_level_code = True
        
        if has_class and not has_function and not has_module_level_code:
            result = CodeType.CLASS
        elif has_function and not has_module_level_code:
            result = CodeType.FUNCTION
        elif has_module_level_code or (not has_function and not has_class):
            result = CodeType.SCRIPT
        else:
            result = CodeType.MODULE
        
        self._code_type_cache[code] = result
        return result
    
    def prepare_function_call(
        self, 
        function_name: str, 
        inputs: Dict[str, Any],
        output_var: str = "function_result"
    ) -> str:
        """
        准备函数调用代码
        
        Args:
            function_name: 函数名
            inputs: 输入参数字典
            output_var: 结果变量名
            
        Returns:
            执行代码字符串
        """
        import json
        
        args_code = []
        for key, value in inputs.items():
            if isinstance(value, str):
                # 字符串需要特殊处理
                escaped = json.dumps(value)
                args_code.append(f"{key}={escaped}")
            else:
                try:
                    # 尝试JSON序列化
                    serialized = json.dumps(value)
                    args_code.append(f"{key}={serialized}")
                except (TypeError, ValueError):
                    # 如果不能序列化，使用repr
                    args_code.append(f"{key}={repr(value)}")
        
        args_str = ", ".join(args_code)
        
        call_code = f"""
import json

# 执行函数调用
{output_var} = {function_name}({args_str})

# 序列化结果
try:
    print(f"FUNCTION_RESULT_START{{json.dumps({output_var}, default=str)}}FUNCTION_RESULT_END")
except Exception as e:
    print(f"FUNCTION_RESULT_START{{str({output_var})}}FUNCTION_RESULT_END")
"""
        return call_code
    
    def execute_with_test(
        self,
        code: str,
        test_cases: List[TestCase],
        function_name: str = "solution",
        timeout: Optional[int] = None
    ) -> ExecutionReport:
        """
        执行代码并运行测试用例
        
        Args:
            code: 要执行的代码
            test_cases: 测试用例列表
            function_name: 要测试的函数名
            timeout: 超时时间
            
        Returns:
            ExecutionReport: 完整执行报告
        """
        start_time = time.time()
        
        # 1. 语法检查
        syntax_valid, syntax_errors = self.check_syntax(code)
        code_type = self.detect_code_type(code)
        
        if not syntax_valid:
            logger.warning(f"代码语法错误: {syntax_errors}")
            return ExecutionReport(
                code=code,
                code_type=code_type,
                compilation_success=False,
                execution_success=False,
                all_tests_passed=False,
                test_results=[],
                execution_result=ExecutionResult(
                    status=ExecutionStatus.COMPILE_ERROR,
                    error_message="\n".join(syntax_errors),
                ),
                syntax_errors=syntax_errors,
            )
        
        # 2. 执行基础代码（确保没有运行时错误）
        basic_exec_result = self.sandbox.execute(code, timeout=timeout)
        
        if not basic_exec_result.is_success():
            logger.warning(f"基础执行失败: {basic_exec_result.get_error_summary()}")
            return ExecutionReport(
                code=code,
                code_type=code_type,
                compilation_success=True,
                execution_success=False,
                all_tests_passed=False,
                test_results=[],
                execution_result=basic_exec_result,
                syntax_errors=[],
            )
        
        # 3. 执行测试用例
        test_results = []
        all_passed = True
        
        for test_case in test_cases:
            test_start = time.time()
            
            # 构造完整的测试代码
            test_code = code + "\n\n" + self.prepare_function_call(
                function_name=function_name,
                inputs=test_case.inputs,
            )
            
            # 在沙盒中执行测试
            test_timeout = test_case.timeout or timeout
            test_exec_result = self.sandbox.execute(test_code, timeout=test_timeout)
            
            test_exec_time = time.time() - test_start
            
            # 解析测试结果
            if test_exec_result.is_success():
                # 从输出中提取函数结果
                stdout = test_exec_result.stdout
                match = re.search(
                    r"FUNCTION_RESULT_START(.*?)FUNCTION_RESULT_END",
                    stdout,
                    re.DOTALL
                )
                
                if match:
                    import json
                    result_str = match.group(1).strip()
                    try:
                        actual_output = json.loads(result_str)
                    except json.JSONDecodeError:
                        actual_output = result_str
                    
                    # 比较结果
                    passed = self._compare_outputs(actual_output, test_case.expected_output)
                    
                    if not passed:
                        all_passed = False
                    
                    test_result = TestResult(
                        test_case=test_case,
                        passed=passed,
                        actual_output=actual_output,
                        execution_time=test_exec_time,
                    )
                else:
                    # 没有找到结果标记
                    all_passed = False
                    test_result = TestResult(
                        test_case=test_case,
                        passed=False,
                        actual_output=stdout,
                        execution_time=test_exec_time,
                        error_message="无法从输出中提取函数结果",
                    )
            else:
                # 测试执行失败
                all_passed = False
                test_result = TestResult(
                    test_case=test_case,
                    passed=False,
                    execution_time=test_exec_time,
                    error_message=test_exec_result.error_message,
                    exception_type=test_exec_result.exception_type,
                )
            
            test_results.append(test_result)
        
        # 计算总执行时间
        total_time = time.time() - start_time
        
        # 生成报告
        report = ExecutionReport(
            code=code,
            code_type=code_type,
            compilation_success=True,
            execution_success=True,
            all_tests_passed=all_passed,
            test_results=test_results,
            execution_result=basic_exec_result,
            syntax_errors=[],
            metadata={
                "total_execution_time": total_time,
                "test_count": len(test_cases),
                "passed_count": sum(1 for r in test_results if r.passed),
            },
        )
        
        logger.info(
            f"执行完成: 通过率={report.get_success_rate():.1%}, "
            f"测试={len(test_results)}, 通过={sum(1 for r in test_results if r.passed)}"
        )
        
        return report
    
    def _compare_outputs(self, actual: Any, expected: Any) -> bool:
        """
        比较实际输出和期望输出
        
        Args:
            actual: 实际输出
            expected: 期望输出
            
        Returns:
            是否匹配
        """
        # 类型完全相同的直接比较
        if type(actual) == type(expected):
            try:
                return actual == expected
            except Exception:
                pass
        
        # 尝试灵活比较
        try:
            # 字符串比较（忽略前后空格）
            if isinstance(expected, str) and isinstance(actual, str):
                return actual.strip() == expected.strip()
            
            # 数值比较（考虑浮点精度）
            if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
                return abs(float(actual) - float(expected)) < 1e-9
            
            # 列表比较
            if isinstance(expected, list) and isinstance(actual, list):
                if len(actual) != len(expected):
                    return False
                return all(self._compare_outputs(a, e) for a, e in zip(actual, expected))
            
            # 字典比较
            if isinstance(expected, dict) and isinstance(actual, dict):
                if set(actual.keys()) != set(expected.keys()):
                    return False
                return all(self._compare_outputs(actual[k], expected[k]) for k in expected)
            
            # 元组比较
            if isinstance(expected, tuple) and isinstance(actual, (list, tuple)):
                if len(actual) != len(expected):
                    return False
                return all(self._compare_outputs(a, e) for a, e in zip(actual, expected))
            
            # 最后尝试转换比较
            try:
                return str(actual) == str(expected)
            except:
                return False
                
        except Exception:
            return False
    
    def execute_simple(self, code: str, timeout: Optional[int] = None) -> ExecutionResult:
        """
        简单执行代码（不运行测试）
        
        Args:
            code: 代码字符串
            timeout: 超时时间
            
        Returns:
            ExecutionResult: 执行结果
        """
        syntax_valid, syntax_errors = self.check_syntax(code)
        
        if not syntax_valid:
            return ExecutionResult(
                status=ExecutionStatus.COMPILE_ERROR,
                error_message="\n".join(syntax_errors),
                exception_type="SyntaxError",
            )
        
        return self.sandbox.execute(code, timeout=timeout)
    
    def cleanup(self) -> None:
        """清理资源"""
        if self._owns_sandbox:
            self.sandbox.cleanup()
        self._syntax_cache.clear()
        self._code_type_cache.clear()
        logger.info("代码执行器资源已清理")
    
    def __enter__(self) -> 'CodeExecutor':
        """上下文管理器入口"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """上下文管理器退出"""
        self.cleanup()
