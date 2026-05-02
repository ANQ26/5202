"""
自我修正循环模块
实现代码生成-执行-错误分析-修正的迭代闭环
"""

import hashlib
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

from loguru import logger

from code_sandbox_explorer.config import SelfCorrectionConfig
from code_sandbox_explorer.core.error_parser import ErrorParser, ParsedError
from code_sandbox_explorer.core.executor import CodeExecutor, ExecutionReport
from code_sandbox_explorer.llm.model_interface import LLMInterface


class CorrectionPhase(Enum):
    """修正阶段枚举"""
    
    INITIAL_CODE_GENERATION = "initial_code_generation"
    SYNTAX_CHECK = "syntax_check"
    EXECUTION = "execution"
    ERROR_ANALYSIS = "error_analysis"
    CAUSAL_INFERENCE = "causal_inference"
    HISTORY_LOOKUP = "history_lookup"
    CODE_CORRECTION = "code_correction"
    VALIDATION = "validation"
    COMPLETED = "completed"
    MAX_ATTEMPTS_EXCEEDED = "max_attempts_exceeded"


@dataclass
class CorrectionAttempt:
    """修正尝试数据类"""
    
    attempt_number: int
    code: str
    phase: CorrectionPhase
    success: bool = False
    error_message: Optional[str] = None
    parsed_error: Optional[ParsedError] = None
    execution_report: Optional[ExecutionReport] = None
    test_pass_rate: float = 0.0
    execution_time: float = 0.0
    timestamp: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "attempt_number": self.attempt_number,
            "code_length": len(self.code),
            "phase": self.phase.value,
            "success": self.success,
            "error_message": self.error_message,
            "test_pass_rate": self.test_pass_rate,
            "execution_time": self.execution_time,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass
class CorrectionHistory:
    """修正历史数据类"""
    
    problem_id: str
    problem_description: str
    attempts: List[CorrectionAttempt] = field(default_factory=list)
    final_code: Optional[str] = None
    final_success: bool = False
    total_time: float = 0.0
    start_time: datetime = field(default_factory=datetime.now)
    
    def get_improvement_trend(self) -> List[float]:
        """获取改进趋势"""
        return [a.test_pass_rate for a in self.attempts]
    
    def get_error_types(self) -> List[str]:
        """获取所有出现的错误类型"""
        error_types = []
        for attempt in self.attempts:
            if attempt.parsed_error:
                error_types.append(attempt.parsed_error.category.value)
        return error_types
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "problem_id": self.problem_id,
            "problem_description_length": len(self.problem_description),
            "attempt_count": len(self.attempts),
            "attempts": [a.to_dict() for a in self.attempts],
            "final_success": self.final_success,
            "total_time": self.total_time,
            "start_time": self.start_time.isoformat(),
        }


@dataclass
class CorrectionResult:
    """修正结果"""
    
    success: bool
    final_code: str
    attempts: int
    history: CorrectionHistory
    test_pass_rate: float = 0.0
    total_time: float = 0.0
    error_resolved: bool = False
    improvement_made: bool = False
    
    def get_summary(self) -> str:
        """获取摘要"""
        parts = [
            f"修正结果: {'成功' if self.success else '失败'}",
            f"尝试次数: {self.attempts}",
            f"测试通过率: {self.test_pass_rate:.1%}",
            f"总耗时: {self.total_time:.2f}秒",
        ]
        
        if self.improvement_made:
            parts.append("有改进")
        if self.error_resolved:
            parts.append("错误已解决")
        
        return " | ".join(parts)


class SelfCorrector:
    """
    自我修正器
    实现代码生成-执行-错误分析-修正的完整闭环
    """
    
    def __init__(
        self,
        llm_interface: LLMInterface,
        code_executor: CodeExecutor,
        error_parser: Optional[ErrorParser] = None,
        config: Optional[SelfCorrectionConfig] = None,
    ):
        """
        初始化自我修正器
        
        Args:
            llm_interface: 大模型接口
            code_executor: 代码执行器
            error_parser: 错误解析器
            config: 自我修正配置
        """
        self.llm = llm_interface
        self.executor = code_executor
        self.error_parser = error_parser or ErrorParser(
            context_lines=config.error_context_lines if config else 5
        )
        self.config = config or SelfCorrectionConfig()
        
        # 历史记忆
        self._memory: Dict[str, CorrectionHistory] = {}
        self._error_patterns: Dict[str, int] = {}
        
        logger.info(f"自我修正器初始化完成: max_attempts={self.config.max_correction_attempts}")
    
    def correct(
        self,
        problem_description: str,
        initial_code: Optional[str] = None,
        test_cases: Optional[List[Any]] = None,
        callback: Optional[Callable[[CorrectionAttempt], None]] = None,
    ) -> CorrectionResult:
        """
        执行自我修正循环
        
        Args:
            problem_description: 问题描述
            initial_code: 初始代码（可选）
            test_cases: 测试用例列表
            callback: 每轮尝试的回调函数
            
        Returns:
            CorrectionResult: 修正结果
        """
        start_time = time.time()
        
        # 生成问题ID
        problem_id = self._generate_problem_id(problem_description)
        
        # 创建历史记录
        history = CorrectionHistory(
            problem_id=problem_id,
            problem_description=problem_description,
        )
        
        current_code = initial_code
        
        # 如果没有初始代码，先生成
        if current_code is None:
            current_code = self._generate_initial_code(problem_description)
        
        best_code = current_code
        best_pass_rate = 0.0
        best_attempt = 0
        
        # 自我修正循环
        for attempt in range(1, self.config.max_correction_attempts + 1):
            logger.info(f"开始第 {attempt}/{self.config.max_correction_attempts} 次修正尝试")
            
            # 创建尝试记录
            correction_attempt = CorrectionAttempt(
                attempt_number=attempt,
                code=current_code,
                phase=CorrectionPhase.SYNTAX_CHECK,
            )
            
            # 阶段1: 语法检查
            syntax_valid, syntax_errors = self.executor.check_syntax(current_code)
            
            if not syntax_valid:
                correction_attempt.phase = CorrectionPhase.SYNTAX_CHECK
                correction_attempt.success = False
                correction_attempt.error_message = "\n".join(syntax_errors)
                
                # 解析语法错误
                if syntax_errors:
                    correction_attempt.parsed_error = self.error_parser.parse(
                        traceback_str=syntax_errors[0],
                        code=current_code,
                        exception_type="SyntaxError",
                        error_message=syntax_errors[0],
                    )
                
                history.attempts.append(correction_attempt)
                
                if callback:
                    callback(correction_attempt)
                
                # 尝试修正语法错误
                current_code = self._attempt_correction(
                    current_code=current_code,
                    error_message="\n".join(syntax_errors),
                    error_analysis=self._extract_error_analysis(correction_attempt.parsed_error),
                    test_results=[],
                    attempt=attempt,
                )
                continue
            
            # 阶段2: 执行和测试
            correction_attempt.phase = CorrectionPhase.EXECUTION
            
            try:
                if test_cases:
                    # 执行带测试
                    report = self.executor.execute_with_test(
                        code=current_code,
                        test_cases=test_cases,
                    )
                    correction_attempt.execution_report = report
                    correction_attempt.test_pass_rate = report.get_success_rate()
                    correction_attempt.execution_time = report.metadata.get(
                        "total_execution_time", 0
                    )
                    
                    # 检查是否全部通过
                    if report.all_tests_passed:
                        correction_attempt.success = True
                        correction_attempt.phase = CorrectionPhase.COMPLETED
                        history.attempts.append(correction_attempt)
                        
                        if callback:
                            callback(correction_attempt)
                        
                        logger.info(f"第 {attempt} 次尝试成功！所有测试通过。")
                        
                        return self._create_final_result(
                            success=True,
                            final_code=current_code,
                            history=history,
                            test_pass_rate=1.0,
                            start_time=start_time,
                        )
                    
                    # 更新最佳代码
                    if correction_attempt.test_pass_rate > best_pass_rate:
                        best_pass_rate = correction_attempt.test_pass_rate
                        best_code = current_code
                        best_attempt = attempt
                    
                    # 准备错误分析
                    error_message = self._extract_error_from_report(report)
                    
                else:
                    # 简单执行
                    exec_result = self.executor.execute_simple(current_code)
                    correction_attempt.execution_time = exec_result.execution_time
                    
                    if exec_result.is_success():
                        correction_attempt.success = True
                        correction_attempt.test_pass_rate = 1.0
                        correction_attempt.phase = CorrectionPhase.COMPLETED
                        history.attempts.append(correction_attempt)
                        
                        if callback:
                            callback(correction_attempt)
                        
                        return self._create_final_result(
                            success=True,
                            final_code=current_code,
                            history=history,
                            test_pass_rate=1.0,
                            start_time=start_time,
                        )
                    
                    error_message = exec_result.error_message or "执行失败"
                
                # 阶段3: 错误分析
                correction_attempt.phase = CorrectionPhase.ERROR_ANALYSIS
                
                # 解析错误
                if error_message:
                    traceback_str = ""
                    if correction_attempt.execution_report:
                        exec_result = correction_attempt.execution_report.execution_result
                        if exec_result.exception_traceback:
                            traceback_str = exec_result.exception_traceback
                    
                    correction_attempt.parsed_error = self.error_parser.parse(
                        traceback_str=traceback_str,
                        code=current_code,
                        exception_type=correction_attempt.execution_report.execution_result.exception_type 
                        if correction_attempt.execution_report else None,
                        error_message=error_message,
                    )
                
                # 阶段4: 历史查找（如果启用）
                if self.config.enable_history_learning:
                    correction_attempt.phase = CorrectionPhase.HISTORY_LOOKUP
                    similar_errors = self._find_similar_errors(correction_attempt.parsed_error)
                    logger.debug(f"找到 {len(similar_errors)} 个相似错误历史")
                
                # 阶段5: 因果分析（如果启用）
                if self.config.enable_causal_analysis:
                    correction_attempt.phase = CorrectionPhase.CAUSAL_INFERENCE
                    # 错误解析器已经做了因果分析，这里可以扩展
                
                # 记录这次尝试
                correction_attempt.success = False
                correction_attempt.error_message = error_message
                history.attempts.append(correction_attempt)
                
                if callback:
                    callback(correction_attempt)
                
                # 阶段6: 代码修正
                correction_attempt.phase = CorrectionPhase.CODE_CORRECTION
                
                # 准备测试结果
                test_results = self._prepare_test_results_for_correction(
                    correction_attempt.execution_report
                )
                
                # 调用LLM进行修正
                current_code = self._attempt_correction(
                    current_code=current_code,
                    error_message=error_message,
                    error_analysis=self._extract_error_analysis(correction_attempt.parsed_error),
                    test_results=test_results,
                    attempt=attempt,
                )
                
            except Exception as e:
                logger.error(f"修正尝试 {attempt} 失败: {e}")
                correction_attempt.success = False
                correction_attempt.error_message = str(e)
                correction_attempt.phase = CorrectionPhase.MAX_ATTEMPTS_EXCEEDED
                history.attempts.append(correction_attempt)
                
                if callback:
                    callback(correction_attempt)
                
                break
        
        # 所有尝试都失败了
        history.final_code = best_code
        history.final_success = best_pass_rate == 1.0
        history.total_time = time.time() - start_time
        
        # 保存到记忆
        self._memory[problem_id] = history
        
        logger.warning(
            f"修正循环结束，未完全成功。最佳尝试: #{best_attempt}, "
            f"通过率: {best_pass_rate:.1%}"
        )
        
        return self._create_final_result(
            success=best_pass_rate == 1.0,
            final_code=best_code,
            history=history,
            test_pass_rate=best_pass_rate,
            start_time=start_time,
        )
    
    def _generate_initial_code(self, problem_description: str) -> str:
        """生成初始代码"""
        logger.info("生成初始代码...")
        code = self.llm.generate_code(problem_description)
        logger.debug(f"初始代码生成完成，长度: {len(code)}")
        return code
    
    def _attempt_correction(
        self,
        current_code: str,
        error_message: str,
        error_analysis: Dict[str, Any],
        test_results: List[Dict[str, Any]],
        attempt: int,
    ) -> str:
        """
        尝试修正代码
        
        Args:
            current_code: 当前代码
            error_message: 错误消息
            error_analysis: 错误分析
            test_results: 测试结果
            attempt: 当前尝试次数
            
        Returns:
            修正后的代码
        """
        logger.info(f"尝试修正代码 (尝试 {attempt})...")
        
        corrected_code = self.llm.correct_code(
            original_code=current_code,
            error_message=error_message,
            error_analysis=error_analysis,
            test_results=test_results,
            attempt=attempt,
            max_attempts=self.config.max_correction_attempts,
        )
        
        logger.debug(f"代码修正完成，长度: {len(corrected_code)}")
        
        return corrected_code
    
    def _extract_error_analysis(
        self, 
        parsed_error: Optional[ParsedError]
    ) -> Dict[str, Any]:
        """
        从解析的错误中提取分析信息
        
        Args:
            parsed_error: 解析的错误
            
        Returns:
            错误分析字典
        """
        if parsed_error is None:
            return {}
        
        analysis = {
            "category": parsed_error.category.value,
            "exception_type": parsed_error.exception_type,
            "message": parsed_error.message,
            "root_cause": parsed_error.root_cause,
            "suggested_fix": parsed_error.suggested_fix,
            "confidence": parsed_error.confidence,
        }
        
        if parsed_error.location:
            analysis["location"] = {
                "file": parsed_error.location[0],
                "line": parsed_error.location[1],
            }
        
        if parsed_error.variable_name:
            analysis["variable_name"] = parsed_error.variable_name
        
        if parsed_error.missing_attribute:
            analysis["missing_attribute"] = parsed_error.missing_attribute
        
        if parsed_error.context_lines:
            analysis["context_lines"] = parsed_error.context_lines
        
        return analysis
    
    def _prepare_test_results_for_correction(
        self, 
        report: Optional[ExecutionReport]
    ) -> List[Dict[str, Any]]:
        """
        准备测试结果供修正使用
        
        Args:
            report: 执行报告
            
        Returns:
            测试结果列表
        """
        if report is None:
            return []
        
        results = []
        for test_result in report.test_results[:5]:  # 限制数量
            results.append({
                "name": test_result.test_case.name,
                "passed": test_result.passed,
                "expected_output": test_result.test_case.expected_output,
                "actual_output": test_result.actual_output,
                "error_message": test_result.error_message,
            })
        
        return results
    
    def _extract_error_from_report(self, report: ExecutionReport) -> str:
        """
        从执行报告中提取错误消息
        
        Args:
            report: 执行报告
            
        Returns:
            错误消息字符串
        """
        error_parts = []
        
        # 语法错误
        if report.syntax_errors:
            error_parts.extend(report.syntax_errors)
        
        # 执行错误
        if not report.execution_success:
            exec_result = report.execution_result
            if exec_result.error_message:
                error_parts.append(f"执行错误: {exec_result.error_message}")
            if exec_result.exception_type:
                error_parts.append(f"异常类型: {exec_result.exception_type}")
        
        # 测试失败
        failed_tests = [r for r in report.test_results if not r.passed]
        if failed_tests:
            error_parts.append(f"\n{len(failed_tests)} 个测试失败:")
            for i, result in enumerate(failed_tests[:3]):  # 只显示前3个
                error_parts.append(
                    f"  测试 '{result.test_case.name}': "
                    f"期望 {result.test_case.expected_output}, "
                    f"得到 {result.actual_output}"
                )
        
        return "\n".join(error_parts)
    
    def _find_similar_errors(
        self, 
        parsed_error: Optional[ParsedError]
    ) -> List[CorrectionHistory]:
        """
        查找相似错误的历史
        
        Args:
            parsed_error: 解析的错误
            
        Returns:
            相似的历史记录列表
        """
        if parsed_error is None:
            return []
        
        similar = []
        error_category = parsed_error.category.value
        error_message = parsed_error.message.lower()
        
        for history in self._memory.values():
            for attempt in history.attempts:
                if attempt.parsed_error:
                    # 检查类别匹配
                    if attempt.parsed_error.category.value == error_category:
                        # 检查消息相似度
                        similarity = self._calculate_similarity(
                            error_message,
                            attempt.parsed_error.message.lower()
                        )
                        if similarity >= self.config.similarity_threshold:
                            similar.append(history)
                            break
        
        return similar
    
    def _calculate_similarity(self, str1: str, str2: str) -> float:
        """
        计算两个字符串的相似度
        
        Args:
            str1: 第一个字符串
            str2: 第二个字符串
            
        Returns:
            相似度分数 (0.0 - 1.0)
        """
        # 简单的Jaccard相似度
        set1 = set(str1.split())
        set2 = set(str2.split())
        
        if not set1 and not set2:
            return 1.0
        
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        
        return intersection / union if union > 0 else 0.0
    
    def _create_final_result(
        self,
        success: bool,
        final_code: str,
        history: CorrectionHistory,
        test_pass_rate: float,
        start_time: float,
    ) -> CorrectionResult:
        """
        创建最终结果
        
        Args:
            success: 是否成功
            final_code: 最终代码
            history: 历史记录
            test_pass_rate: 测试通过率
            start_time: 开始时间
            
        Returns:
            CorrectionResult: 修正结果
        """
        total_time = time.time() - start_time
        
        # 检查是否有改进
        improvement_made = False
        if len(history.attempts) > 1:
            first_rate = history.attempts[0].test_pass_rate
            last_rate = history.attempts[-1].test_pass_rate
            improvement_made = last_rate > first_rate
        
        # 检查错误是否解决
        error_resolved = False
        if len(history.attempts) > 0:
            first_has_error = bool(history.attempts[0].parsed_error or history.attempts[0].error_message)
            last_has_error = bool(history.attempts[-1].parsed_error or history.attempts[-1].error_message)
            error_resolved = first_has_error and not last_has_error
        
        return CorrectionResult(
            success=success,
            final_code=final_code,
            attempts=len(history.attempts),
            history=history,
            test_pass_rate=test_pass_rate,
            total_time=total_time,
            error_resolved=error_resolved,
            improvement_made=improvement_made,
        )
    
    def _generate_problem_id(self, problem_description: str) -> str:
        """生成问题ID"""
        hash_obj = hashlib.md5(problem_description.encode())
        return f"prob_{hash_obj.hexdigest()[:12]}"
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """获取记忆统计"""
        return {
            "total_problems": len(self._memory),
            "total_attempts": sum(len(h.attempts) for h in self._memory.values()),
            "success_rate": sum(1 for h in self._memory.values() if h.final_success) 
                           / max(1, len(self._memory)),
            "error_patterns": dict(self._error_patterns),
        }
    
    def clear_memory(self) -> None:
        """清除记忆"""
        self._memory.clear()
        self._error_patterns.clear()
        logger.info("自我修正器记忆已清除")
