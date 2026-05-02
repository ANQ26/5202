"""
错误解析引擎
解析Python运行时错误堆栈，提取关键信息，生成修复建议
"""

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from loguru import logger


class ErrorCategory(Enum):
    """错误分类枚举"""
    
    SYNTAX_ERROR = "syntax_error"
    NAME_ERROR = "name_error"
    TYPE_ERROR = "type_error"
    VALUE_ERROR = "value_error"
    INDEX_ERROR = "index_error"
    KEY_ERROR = "key_error"
    ATTRIBUTE_ERROR = "attribute_error"
    IMPORT_ERROR = "import_error"
    MODULE_NOT_FOUND_ERROR = "module_not_found_error"
    ZERO_DIVISION_ERROR = "zero_division_error"
    OVERFLOW_ERROR = "overflow_error"
    RECURSION_ERROR = "recursion_error"
    MEMORY_ERROR = "memory_error"
    IO_ERROR = "io_error"
    PERMISSION_ERROR = "permission_error"
    ASSERTION_ERROR = "assertion_error"
    TIMEOUT_ERROR = "timeout_error"
    RUNTIME_ERROR = "runtime_error"
    UNKNOWN_ERROR = "unknown_error"


@dataclass
class StackFrame:
    """堆栈帧数据类"""
    
    filename: str
    line_number: int
    function_name: str
    code_context: str = ""
    column: Optional[int] = None
    
    def __str__(self) -> str:
        return (
            f'File "{self.filename}", line {self.line_number}, '
            f"in {self.function_name}\n    {self.code_context}"
        )


@dataclass
class ParsedError:
    """解析后的错误信息"""
    
    category: ErrorCategory
    exception_type: str
    message: str
    stack_trace: List[StackFrame] = field(default_factory=list)
    location: Optional[Tuple[str, int]] = None  # (filename, line_number)
    variable_name: Optional[str] = None
    expected_type: Optional[str] = None
    actual_type: Optional[str] = None
    missing_attribute: Optional[str] = None
    index_value: Optional[int] = None
    key_value: Optional[str] = None
    import_name: Optional[str] = None
    context_lines: List[str] = field(default_factory=list)
    
    # 用于自我修正的建议
    root_cause: str = ""
    suggested_fix: str = ""
    confidence: float = 0.0
    related_patterns: List[str] = field(default_factory=list)
    
    def get_location_summary(self) -> str:
        """获取位置摘要"""
        if self.location:
            return f"文件 {self.location[0]}, 第 {self.location[1]} 行"
        return "位置未知"
    
    def get_detailed_analysis(self) -> str:
        """获取详细分析"""
        parts = [
            f"错误分类: {self.category.value}",
            f"异常类型: {self.exception_type}",
            f"错误消息: {self.message}",
        ]
        
        if self.location:
            parts.append(f"发生位置: {self.get_location_summary()}")
        
        if self.variable_name:
            parts.append(f"相关变量: {self.variable_name}")
        
        if self.missing_attribute:
            parts.append(f"缺失属性: {self.missing_attribute}")
        
        if self.root_cause:
            parts.append(f"根本原因分析: {self.root_cause}")
        
        if self.suggested_fix:
            parts.append(f"建议修复: {self.suggested_fix}")
        
        if self.context_lines:
            parts.append(f"上下文代码:\n" + "\n".join(self.context_lines))
        
        return "\n".join(parts)


class ErrorParser:
    """
    错误解析引擎
    解析Python异常堆栈，提取关键信息，进行因果分析
    """
    
    # 错误类型到分类的映射
    EXCEPTION_MAPPING: Dict[str, ErrorCategory] = {
        "SyntaxError": ErrorCategory.SYNTAX_ERROR,
        "IndentationError": ErrorCategory.SYNTAX_ERROR,
        "TabError": ErrorCategory.SYNTAX_ERROR,
        "NameError": ErrorCategory.NAME_ERROR,
        "TypeError": ErrorCategory.TYPE_ERROR,
        "ValueError": ErrorCategory.VALUE_ERROR,
        "IndexError": ErrorCategory.INDEX_ERROR,
        "KeyError": ErrorCategory.KEY_ERROR,
        "AttributeError": ErrorCategory.ATTRIBUTE_ERROR,
        "ImportError": ErrorCategory.IMPORT_ERROR,
        "ModuleNotFoundError": ErrorCategory.MODULE_NOT_FOUND_ERROR,
        "ZeroDivisionError": ErrorCategory.ZERO_DIVISION_ERROR,
        "OverflowError": ErrorCategory.OVERFLOW_ERROR,
        "RecursionError": ErrorCategory.RECURSION_ERROR,
        "MemoryError": ErrorCategory.MEMORY_ERROR,
        "IOError": ErrorCategory.IO_ERROR,
        "PermissionError": ErrorCategory.PERMISSION_ERROR,
        "AssertionError": ErrorCategory.ASSERTION_ERROR,
        "TimeoutError": ErrorCategory.TIMEOUT_ERROR,
        "RuntimeError": ErrorCategory.RUNTIME_ERROR,
    }
    
    # 正则表达式模式
    STACK_TRACE_PATTERN = re.compile(
        r'File "(?P<filename>[^"]+)", line (?P<line>\d+), in (?P<function>.+?)\n'
        r'\s+(?P<code>.+?)(?=\n\s*(File|Traceback|$))',
        re.DOTALL
    )
    
    EXCEPTION_LINE_PATTERN = re.compile(
        r'(?P<exception_type>[A-Za-z_][A-Za-z0-9_]*[A-Za-z0-9_]*(?:Error|Exception))'
        r':\s*(?P<message>.+?)(?=\s*\n|$)',
        re.DOTALL
    )
    
    # 变量名提取模式
    NAME_ERROR_PATTERN = re.compile(
        r"name\s+'(?P<var>[^']+)'\s+is\s+not\s+defined",
        re.IGNORECASE
    )
    
    ATTRIBUTE_ERROR_PATTERN = re.compile(
        r"'(?P<type>[^']+)'\s+object\s+has\s+no\s+attribute\s+'(?P<attr>[^']+)'",
        re.IGNORECASE
    )
    
    TYPE_ERROR_PATTERNS = [
        re.compile(
            r"unsupported\s+operand\s+type\(s\)\s+for\s+(?P<op>[^:]+):\s*"
            r"'(?P<type1>[^']+)'\s+and\s+'(?P<type2>[^']+)'",
            re.IGNORECASE
        ),
        re.compile(
            r"can't\s+(?:convert|multiply|add|subtract|divide)\s+"
            r"'(?P<from_type>[^']+)'\s+objects?\s+(?:to|by|to implicitly convert)",
            re.IGNORECASE
        ),
        re.compile(
            r"'(?P<type>[^']+)'\s+object\s+is\s+not\s+(?:subscriptable|callable|iterable)",
            re.IGNORECASE
        ),
        re.compile(
            r"(?P<func>[^(]+)\(\)\s+(?:takes|expected)\s+(?P<expected>[^,]+),?\s*"
            r"(?:got|given)\s+(?P<actual>\d+)",
            re.IGNORECASE
        ),
    ]
    
    INDEX_ERROR_PATTERN = re.compile(
        r"(?:list|tuple)\s+index\s+(?P<index>[-+]?\d+)\s+out\s+of\s+range",
        re.IGNORECASE
    )
    
    KEY_ERROR_PATTERN = re.compile(
        r"(?P<key>.+)",
        re.DOTALL
    )
    
    IMPORT_ERROR_PATTERN = re.compile(
        r"cannot\s+import\s+name\s+'(?P<name>[^']+)'\s+from\s+'(?P<module>[^']+)'",
        re.IGNORECASE
    )
    
    MODULE_NOT_FOUND_PATTERN = re.compile(
        r"No\s+module\s+named\s+'(?P<module>[^']+)'",
        re.IGNORECASE
    )
    
    def __init__(self, context_lines: int = 5):
        """
        初始化错误解析器
        
        Args:
            context_lines: 错误上下文行数
        """
        self.context_lines = context_lines
        self._pattern_cache: Dict[str, re.Pattern] = {}
        self._analysis_cache: Dict[str, ParsedError] = {}
        
        logger.info(f"错误解析器初始化完成，上下文行数: {context_lines}")
    
    def parse(
        self, 
        traceback_str: str, 
        code: Optional[str] = None,
        exception_type: Optional[str] = None,
        error_message: Optional[str] = None
    ) -> ParsedError:
        """
        解析错误堆栈
        
        Args:
            traceback_str: 堆栈跟踪字符串
            code: 原始代码（用于上下文提取）
            exception_type: 异常类型（如果已知）
            error_message: 错误消息（如果已知）
            
        Returns:
            ParsedError: 解析后的错误信息
        """
        # 检查缓存
        cache_key = f"{traceback_str}|{exception_type}|{error_message}"
        if cache_key in self._analysis_cache:
            return self._analysis_cache[cache_key]
        
        # 提取堆栈帧
        stack_frames = self._extract_stack_frames(traceback_str)
        
        # 确定异常类型和消息
        if exception_type is None or error_message is None:
            extracted_type, extracted_msg = self._extract_exception_info(traceback_str)
            exception_type = exception_type or extracted_type or "Exception"
            error_message = error_message or extracted_msg or traceback_str
        
        # 分类错误
        category = self._categorize_error(exception_type)
        
        # 创建基础解析结果
        parsed = ParsedError(
            category=category,
            exception_type=exception_type,
            message=error_message,
            stack_trace=stack_frames,
        )
        
        # 确定错误位置
        if stack_frames:
            # 取最内层帧（最可能是用户代码）
            user_frame = self._find_user_frame(stack_frames)
            if user_frame:
                parsed.location = (user_frame.filename, user_frame.line_number)
        
        # 提取特定错误信息
        self._extract_error_specific_info(parsed)
        
        # 提取代码上下文
        if code and parsed.location:
            parsed.context_lines = self._extract_context_lines(
                code, parsed.location[1]
            )
        
        # 进行因果分析和修复建议
        self._perform_causal_analysis(parsed)
        
        # 缓存结果
        self._analysis_cache[cache_key] = parsed
        
        logger.debug(
            f"错误解析完成: {parsed.category.value}, "
            f"位置: {parsed.get_location_summary()}"
        )
        
        return parsed
    
    def _extract_stack_frames(self, traceback_str: str) -> List[StackFrame]:
        """
        从堆栈跟踪中提取帧信息
        
        Args:
            traceback_str: 堆栈跟踪字符串
            
        Returns:
            堆栈帧列表
        """
        frames = []
        
        matches = self.STACK_TRACE_PATTERN.finditer(traceback_str)
        
        for match in matches:
            filename = match.group('filename')
            line_number = int(match.group('line'))
            function_name = match.group('function').strip()
            code_context = match.group('code').strip() if match.group('code') else ""
            
            frame = StackFrame(
                filename=filename,
                line_number=line_number,
                function_name=function_name,
                code_context=code_context,
            )
            frames.append(frame)
        
        return frames
    
    def _extract_exception_info(
        self, 
        traceback_str: str
    ) -> Tuple[Optional[str], Optional[str]]:
        """
        从堆栈跟踪中提取异常类型和消息
        
        Args:
            traceback_str: 堆栈跟踪字符串
            
        Returns:
            (异常类型, 错误消息)
        """
        # 找最后一个匹配的异常行
        matches = list(self.EXCEPTION_LINE_PATTERN.finditer(traceback_str))
        
        if matches:
            match = matches[-1]
            exception_type = match.group('exception_type')
            message = match.group('message').strip()
            return exception_type, message
        
        return None, None
    
    def _categorize_error(self, exception_type: str) -> ErrorCategory:
        """
        根据异常类型分类错误
        
        Args:
            exception_type: 异常类型名称
            
        Returns:
            ErrorCategory: 错误分类
        """
        # 直接匹配
        if exception_type in self.EXCEPTION_MAPPING:
            return self.EXCEPTION_MAPPING[exception_type]
        
        # 尝试部分匹配
        for key, category in self.EXCEPTION_MAPPING.items():
            if key in exception_type:
                return category
        
        # 默认
        return ErrorCategory.UNKNOWN_ERROR
    
    def _find_user_frame(self, frames: List[StackFrame]) -> Optional[StackFrame]:
        """
        从堆栈中找到最可能是用户代码的帧
        
        Args:
            frames: 堆栈帧列表
            
        Returns:
            用户代码帧，如果找不到返回None
        """
        if not frames:
            return None
        
        # 过滤掉标准库和第三方库的帧
        user_frames = [
            f for f in frames
            if not any(x in f.filename for x in [
                '/lib/python', '\\lib\\python',
                'site-packages', 'dist-packages',
                '<string>', '<module>',
            ])
        ]
        
        if user_frames:
            # 返回最内层的用户帧
            return user_frames[-1]
        
        # 如果没有找到，返回最内层的帧
        return frames[-1]
    
    def _extract_error_specific_info(self, parsed: ParsedError) -> None:
        """
        提取特定错误类型的详细信息
        
        Args:
            parsed: 解析后的错误对象（会被修改）
        """
        message = parsed.message
        
        if parsed.category == ErrorCategory.NAME_ERROR:
            match = self.NAME_ERROR_PATTERN.search(message)
            if match:
                parsed.variable_name = match.group('var')
        
        elif parsed.category == ErrorCategory.ATTRIBUTE_ERROR:
            match = self.ATTRIBUTE_ERROR_PATTERN.search(message)
            if match:
                parsed.actual_type = match.group('type')
                parsed.missing_attribute = match.group('attr')
        
        elif parsed.category == ErrorCategory.TYPE_ERROR:
            for pattern in self.TYPE_ERROR_PATTERNS:
                match = pattern.search(message)
                if match:
                    parsed.actual_type = match.groupdict().get('type') or \
                                          match.groupdict().get('from_type')
                    parsed.expected_type = match.groupdict().get('type1') or \
                                           match.groupdict().get('type2')
                    break
        
        elif parsed.category == ErrorCategory.INDEX_ERROR:
            match = self.INDEX_ERROR_PATTERN.search(message)
            if match:
                try:
                    parsed.index_value = int(match.group('index'))
                except ValueError:
                    pass
        
        elif parsed.category == ErrorCategory.MODULE_NOT_FOUND_ERROR:
            match = self.MODULE_NOT_FOUND_PATTERN.search(message)
            if match:
                parsed.import_name = match.group('module')
        
        elif parsed.category == ErrorCategory.IMPORT_ERROR:
            match = self.IMPORT_ERROR_PATTERN.search(message)
            if match:
                parsed.import_name = match.group('name')
    
    def _extract_context_lines(
        self, 
        code: str, 
        error_line: int
    ) -> List[str]:
        """
        提取错误行周围的上下文代码
        
        Args:
            code: 完整代码
            error_line: 错误行号（从1开始）
            
        Returns:
            上下文行列表，包含行号
        """
        lines = code.split('\n')
        n_lines = len(lines)
        
        # 计算上下文范围
        start = max(0, error_line - self.context_lines - 1)
        end = min(n_lines, error_line + self.context_lines)
        
        context = []
        for i in range(start, end):
            line_num = i + 1
            marker = ">>>" if line_num == error_line else "   "
            context.append(f"{marker} {line_num:4d}: {lines[i]}")
        
        return context
    
    def _perform_causal_analysis(self, parsed: ParsedError) -> None:
        """
        进行因果分析并生成修复建议
        
        Args:
            parsed: 解析后的错误对象（会被修改）
        """
        category = parsed.category
        message = parsed.message
        
        # 根据错误类别进行分析
        if category == ErrorCategory.NAME_ERROR:
            if parsed.variable_name:
                parsed.root_cause = (
                    f"变量 '{parsed.variable_name}' 在使用前未定义，"
                    "可能是拼写错误、作用域问题或初始化遗漏"
                )
                parsed.suggested_fix = (
                    f"1. 检查 '{parsed.variable_name}' 的拼写是否正确\n"
                    f"2. 确保变量在使用前已初始化\n"
                    f"3. 检查变量的作用域范围"
                )
                parsed.confidence = 0.9
        
        elif category == ErrorCategory.TYPE_ERROR:
            parsed.root_cause = (
                f"类型不匹配错误: {message}"
            )
            
            if "unsupported operand" in message.lower():
                parsed.suggested_fix = (
                    "1. 在进行运算前检查变量类型\n"
                    "2. 使用类型转换（如 int(), float(), str()）\n"
                    "3. 添加类型检查或断言"
                )
            elif "not subscriptable" in message.lower():
                parsed.suggested_fix = (
                    "1. 不要对非序列类型使用索引访问\n"
                    "2. 检查变量是否为预期的列表/字典/元组类型"
                )
            elif "not callable" in message.lower():
                parsed.suggested_fix = (
                    "1. 检查是否覆盖了内置函数名\n"
                    "2. 确保调用的是函数/方法而非变量"
                )
            
            parsed.confidence = 0.7
        
        elif category == ErrorCategory.INDEX_ERROR:
            if parsed.index_value is not None:
                parsed.root_cause = (
                    f"索引 {parsed.index_value} 超出了序列范围，"
                    "通常是因为空列表、索引计算错误或循环边界问题"
                )
            else:
                parsed.root_cause = (
                    "索引超出序列范围，可能是访问了空列表或计算了错误的索引"
                )
            parsed.suggested_fix = (
                "1. 在访问索引前检查列表长度\n"
                "2. 确保循环范围正确\n"
                "3. 考虑使用 .get() 方法或 try-except 块"
            )
            parsed.confidence = 0.8
        
        elif category == ErrorCategory.ATTRIBUTE_ERROR:
            if parsed.missing_attribute:
                parsed.root_cause = (
                    f"对象类型 '{parsed.actual_type}' 没有属性 '{parsed.missing_attribute}'，"
                    "可能是对象类型判断错误、属性名拼写错误或对象初始化不完整"
                )
                parsed.suggested_fix = (
                    f"1. 检查属性名 '{parsed.missing_attribute}' 的拼写\n"
                    f"2. 验证对象是否为预期类型（当前类型: {parsed.actual_type}）\n"
                    f"3. 确保对象已正确初始化"
                )
            parsed.confidence = 0.85
        
        elif category == ErrorCategory.MODULE_NOT_FOUND_ERROR:
            if parsed.import_name:
                parsed.root_cause = (
                    f"找不到模块 '{parsed.import_name}'，"
                    "可能是未安装该包、拼写错误或路径问题"
                )
                parsed.suggested_fix = (
                    f"1. 检查模块名 '{parsed.import_name}' 的拼写\n"
                    f"2. 运行: pip install {parsed.import_name}\n"
                    f"3. 检查是否在正确的Python环境中"
                )
            parsed.confidence = 0.9
        
        elif category == ErrorCategory.SYNTAX_ERROR:
            parsed.root_cause = (
                "代码存在语法错误，可能是缺少冒号、括号不匹配、缩进错误等"
            )
            parsed.suggested_fix = (
                "1. 检查错误位置附近的语法\n"
                "2. 确保冒号、括号、引号正确配对\n"
                "3. 检查缩进是否一致"
            )
            parsed.confidence = 0.7
        
        elif category == ErrorCategory.ZERO_DIVISION_ERROR:
            parsed.root_cause = (
                "除零错误，分母为零值"
            )
            parsed.suggested_fix = (
                "1. 在除法前检查分母是否为零\n"
                "2. 使用 try-except 捕获 ZeroDivisionError\n"
                "3. 验证输入数据的有效性"
            )
            parsed.confidence = 0.9
        
        elif category == ErrorCategory.KEY_ERROR:
            parsed.root_cause = (
                f"字典键错误: 键 '{parsed.message}' 不存在于字典中"
            )
            parsed.suggested_fix = (
                "1. 使用 dict.get(key, default) 替代直接访问\n"
                "2. 在访问前检查 'key in dict'\n"
                "3. 使用 try-except 捕获 KeyError"
            )
            parsed.confidence = 0.8
        
        else:
            # 默认分析
            parsed.root_cause = f"发生 {parsed.exception_type}: {message}"
            parsed.suggested_fix = "1. 仔细阅读错误消息\n2. 检查堆栈跟踪中的相关代码"
            parsed.confidence = 0.3
    
    def clear_cache(self) -> None:
        """清除解析缓存"""
        self._analysis_cache.clear()
        self._pattern_cache.clear()
        logger.debug("错误解析器缓存已清除")
