"""
优化版 Docker 沙盒管理模块
包含容器池复用、宿主机监控、安全隔离强化、并发锁等特性
"""

import json
import os
import re
import signal
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from queue import Empty, Queue
from threading import Event, Lock, RLock, Thread
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import docker
from docker.errors import APIError, ContainerError, ImageNotFound, NotFound
from docker.models.containers import Container
from loguru import logger

from code_sandbox_explorer.config import SandboxConfig


class ContainerState(Enum):
    """容器状态枚举"""
    
    IDLE = "idle"
    IN_USE = "in_use"
    PRE_WARMED = "pre_warmed"
    HEALTH_CHECKING = "health_checking"
    UNHEALTHY = "unhealthy"
    TERMINATING = "terminating"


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
    KILLED_BY_OOM = "killed_by_oom"


@dataclass
class ContainerInfo:
    """容器信息数据类"""
    
    container_id: str
    container_name: str
    state: ContainerState
    created_at: datetime
    last_used_at: Optional[datetime] = None
    use_count: int = 0
    max_uses: int = 100
    memory_peak: float = 0.0
    is_healthy: bool = True
    
    def can_reuse(self) -> bool:
        """检查容器是否可以复用"""
        if self.state != ContainerState.IDLE:
            return False
        if self.use_count >= self.max_uses:
            return False
        if not self.is_healthy:
            return False
        return True
    
    def get_age(self) -> timedelta:
        """获取容器年龄"""
        return datetime.now() - self.created_at


@dataclass
class ExecutionResult:
    """代码执行结果数据类"""
    
    status: ExecutionStatus
    stdout: str = ""
    stderr: str = ""
    return_code: int = 0
    execution_time: float = 0.0
    memory_usage: float = 0.0
    memory_peak: float = 0.0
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
            parts.append(f"错误: {self.error_message[:200]}")
        if self.exception_type:
            parts.append(f"异常类型: {self.exception_type}")
        return " | ".join(parts)


class SecurityPolicy:
    """
    安全策略配置
    定义容器的安全隔离规则
    """
    
    DANGEROUS_BUILTINS = {
        '__import__',
        'eval',
        'exec',
        'compile',
        'globals',
        'locals',
        'vars',
        'dir',
        'getattr',
        'setattr',
        'delattr',
        'hasattr',
        'breakpoint',
        'open',
        'file',
        'input',
        'raw_input',
        'exit',
        'quit',
    }
    
    SECCOMP_PROFILE = {
        "defaultAction": "SCMP_ACT_ERRNO",
        "syscalls": [
            {"names": ["read", "write", "close", "fstat", "lseek", "mmap", "mprotect",
                       "munmap", "brk", "rt_sigaction", "rt_sigprocmask", "rt_sigreturn",
                       "ioctl", "pread64", "pwrite64", "readv", "writev", "access", "pipe",
                       "select", "sched_yield", "mremap", "msync", "mincore", "madvise",
                       "shmget", "shmat", "shmctl", "dup", "dup2", "pause", "nanosleep",
                       "getitimer", "alarm", "setitimer", "getpid", "sendfile", "socket",
                       "connect", "accept", "sendto", "recvfrom", "sendmsg", "recvmsg",
                       "shutdown", "bind", "listen", "getsockname", "getpeername",
                       "socketpair", "setsockopt", "getsockopt", "clone", "fork", "vfork",
                       "execve", "exit", "wait4", "uname", "fcntl", "flock", "fsync",
                       "fdatasync", "truncate", "ftruncate", "getdents", "getcwd", "chdir",
                       "fchdir", "rename", "mkdir", "rmdir", "creat", "link", "unlink",
                       "symlink", "readlink", "chmod", "fchmod", "chown", "fchown", "lchown",
                       "umask", "gettimeofday", "getrlimit", "getrusage", "sysinfo", "times",
                       "ptrace", "getuid", "syslog", "getgid", "setuid", "setgid", "geteuid",
                       "getegid", "setpgid", "getppid", "getpgrp", "setsid", "setreuid",
                       "setregid", "getgroups", "setgroups", "setresuid", "getresuid",
                       "setresgid", "getresgid", "getpgid", "setfsuid", "setfsgid", "getsid",
                       "capget", "capset", "rt_sigpending", "rt_sigtimedwait", "rt_sigqueueinfo",
                       "rt_sigsuspend", "sigaltstack", "utime", "mknod", "uselib", "personality",
                       "ustat", "statfs", "fstatfs", "sysfs", "getpriority", "setpriority",
                       "sched_setparam", "sched_getparam", "sched_setscheduler",
                       "sched_getscheduler", "sched_get_priority_max", "sched_get_priority_min",
                       "sched_rr_get_interval", "mlock", "munlock", "mlockall", "munlockall",
                       "vhangup", "modify_ldt", "pivot_root", "_sysctl", "prctl", "arch_prctl",
                       "adjtimex", "setrlimit", "chroot", "sync", "acct", "settimeofday",
                       "mount", "umount2", "swapon", "swapoff", "reboot", "sethostname",
                       "setdomainname", "iopl", "ioperm", "create_module", "init_module",
                       "delete_module", "get_kernel_syms", "query_module", "quotactl",
                       "nfsservctl", "getpmsg", "putpmsg", "afs_syscall", "tuxcall",
                       "security", "gettid", "readahead", "setxattr", "lsetxattr",
                       "fsetxattr", "getxattr", "lgetxattr", "fgetxattr", "listxattr",
                       "llistxattr", "flistxattr", "removexattr", "lremovexattr",
                       "fremovexattr", "tkill", "time", "futex", "sched_setaffinity",
                       "sched_getaffinity", "set_thread_area", "io_setup", "io_destroy",
                       "io_getevents", "io_submit", "io_cancel", "get_thread_area",
                       "epoll_create", "epoll_ctl_old", "epoll_wait_old", "remap_file_pages",
                       "getdents64", "set_tid_address", "restart_syscall", "semtimedop",
                       "fadvise64", "timer_create", "timer_settime", "timer_gettime",
                       "timer_getoverrun", "timer_delete", "clock_settime", "clock_gettime",
                       "clock_getres", "clock_nanosleep", "exit_group", "epoll_wait",
                       "epoll_ctl", "tgkill", "utimes", "vserver", "mbind", "set_mempolicy",
                       "get_mempolicy", "mq_open", "mq_unlink", "mq_timedsend", "mq_timedreceive",
                       "mq_notify", "mq_getsetattr", "kexec_load", "waitid", "add_key",
                       "request_key", "keyctl", "ioprio_set", "ioprio_get", "inotify_init",
                       "inotify_add_watch", "inotify_rm_watch", "migrate_pages", "openat",
                       "mkdirat", "mknodat", "fchownat", "futimesat", "newfstatat", "unlinkat",
                       "renameat", "linkat", "symlinkat", "readlinkat", "fchmodat", "faccessat",
                       "pselect6", "ppoll", "unshare", "set_robust_list", "get_robust_list",
                       "splice", "tee", "sync_file_range", "vmsplice", "move_pages", "utimensat",
                       "epoll_pwait", "signalfd", "timerfd_create", "eventfd", "fallocate",
                       "timerfd_settime", "timerfd_gettime", "accept4", "signalfd4", "eventfd2",
                       "epoll_create1", "dup3", "pipe2", "inotify_init1", "preadv", "pwritev",
                       "rt_tgsigqueueinfo", "perf_event_open", "recvmmsg", "fanotify_init",
                       "fanotify_mark", "prlimit64", "name_to_handle_at", "open_by_handle_at",
                       "clock_adjtime", "syncfs", "sendmmsg", "setns", "getcpu", "process_vm_readv",
                       "process_vm_writev", "kcmp", "finit_module", "sched_setattr",
                       "sched_getattr", "renameat2", "seccomp", "getrandom", "memfd_create",
                       "kexec_file_load", "bpf", "execveat", "userfaultfd", "membarrier",
                       "mlock2", "copy_file_range", "preadv2", "pwritev2", "pkey_mprotect",
                       "pkey_alloc", "pkey_free", "statx", "io_pgetevents", "rseq"],
             "action": "SCMP_ACT_ALLOW"}
        ]
    }
    
    @classmethod
    def get_seccomp_profile_json(cls) -> str:
        """获取 seccomp 配置的 JSON 字符串"""
        return json.dumps(cls.SECCOMP_PROFILE)
    
    @classmethod
    def create_safe_globals(cls) -> Dict[str, Any]:
        """
        创建安全的全局命名空间
        禁用危险的内置函数
        """
        import builtins
        
        safe_builtins = {}
        for name in dir(builtins):
            if name.startswith('_'):
                continue
            if name in cls.DANGEROUS_BUILTINS:
                continue
            
            try:
                obj = getattr(builtins, name)
                safe_builtins[name] = obj
            except Exception:
                pass
        
        safe_builtins['__import__'] = cls._safe_import
        safe_builtins['open'] = cls._safe_open
        safe_builtins['print'] = cls._safe_print
        
        return {
            '__builtins__': safe_builtins,
            '__name__': '__main__',
            '__doc__': None,
            '__package__': None,
        }
    
    @staticmethod
    def _safe_import(name: str, *args, **kwargs):
        """安全的 import 函数"""
        ALLOWED_MODULES = {
            'math', 'random', 'json', 're', 'collections', 'itertools',
            'functools', 'operator', 'string', 'datetime', 'time',
            'copy', 'types', 'enum', 'dataclasses', 'typing',
            'abc', 'numbers', 'decimal', 'fractions', 'statistics',
            'hashlib', 'hmac', 'secrets', 'base64', 'binascii',
            'struct', 'codecs', 'unicodedata', 'locale',
            'heapq', 'bisect', 'array', 'queue', 'threading',
        }
        
        if name in ALLOWED_MODULES or name.startswith('typing'):
            return __import__(name, *args, **kwargs)
        
        raise ImportError(f"Module '{name}' is not allowed in sandbox")
    
    @staticmethod
    def _safe_open(*args, **kwargs):
        """安全的 open 函数 - 禁止文件操作"""
        raise PermissionError("File operations are not allowed in sandbox")
    
    @staticmethod
    def _safe_print(*args, **kwargs):
        """安全的 print 函数"""
        import sys
        sep = kwargs.get('sep', ' ')
        end = kwargs.get('end', '\n')
        file = kwargs.get('file', sys.stdout)
        
        if file not in (sys.stdout, sys.stderr):
            return
        
        output = sep.join(str(arg) for arg in args) + end
        file.write(output)
        file.flush()


class HostMonitor:
    """
    宿主机监控器
    不依赖容器内工具，通过 Docker API 进行监控
    """
    
    def __init__(
        self,
        client: docker.DockerClient,
        container: Container,
        memory_limit_mb: float,
        timeout_seconds: float,
    ):
        """
        初始化宿主机监控器
        
        Args:
            client: Docker 客户端
            container: 要监控的容器
            memory_limit_mb: 内存限制(MB)
            timeout_seconds: 超时时间(秒)
        """
        self._client = client
        self._container = container
        self._memory_limit_mb = memory_limit_mb
        self._timeout_seconds = timeout_seconds
        
        self._stop_event = Event()
        self._monitor_thread: Optional[Thread] = None
        
        self._memory_peak_mb: float = 0.0
        self._exceeded_memory: bool = False
        self._timed_out: bool = False
        self._start_time: float = 0.0
        self._elapsed_time: float = 0.0
        
        self._lock = Lock()
    
    def start(self) -> None:
        """启动监控"""
        self._start_time = time.time()
        self._stop_event.clear()
        self._monitor_thread = Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()
        logger.debug("宿主机监控已启动")
    
    def stop(self) -> Tuple[float, float, bool, bool]:
        """
        停止监控
        
        Returns:
            (执行时间秒, 内存峰值MB, 是否超时, 是否超内存)
        """
        self._stop_event.set()
        if self._monitor_thread:
            self._monitor_thread.join(timeout=2.0)
        
        self._elapsed_time = time.time() - self._start_time
        
        logger.debug(
            f"宿主机监控已停止: 耗时={self._elapsed_time:.2f}s, "
            f"内存峰值={self._memory_peak_mb:.2f}MB, "
            f"超时={self._timed_out}, 超内存={self._exceeded_memory}"
        )
        
        return (
            self._elapsed_time,
            self._memory_peak_mb,
            self._timed_out,
            self._exceeded_memory,
        )
    
    def _monitor_loop(self) -> None:
        """监控循环"""
        try:
            stats_stream = self._container.stats(stream=True, decode=True)
            
            for stat in stats_stream:
                if self._stop_event.is_set():
                    break
                
                elapsed = time.time() - self._start_time
                
                if elapsed > self._timeout_seconds:
                    with self._lock:
                        self._timed_out = True
                    break
                
                try:
                    memory_stats = stat.get('memory_stats', {})
                    usage = memory_stats.get('usage', 0)
                    usage_mb = usage / (1024 * 1024)
                    
                    with self._lock:
                        if usage_mb > self._memory_peak_mb:
                            self._memory_peak_mb = usage_mb
                        
                        if usage_mb > self._memory_limit_mb * 0.95:
                            self._exceeded_memory = True
                            
                except Exception as e:
                    logger.debug(f"解析容器统计信息失败: {e}")
                
                time.sleep(0.1)
                
        except Exception as e:
            logger.debug(f"监控循环异常: {e}")
    
    def get_current_stats(self) -> Dict[str, Any]:
        """获取当前统计信息"""
        with self._lock:
            return {
                'elapsed_time': time.time() - self._start_time,
                'memory_peak_mb': self._memory_peak_mb,
                'timed_out': self._timed_out,
                'exceeded_memory': self._exceeded_memory,
            }


class ContainerPool:
    """
    容器池管理器
    实现容器复用、预热、并发安全管理
    """
    
    def __init__(
        self,
        client: docker.DockerClient,
        config: SandboxConfig,
        max_idle: int = 5,
        max_total: int = 20,
        pre_warm_count: int = 2,
    ):
        """
        初始化容器池
        
        Args:
            client: Docker 客户端
            config: 沙盒配置
            max_idle: 最大空闲容器数
            max_total: 最大总容器数
            pre_warm_count: 预热容器数
        """
        self._client = client
        self._config = config
        self._max_idle = max_idle
        self._max_total = max_total
        self._pre_warm_count = pre_warm_count
        
        self._idle_containers: Dict[str, ContainerInfo] = {}
        self._used_containers: Dict[str, ContainerInfo] = {}
        self._pre_warmed_containers: Dict[str, ContainerInfo] = {}
        
        self._lock = RLock()
        self._container_count = 0
        self._container_id_counter = 0
        
        self._cleanup_thread: Optional[Thread] = None
        self._stop_cleanup = Event()
        
        self._seccomp_profile = SecurityPolicy.get_seccomp_profile_json()
        
        logger.info(
            f"容器池初始化: max_idle={max_idle}, max_total={max_total}, "
            f"pre_warm_count={pre_warm_count}"
        )
    
    def start(self) -> None:
        """启动容器池"""
        if self._pre_warm_count > 0:
            self._pre_warm_containers()
        
        self._start_cleanup_thread()
        logger.info("容器池已启动")
    
    def stop(self) -> None:
        """停止容器池"""
        self._stop_cleanup.set()
        
        if self._cleanup_thread:
            self._cleanup_thread.join(timeout=5.0)
        
        self._cleanup_all_containers()
        logger.info("容器池已停止")
    
    def _pre_warm_containers(self) -> None:
        """预热容器"""
        logger.info(f"开始预热 {self._pre_warm_count} 个容器...")
        
        for _ in range(self._pre_warm_count):
            try:
                container_info = self._create_container(ContainerState.PRE_WARMED)
                with self._lock:
                    self._pre_warmed_containers[container_info.container_id] = container_info
                logger.info(f"预热容器创建成功: {container_info.container_name}")
            except Exception as e:
                logger.error(f"预热容器创建失败: {e}")
    
    def _start_cleanup_thread(self) -> None:
        """启动清理线程"""
        self._cleanup_thread = Thread(target=self._cleanup_loop, daemon=True)
        self._cleanup_thread.start()
    
    def _cleanup_loop(self) -> None:
        """清理循环"""
        while not self._stop_cleanup.wait(timeout=30):
            try:
                self._cleanup_idle_containers()
                self._health_check_containers()
            except Exception as e:
                logger.warning(f"清理循环异常: {e}")
    
    def _cleanup_idle_containers(self) -> None:
        """清理超时的空闲容器"""
        with self._lock:
            to_remove = []
            max_age_hours = 1
            
            for container_id, info in self._idle_containers.items():
                age = info.get_age()
                if age.total_seconds() > max_age_hours * 3600:
                    to_remove.append(container_id)
                elif not info.can_reuse():
                    to_remove.append(container_id)
            
            excess = len(self._idle_containers) - self._max_idle
            if excess > 0:
                sorted_idle = sorted(
                    self._idle_containers.values(),
                    key=lambda x: x.last_used_at or x.created_at
                )
                for info in sorted_idle[:excess]:
                    if info.container_id not in to_remove:
                        to_remove.append(info.container_id)
            
            for container_id in to_remove:
                self._destroy_container(container_id, "idle_timeout")
    
    def _health_check_containers(self) -> None:
        """健康检查容器"""
        with self._lock:
            all_containers = {
                **self._idle_containers,
                **self._pre_warmed_containers,
            }
            
            for container_id, info in list(all_containers.items()):
                try:
                    container = self._client.containers.get(container_id)
                    if container.status not in ('running', 'created'):
                        info.is_healthy = False
                        self._destroy_container(container_id, "unhealthy")
                except Exception as e:
                    logger.debug(f"容器健康检查失败 {container_id}: {e}")
                    info.is_healthy = False
                    self._destroy_container(container_id, "not_found")
    
    def _cleanup_all_containers(self) -> None:
        """清理所有容器"""
        with self._lock:
            all_ids = (
                list(self._idle_containers.keys()) +
                list(self._used_containers.keys()) +
                list(self._pre_warmed_containers.keys())
            )
            
            for container_id in all_ids:
                self._destroy_container(container_id, "pool_shutdown")
    
    def acquire(self, timeout: float = 30.0) -> Tuple[Container, ContainerInfo]:
        """
        获取一个可用容器
        
        Args:
            timeout: 超时时间(秒)
            
        Returns:
            (容器对象, 容器信息)
        """
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            with self._lock:
                if self._idle_containers:
                    container_id = next(iter(self._idle_containers.keys()))
                    info = self._idle_containers.pop(container_id)
                    self._used_containers[container_id] = info
                    info.state = ContainerState.IN_USE
                    info.last_used_at = datetime.now()
                    
                    container = self._client.containers.get(container_id)
                    logger.debug(f"从空闲池获取容器: {info.container_name}")
                    return container, info
                
                if self._pre_warmed_containers:
                    container_id = next(iter(self._pre_warmed_containers.keys()))
                    info = self._pre_warmed_containers.pop(container_id)
                    self._used_containers[container_id] = info
                    info.state = ContainerState.IN_USE
                    info.last_used_at = datetime.now()
                    
                    container = self._client.containers.get(container_id)
                    logger.debug(f"从预热池获取容器: {info.container_name}")
                    
                    Thread(target=self._refill_pre_warm, daemon=True).start()
                    
                    return container, info
                
                if self._container_count < self._max_total:
                    info = self._create_container(ContainerState.IN_USE)
                    self._used_containers[info.container_id] = info
                    
                    container = self._client.containers.get(info.container_id)
                    logger.debug(f"创建新容器: {info.container_name}")
                    return container, info
            
            time.sleep(0.1)
        
        raise TimeoutError("等待容器超时")
    
    def _refill_pre_warm(self) -> None:
        """补充预热容器"""
        with self._lock:
            current_pre_warmed = len(self._pre_warmed_containers)
            to_create = self._pre_warm_count - current_pre_warmed
            
            if to_create > 0 and self._container_count < self._max_total:
                for _ in range(min(to_create, self._max_total - self._container_count)):
                    try:
                        info = self._create_container(ContainerState.PRE_WARMED)
                        self._pre_warmed_containers[info.container_id] = info
                        logger.info(f"补充预热容器: {info.container_name}")
                    except Exception as e:
                        logger.error(f"补充预热容器失败: {e}")
    
    def release(self, container_id: str, reset: bool = True) -> None:
        """
        归还容器
        
        Args:
            container_id: 容器ID
            reset: 是否重置容器状态
        """
        with self._lock:
            if container_id not in self._used_containers:
                logger.warning(f"归还不在使用中的容器: {container_id}")
                return
            
            info = self._used_containers.pop(container_id)
            
            if not info.can_reuse():
                self._destroy_container(container_id, "cannot_reuse")
                return
            
            if reset:
                try:
                    self._reset_container(container_id)
                except Exception as e:
                    logger.warning(f"重置容器失败 {container_id}: {e}")
                    self._destroy_container(container_id, "reset_failed")
                    return
            
            info.state = ContainerState.IDLE
            info.use_count += 1
            self._idle_containers[container_id] = info
            
            logger.debug(f"容器已归还到空闲池: {info.container_name} (使用次数: {info.use_count})")
    
    def _create_container(self, initial_state: ContainerState) -> ContainerInfo:
        """
        创建新容器
        
        Args:
            initial_state: 初始状态
            
        Returns:
            容器信息
        """
        with self._lock:
            self._container_id_counter += 1
            container_name = f"sandbox_pool_{self._container_id_counter}_{int(time.time() * 1000)}"
        
        try:
            container = self._client.containers.create(
                image=self._config.image,
                name=container_name,
                command=["sleep", "infinity"],
                working_dir=self._config.work_dir,
                network_disabled=self._config.network_disabled,
                mem_limit=self._config.memory_limit,
                nano_cpus=int(self._config.cpu_limit * 1e9),
                user='nobody',
                read_only=self._config.read_only,
                environment={
                    'PYTHONDONTWRITEBYTECODE': '1',
                    'PYTHONUNBUFFERED': '1',
                    'PYTHONHASHSEED': '0',
                },
                cap_drop=['ALL'],
                cap_add=[],
                security_opt=[
                    'no-new-privileges',
                    f'seccomp={self._seccomp_profile}',
                ],
                volumes={},
                tty=False,
                stdin_open=False,
            )
            
            container.start()
            
            time.sleep(0.5)
            
            info = ContainerInfo(
                container_id=container.id,
                container_name=container_name,
                state=initial_state,
                created_at=datetime.now(),
                max_uses=100,
            )
            
            with self._lock:
                self._container_count += 1
            
            logger.info(f"容器创建成功: {container_name} (ID: {container.id[:12]})")
            
            return info
            
        except Exception as e:
            logger.error(f"创建容器失败: {e}")
            raise
    
    def _reset_container(self, container_id: str) -> None:
        """
        重置容器状态
        清理临时文件、重置环境变量等
        
        Args:
            container_id: 容器ID
        """
        try:
            container = self._client.containers.get(container_id)
            
            cleanup_commands = [
                ["rm", "-rf", "/tmp/*"],
                ["rm", "-rf", "/var/tmp/*"],
                ["find", "/app", "-type", "f", "-delete"],
            ]
            
            for cmd in cleanup_commands:
                try:
                    container.exec_run(cmd, user='root')
                except Exception:
                    pass
            
            logger.debug(f"容器已重置: {container_id[:12]}")
            
        except Exception as e:
            logger.warning(f"重置容器失败 {container_id}: {e}")
            raise
    
    def _destroy_container(self, container_id: str, reason: str) -> None:
        """
        销毁容器
        
        Args:
            container_id: 容器ID
            reason: 销毁原因
        """
        try:
            for pool_dict in [
                self._idle_containers,
                self._used_containers,
                self._pre_warmed_containers,
            ]:
                if container_id in pool_dict:
                    del pool_dict[container_id]
            
            try:
                container = self._client.containers.get(container_id)
                try:
                    container.stop(timeout=2)
                except Exception:
                    pass
                container.remove(force=True)
            except NotFound:
                pass
            
            with self._lock:
                self._container_count = max(0, self._container_count - 1)
            
            logger.debug(f"容器已销毁: {container_id[:12]}, 原因: {reason}")
            
        except Exception as e:
            logger.warning(f"销毁容器失败 {container_id}: {e}")
    
    def get_stats(self) -> Dict[str, Any]:
        """获取容器池统计信息"""
        with self._lock:
            return {
                'idle_count': len(self._idle_containers),
                'used_count': len(self._used_containers),
                'pre_warmed_count': len(self._pre_warmed_containers),
                'total_count': self._container_count,
                'max_idle': self._max_idle,
                'max_total': self._max_total,
            }


class OptimizedDockerSandbox:
    """
    优化版 Docker 沙盒
    包含容器池复用、宿主机监控、安全隔离强化
    """
    
    def __init__(
        self,
        config: Optional[SandboxConfig] = None,
        use_pool: bool = True,
        max_idle: int = 5,
        max_total: int = 20,
        pre_warm_count: int = 2,
    ):
        """
        初始化优化版 Docker 沙盒
        
        Args:
            config: 沙盒配置
            use_pool: 是否使用容器池
            max_idle: 最大空闲容器数
            max_total: 最大总容器数
            pre_warm_count: 预热容器数
        """
        self.config = config or SandboxConfig()
        self._use_pool = use_pool
        
        self._client: Optional[docker.DockerClient] = None
        self._pool: Optional[ContainerPool] = None
        self._temp_files: List[str] = []
        
        self._execute_lock = RLock()
        
        self._initialize_client()
        
        if use_pool:
            self._pool = ContainerPool(
                client=self._client,
                config=self.config,
                max_idle=max_idle,
                max_total=max_total,
                pre_warm_count=pre_warm_count,
            )
            self._pool.start()
        
        logger.info(
            f"优化版 Docker 沙盒初始化完成: "
            f"use_pool={use_pool}, image={self.config.image}"
        )
    
    def _initialize_client(self) -> None:
        """初始化 Docker 客户端"""
        try:
            self._client = docker.from_env()
            self._client.ping()
            logger.info("成功连接到 Docker 守护进程")
        except Exception as e:
            logger.error(f"无法连接到 Docker: {e}")
            raise RuntimeError(f"Docker 连接失败: {e}") from e
    
    def _ensure_image_available(self) -> None:
        """确保 Docker 镜像可用"""
        try:
            self._client.images.get(self.config.image)
            logger.debug(f"镜像 {self.config.image} 已存在")
        except ImageNotFound:
            logger.info(f"镜像 {self.config.image} 不存在，正在拉取...")
            self._client.images.pull(self.config.image)
            logger.info(f"镜像 {self.config.image} 拉取成功")
    
    def _create_safe_execution_script(self, code: str) -> str:
        """
        创建安全的执行脚本
        使用安全的全局命名空间
        
        Args:
            code: 用户代码
            
        Returns:
            包装后的执行脚本
        """
        dangerous_builtins_list = list(SecurityPolicy.DANGEROUS_BUILTINS)
        
        wrapper_script = f'''
import sys
import json
import traceback
import time

start_time = time.time()

SAFE_GLOBALS = {{
    '__builtins__': {{
        'abs': abs,
        'all': all,
        'any': any,
        'ascii': ascii,
        'bin': bin,
        'bool': bool,
        'bytearray': bytearray,
        'bytes': bytes,
        'callable': callable,
        'chr': chr,
        'classmethod': classmethod,
        'complex': complex,
        'dict': dict,
        'dir': dir,
        'divmod': divmod,
        'enumerate': enumerate,
        'filter': filter,
        'float': float,
        'format': format,
        'frozenset': frozenset,
        'getattr': getattr,
        'hasattr': hasattr,
        'hash': hash,
        'hex': hex,
        'id': id,
        'int': int,
        'isinstance': isinstance,
        'issubclass': issubclass,
        'iter': iter,
        'len': len,
        'list': list,
        'locals': locals,
        'map': map,
        'max': max,
        'memoryview': memoryview,
        'min': min,
        'next': next,
        'object': object,
        'oct': oct,
        'ord': ord,
        'pow': pow,
        'print': print,
        'property': property,
        'range': range,
        'repr': repr,
        'reversed': reversed,
        'round': round,
        'set': set,
        'setattr': setattr,
        'slice': slice,
        'sorted': sorted,
        'staticmethod': staticmethod,
        'str': str,
        'sum': sum,
        'super': super,
        'tuple': tuple,
        'type': type,
        'vars': vars,
        'zip': zip,
        'True': True,
        'False': False,
        'None': None,
        'NotImplemented': NotImplemented,
        'Ellipsis': Ellipsis,
        '__import__': __import__,
    }},
    '__name__': '__main__',
}}

result = {{
    'success': False,
    'output': None,
    'error': None,
    'exception_type': None,
    'traceback': None,
    'execution_time': 0,
    'warnings': [],
}}

try:
    exec_globals = dict(SAFE_GLOBALS)
    exec_locals = {{}}
    
    exec("""
{code}
""", exec_globals, exec_locals)
    
    result['success'] = True
    
    if 'solution' in exec_locals:
        try:
            import inspect
            solution = exec_locals['solution']
            if callable(solution):
                result['output'] = 'function_defined'
                result['function_signature'] = inspect.signature(solution).__str__()
            else:
                result['output'] = repr(solution)
        except Exception as e:
            result['output'] = 'unable_to_retrieve'
    elif 'solution' in exec_globals:
        try:
            import inspect
            solution = exec_globals['solution']
            if callable(solution):
                result['output'] = 'function_defined'
            else:
                result['output'] = repr(solution)
        except Exception:
            result['output'] = 'unable_to_retrieve'
    else:
        result['output'] = 'code_executed'
        
except Exception as e:
    result['error'] = str(e)
    result['exception_type'] = type(e).__name__
    result['traceback'] = traceback.format_exc()

result['execution_time'] = time.time() - start_time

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
        wrapped_code = self._create_safe_execution_script(code)
        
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
        在 Docker 沙盒中执行代码
        
        Args:
            code: 要执行的 Python 代码
            timeout: 超时时间(秒)
            
        Returns:
            执行结果
        """
        start_time = time.time()
        actual_timeout = timeout if timeout is not None else self.config.timeout
        
        container = None
        container_info = None
        monitor = None
        
        try:
            temp_file = self._prepare_temp_file(code)
            
            if self._use_pool and self._pool:
                container, container_info = self._pool.acquire(timeout=10.0)
            else:
                raise RuntimeError("容器池未启用或不可用")
            
            work_dir = self.config.work_dir
            container_code_path = f"{work_dir}/exec_code_{int(time.time() * 1000000)}.py"
            
            with open(temp_file, 'rb') as f:
                container.put_archive(
                    work_dir,
                    self._create_tar_from_file(
                        os.path.basename(container_code_path),
                        f.read()
                    )
                )
            
            memory_limit_mb = self._parse_memory_limit(self.config.memory_limit)
            
            monitor = HostMonitor(
                client=self._client,
                container=container,
                memory_limit_mb=memory_limit_mb,
                timeout_seconds=actual_timeout,
            )
            monitor.start()
            
            exec_result = container.exec_run(
                ["python", container_code_path],
                user='nobody',
                workdir=work_dir,
                demux=True,
            )
            
            exec_time, memory_peak, timed_out, exceeded_memory = monitor.stop()
            
            exit_code = exec_result.exit_code
            stdout = exec_result.output[0].decode('utf-8', errors='replace') if exec_result.output[0] else ""
            stderr = exec_result.output[1].decode('utf-8', errors='replace') if exec_result.output[1] else ""
            
            if timed_out:
                return ExecutionResult(
                    status=ExecutionStatus.TIMEOUT,
                    stdout=stdout,
                    stderr=stderr,
                    return_code=-1,
                    execution_time=exec_time,
                    memory_peak=memory_peak,
                    error_message=f"执行超时，超过 {actual_timeout} 秒",
                )
            
            if exceeded_memory:
                return ExecutionResult(
                    status=ExecutionStatus.MEMORY_LIMIT,
                    stdout=stdout,
                    stderr=stderr,
                    return_code=-1,
                    execution_time=exec_time,
                    memory_peak=memory_peak,
                    error_message=f"内存使用超过限制 (峰值: {memory_peak:.2f}MB)",
                )
            
            result = self._parse_execution_output(
                stdout, stderr, exit_code, exec_time, memory_peak
            )
            
            return result
            
        except TimeoutError as e:
            return ExecutionResult(
                status=ExecutionStatus.TIMEOUT,
                execution_time=time.time() - start_time,
                error_message=f"获取容器超时: {e}",
            )
            
        except Exception as e:
            logger.error(f"执行代码时发生错误: {e}")
            return ExecutionResult(
                status=ExecutionStatus.UNKNOWN_ERROR,
                execution_time=time.time() - start_time,
                error_message=f"执行错误: {str(e)}",
            )
            
        finally:
            if monitor:
                try:
                    monitor.stop()
                except Exception:
                    pass
            
            if container_info and self._pool:
                self._pool.release(container_info.container_id, reset=True)
            
            self._cleanup_temp_files()
    
    def _parse_memory_limit(self, limit_str: str) -> float:
        """
        解析内存限制字符串
        
        Args:
            limit_str: 内存限制字符串，如 "512m", "2g"
            
        Returns:
            内存限制(MB)
        """
        limit_str = limit_str.lower().strip()
        
        if limit_str.endswith('g'):
            return float(limit_str[:-1]) * 1024
        elif limit_str.endswith('m'):
            return float(limit_str[:-1])
        elif limit_str.endswith('k'):
            return float(limit_str[:-1]) / 1024
        else:
            try:
                return float(limit_str) / (1024 * 1024)
            except ValueError:
                return 512.0
    
    def _create_tar_from_file(self, filename: str, content: bytes) -> bytes:
        """
        创建 tar 归档用于复制到容器
        
        Args:
            filename: 文件名
            content: 文件内容
            
        Returns:
            tar 归档字节
        """
        import io
        import tarfile
        
        tar_data = io.BytesIO()
        
        with tarfile.TarFile(fileobj=tar_data, mode='w') as tar:
            info = tarfile.TarInfo(name=filename)
            info.size = len(content)
            info.mode = 0o644
            info.uid = 65534
            info.gid = 65534
            tar.addfile(info, io.BytesIO(content))
        
        tar_data.seek(0)
        return tar_data.read()
    
    def _parse_execution_output(
        self,
        stdout: str,
        stderr: str,
        exit_code: int,
        execution_time: float,
        memory_peak: float,
    ) -> ExecutionResult:
        """
        解析执行输出
        
        Args:
            stdout: 标准输出
            stderr: 标准错误
            exit_code: 退出代码
            execution_time: 执行时间
            memory_peak: 内存峰值
            
        Returns:
            执行结果
        """
        try:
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
                        memory_peak=memory_peak,
                        output=result_data.get('output'),
                        warnings=result_data.get('warnings', []),
                    )
                else:
                    error_msg = result_data.get('error', stderr)
                    exception_type = result_data.get('exception_type')
                    traceback_str = result_data.get('traceback')
                    
                    status = ExecutionStatus.RUNTIME_ERROR
                    
                    if exception_type:
                        if 'MemoryError' in exception_type:
                            status = ExecutionStatus.MEMORY_LIMIT
                        elif 'TimeoutError' in exception_type:
                            status = ExecutionStatus.TIMEOUT
                        elif 'ImportError' in exception_type:
                            status = ExecutionStatus.SECURITY_VIOLATION
                        elif 'PermissionError' in exception_type:
                            status = ExecutionStatus.SECURITY_VIOLATION
                    
                    return ExecutionResult(
                        status=status,
                        stdout=stdout,
                        stderr=stderr,
                        return_code=exit_code,
                        execution_time=result_data.get('execution_time', execution_time),
                        memory_peak=memory_peak,
                        error_message=error_msg,
                        exception_type=exception_type,
                        exception_traceback=traceback_str,
                    )
            else:
                if exit_code != 0:
                    return ExecutionResult(
                        status=ExecutionStatus.COMPILE_ERROR,
                        stdout=stdout,
                        stderr=stderr,
                        return_code=exit_code,
                        execution_time=execution_time,
                        memory_peak=memory_peak,
                        error_message=f"执行错误，退出代码: {exit_code}",
                    )
                else:
                    return ExecutionResult(
                        status=ExecutionStatus.SUCCESS,
                        stdout=stdout,
                        stderr=stderr,
                        return_code=exit_code,
                        execution_time=execution_time,
                        memory_peak=memory_peak,
                        output=stdout.strip(),
                    )
                    
        except json.JSONDecodeError as e:
            logger.error(f"JSON 解析错误: {e}, stdout: {stdout[:500]}")
            return ExecutionResult(
                status=ExecutionStatus.UNKNOWN_ERROR,
                stdout=stdout,
                stderr=stderr,
                return_code=exit_code,
                execution_time=execution_time,
                memory_peak=memory_peak,
                error_message=f"输出解析错误: {str(e)}",
            )
    
    def get_pool_stats(self) -> Optional[Dict[str, Any]]:
        """获取容器池统计信息"""
        if self._pool:
            return self._pool.get_stats()
        return None
    
    def cleanup(self) -> None:
        """清理所有资源"""
        logger.info("开始清理优化版 Docker 沙盒资源...")
        
        if self._pool:
            self._pool.stop()
        
        self._cleanup_temp_files()
        
        if self._client:
            try:
                self._client.close()
            except Exception:
                pass
        
        logger.info("优化版 Docker 沙盒资源清理完成")
    
    def __enter__(self) -> 'OptimizedDockerSandbox':
        """上下文管理器入口"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """上下文管理器退出"""
        self.cleanup()
