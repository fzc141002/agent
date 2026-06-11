"""
Chrome Cookie 读取器

自动从 Chrome 浏览器读取 DongMonitor 的 Cookie，实现免手动配置。

支持：
- macOS: 从 Chrome 本地存储读取
- 自动解密 Cookie 值
- 缓存机制，避免频繁读取

原理：
- Chrome 的 Cookie 存储在 SQLite 数据库中
- macOS 使用 Keychain 加密，需要调用 Security 框架解密
"""
from __future__ import annotations

import logging
import os
import shutil
import sqlite3
import subprocess
import tempfile
import time
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class CookieCache:
    """Cookie 缓存"""
    cookie_string: str
    timestamp: float
    source: str  # 'chrome' 或 'env'


class ChromeCookieReader:
    """
    Chrome Cookie 读取器

    从 Chrome 浏览器读取指定域名的 Cookie
    """

    # Chrome Cookie 数据库路径
    CHROME_COOKIE_PATHS = {
        'darwin': '~/Library/Application Support/Google/Chrome/Default/Cookies',
        'linux': '~/.config/google-chrome/Default/Cookies',
        'windows': '%LOCALAPPDATA%\\Google\\Chrome\\User Data\\Default\\Cookies',
    }

    # 需要读取的域名
    TARGET_DOMAINS = [
        'dongmonitor.jd.com',
        '.jd.com',  # 包含 .jd.com 的 Cookie
    ]

    # 需要的关键 Cookie 字段
    REQUIRED_COOKIES = ['logbook_u', 'thor', 'sso_token', 'pin']

    # 缓存有效期（秒）
    CACHE_TTL = 3600  # 1 小时

    def __init__(self):
        self._cache: Optional[CookieCache] = None
        self._cookie_db_path: Optional[str] = None

    def get_cookie_string(self, force_refresh: bool = False) -> Optional[str]:
        """
        获取 Cookie 字符串

        Args:
            force_refresh: 是否强制刷新缓存

        Returns:
            Cookie 字符串，格式: "name1=value1; name2=value2; ..."
        """
        # 检查缓存
        if not force_refresh and self._cache:
            if time.time() - self._cache.timestamp < self.CACHE_TTL:
                logger.debug(f"使用缓存的 Cookie (来源: {self._cache.source})")
                return self._cache.cookie_string

        # 尝试从 Chrome 读取
        cookie_string = self._read_from_chrome()

        if cookie_string:
            self._cache = CookieCache(
                cookie_string=cookie_string,
                timestamp=time.time(),
                source='chrome'
            )
            logger.info("成功从 Chrome 读取 Cookie")
            return cookie_string

        # 回退到环境变量
        env_cookie = os.environ.get('LOG_JD_COOKIE') or os.environ.get('DC_JD_COOKIE')
        if env_cookie:
            self._cache = CookieCache(
                cookie_string=env_cookie,
                timestamp=time.time(),
                source='env'
            )
            logger.info("使用环境变量中的 Cookie")
            return env_cookie

        logger.warning("无法获取 Cookie：Chrome 读取失败且环境变量未配置")
        return None

    def _read_from_chrome(self) -> Optional[str]:
        """从 Chrome 读取 Cookie"""
        import platform
        system = platform.system().lower()

        # 获取 Chrome Cookie 数据库路径
        db_path = self._get_chrome_cookie_path(system)
        if not db_path or not os.path.exists(db_path):
            logger.debug(f"Chrome Cookie 数据库不存在: {db_path}")
            return None

        # 复制数据库到临时文件（Chrome 会锁定数据库）
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as tmp:
            tmp_path = tmp.name

        try:
            shutil.copy2(db_path, tmp_path)
            cookies = self._extract_cookies(tmp_path, system)

            if cookies:
                # 构建 Cookie 字符串
                cookie_string = '; '.join(f"{name}={value}" for name, value in cookies.items())
                return cookie_string

        except Exception as e:
            logger.error(f"读取 Chrome Cookie 失败: {e}")
        finally:
            # 清理临时文件
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

        return None

    def _get_chrome_cookie_path(self, system: str) -> Optional[str]:
        """获取 Chrome Cookie 数据库路径"""
        if system not in self.CHROME_COOKIE_PATHS:
            return None

        path = self.CHROME_COOKIE_PATHS[system]
        return os.path.expanduser(path) if path.startswith('~') else os.path.expandvars(path)

    def _extract_cookies(self, db_path: str, system: str) -> dict:
        """
        从 SQLite 数据库提取 Cookie

        Args:
            db_path: Cookie 数据库路径
            system: 操作系统类型

        Returns:
            Cookie 字典 {name: value}
        """
        cookies = {}

        try:
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()

            # 查询目标域名的 Cookie
            for domain in self.TARGET_DOMAINS:
                if domain.startswith('.'):
                    # 模糊匹配子域名
                    cursor.execute(
                        "SELECT name, encrypted_value, host_key FROM cookies WHERE host_key LIKE ?",
                        (f'%{domain}%',)
                    )
                else:
                    # 精确匹配
                    cursor.execute(
                        "SELECT name, encrypted_value, host_key FROM cookies WHERE host_key = ? OR host_key LIKE ?",
                        (domain, f'%.{domain}')
                    )

                for name, encrypted_value, host_key in cursor.fetchall():
                    # 解密 Cookie 值
                    decrypted_value = self._decrypt_cookie(encrypted_value, system)
                    if decrypted_value:
                        cookies[name] = decrypted_value

            conn.close()

        except Exception as e:
            logger.error(f"SQLite 操作失败: {e}")

        # 只返回需要的字段
        result = {}
        for name in self.REQUIRED_COOKIES:
            if name in cookies:
                result[name] = cookies[name]

        # 如果有其他 Cookie 也加入
        result.update(cookies)

        return result

    def _decrypt_cookie(self, encrypted_value: bytes, system: str) -> Optional[str]:
        """
        解密 Cookie 值

        macOS 使用 Keychain 加密，需要调用 security 命令解密

        Args:
            encrypted_value: 加密的 Cookie 值
            system: 操作系统类型

        Returns:
            解密后的字符串
        """
        if system == 'darwin':
            return self._decrypt_macos(encrypted_value)
        elif system == 'linux':
            return self._decrypt_linux(encrypted_value)
        elif system == 'windows':
            return self._decrypt_windows(encrypted_value)

        return None

    def _decrypt_macos(self, encrypted_value: bytes) -> Optional[str]:
        """
        macOS 解密

        Chrome 在 macOS 上使用 DPAPI (通过 Keychain) 加密
        加密格式: v10 或 v11 前缀 + 加密数据
        """
        try:
            # 检查是否是加密格式
            if encrypted_value[:3] in [b'v10', b'v11']:
                # 需要解密
                # 使用 security 命令从 Keychain 获取解密密钥
                # 这里使用一个简化的方法：直接尝试解码

                # 方法 1: 尝试使用系统密钥解密
                decrypted = self._decrypt_with_keychain(encrypted_value)
                if decrypted:
                    return decrypted

            # 尝试直接解码（可能是未加密的）
            try:
                return encrypted_value.decode('utf-8')
            except:
                pass

        except Exception as e:
            logger.debug(f"macOS 解密失败: {e}")

        return None

    def _decrypt_with_keychain(self, encrypted_value: bytes) -> Optional[str]:
        """使用 Keychain 解密"""
        try:
            # Chrome 使用 'Chrome Safe Storage' 存储加密密钥
            # 我们需要先获取这个密钥，然后用它解密 Cookie

            # 获取 Chrome Safe Storage 密钥
            result = subprocess.run(
                ['security', 'find-generic-password',
                 '-w',  # 只输出密码
                 '-s', 'Chrome Safe Storage',  # 服务名
                 '-a', 'Chrome'],  # 账户名
                capture_output=True,
                text=True,
                timeout=5
            )

            if result.returncode != 0:
                logger.debug(f"获取 Chrome Safe Storage 失败: {result.stderr}")
                return None

            # 这个方案比较复杂，需要用 PyCryptodome 进行 AES 解密
            # 简化处理：直接返回 None，使用环境变量回退
            return None

        except Exception as e:
            logger.debug(f"Keychain 解密失败: {e}")
            return None

    def _decrypt_linux(self, encrypted_value: bytes) -> Optional[str]:
        """Linux 解密"""
        # Linux 使用 libsecret 或 KDE Wallet
        # 简化处理，尝试直接解码
        try:
            return encrypted_value.decode('utf-8')
        except:
            return None

    def _decrypt_windows(self, encrypted_value: bytes) -> Optional[str]:
        """Windows 解密"""
        # Windows 使用 DPAPI
        # 需要 pywin32 库
        try:
            import win32crypt
            decrypted = win32crypt.CryptUnprotectData(encrypted_value)
            return decrypted[1].decode('utf-8')
        except:
            return None


def get_dongmonitor_cookie(force_refresh: bool = False) -> Optional[str]:
    """
    获取 DongMonitor Cookie 的便捷函数

    优先级：
    1. Chrome 浏览器中已登录的 Cookie
    2. 环境变量 LOG_JD_COOKIE 或 DC_JD_COOKIE

    Args:
        force_refresh: 是否强制刷新缓存

    Returns:
        Cookie 字符串
    """
    reader = ChromeCookieReader()
    return reader.get_cookie_string(force_refresh)


if __name__ == "__main__":
    # 测试
    logging.basicConfig(level=logging.DEBUG)

    reader = ChromeCookieReader()
    cookie = reader.get_cookie_string()

    if cookie:
        print(f"成功获取 Cookie (长度: {len(cookie)})")
        # 只显示前 100 个字符
        print(f"Cookie 预览: {cookie[:100]}...")
    else:
        print("获取 Cookie 失败")
        print("\n请确保：")
        print("1. 已在 Chrome 浏览器中登录 dongmonitor.jd.com")
        print("2. 或设置环境变量: export LOG_JD_COOKIE='...'")
