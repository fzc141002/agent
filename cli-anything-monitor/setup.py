from setuptools import find_namespace_packages, setup

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="cli-anything-log",
    version="0.1.0",
    description="DongMonitor 日志检索 CLI - 通过 tianmeng_search 接口跨机器流式 grep 应用日志",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="cli-anything-monitor",
    url="https://coding.jd.com/cli_anything/cli-anything-monitor",
    packages=find_namespace_packages(include=["cli_anything", "cli_anything.*"]),
    python_requires=">=3.9",
    install_requires=[
        "click>=8.0",
        "requests>=2.28",
        "rich>=13.0",
    ],
    extras_require={
        "repl": ["prompt_toolkit>=3.0"],
    },
    entry_points={
        "console_scripts": [
            "cli-anything-log=cli_anything.log.cli:cli",
        ],
    },
    include_package_data=True,
    package_data={
        "cli_anything.log": ["skills/*.md"],
    },
    zip_safe=False,
)