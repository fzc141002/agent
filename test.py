"""
GLM API 连通性测试脚本

使用方式:
    python test.py

如需修改配置，编辑下方 API_KEY、BASE_URL、MODEL 变量
"""
from openai import OpenAI

# ============ 配置区 ============
API_KEY = "pk-35f7ca27-e3b2-4c60-9b00-8da19f0a5a3d"
BASE_URL = "http://ai-api.jdcloud.com/v1"
MODEL = "GLM-5"
# ================================


def test_connection():
    """测试 API 连通性"""
    print(f"测试配置:")
    print(f"  BASE_URL: {BASE_URL}")
    print(f"  MODEL: {MODEL}")
    print(f"  API_KEY: {API_KEY[:10]}...{API_KEY[-4:]}")
    print()

    client = OpenAI(
        api_key=API_KEY,
        base_url=BASE_URL,
    )

    # 测试 1: 简单对话
    print("=" * 50)
    print("测试 1: 简单对话")
    print("=" * 50)
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": "你好，请简短回复"}],
            max_tokens=50,
        )
        print("✓ 连接成功!")
        print(f"模型回复: {response.choices[0].message.content}")
        if response.usage:
            print(f"Token 用量: input={response.usage.prompt_tokens}, output={response.usage.completion_tokens}")
    except Exception as e:
        print(f"✗ 连接失败: {type(e).__name__}")
        print(f"错误信息: {e}")
        return False

    # 测试 2: JSON 输出
    print()
    print("=" * 50)
    print("测试 2: JSON 输出")
    print("=" * 50)
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": "请以 JSON 格式返回: {\"name\": \"测试\", \"status\": \"成功\"}"}],
            max_tokens=100,
        )
        print("✓ JSON 测试成功!")
        print(f"模型回复: {response.choices[0].message.content}")
    except Exception as e:
        print(f"✗ JSON 测试失败: {e}")

    print()
    print("=" * 50)
    print("测试完成!")
    print("=" * 50)
    return True


if __name__ == "__main__":
    test_connection()
