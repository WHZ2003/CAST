# quick_driver.py
from api_clients import QwenVLClient

client = QwenVLClient(use_local=True, base_url="http://localhost:8000/v1",
                      model_name="Qwen/Qwen3-VL-8B-Thinking")

out = client.analyze_image(
    image="./demo.jpg",                # or an https:// URL
    system_prompt="You are helpful.",
    user_prompt="List the objects you see."
)
print(out)
