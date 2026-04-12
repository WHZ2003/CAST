"""Command-line bridge for the local QwenVLClient methods."""
import argparse
import json
import sys
from pathlib import Path

from api_clients import QwenVLClient


def _load_payload(payload_path: Path) -> dict:
    with payload_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _print_response(result: dict) -> None:
    print(json.dumps(result, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Local CLI for QwenVLClient")
    parser.add_argument("--method", choices=[
        "analyze_image", "analyze_scene_graph", "filter_detections",
        "run_qwen_image_edit", "assess_inpainted_quality"
    ], required=True)
    parser.add_argument("--payload", type=Path, required=True)
    args = parser.parse_args()

    payload = _load_payload(args.payload)
    client = QwenVLClient()

    try:
        if args.method == "analyze_image":
            result = client.analyze_image(
                payload["image"], payload.get("system_prompt", ""), payload.get("user_prompt", "")
            )
        elif args.method == "analyze_scene_graph":
            result = client.analyze_scene_graph(
                payload["image"], payload.get("system_prompt", ""), payload.get("user_prompt", "")
            )
        elif args.method == "filter_detections":
            result = client.filter_detections(
                payload["masked_image"],
                payload["detection_data"],
                payload.get("annotated_image"),
            )
        elif args.method == "run_qwen_image_edit":
            result = client.run_qwen_image_edit(payload["image"], payload.get("prompt", ""))
        elif args.method == "assess_inpainted_quality":
            result = client.assess_inpainted_quality(
                payload["original_image"], payload["inpainted_image"], payload.get("object_description", "")
            )
        else:
            raise ValueError("Unknown method")

        _print_response({"status": "ok", "result": result})
    except Exception as exc:
        _print_response({"status": "error", "error": str(exc)})
        sys.exit(1)


if __name__ == "__main__":
    main()