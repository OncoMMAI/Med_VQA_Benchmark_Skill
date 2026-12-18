"""Check portability with synthetic inputs and no network calls."""

import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "benchmark"))
import benchmark_vqa as runner
from benchmark_vqa_blind import blind_config


def test_all_configurations(tmp_path, monkeypatch):
    monkeypatch.setenv("VQA_DATASETS_DIR", str(tmp_path / "inputs"))
    monkeypatch.setenv("VQA_ARTIFACTS_DIR", str(tmp_path / "outputs"))
    configs = list((ROOT / "benchmark/config").glob("*/*.yaml"))
    assert configs
    outputs = set()
    for path in configs:
        cfg = runner.load_config(path)
        assert Path(cfg["input_file"]).is_relative_to(tmp_path / "inputs")
        for item in (cfg, blind_config(path)):
            output = Path(item["output_file"])
            assert output.is_relative_to(tmp_path / "outputs")
            assert output not in outputs
            outputs.add(output)


def test_prepare_only(tmp_path, monkeypatch):
    monkeypatch.setenv("VQA_DATASETS_DIR", str(tmp_path))
    monkeypatch.setenv("VQA_ARTIFACTS_DIR", str(tmp_path))
    monkeypatch.setenv("VQA_MODEL_GEMMA4", "test-model")
    path = ROOT / "benchmark/config/brain_new/config_brain_new_gemma4_general.yaml"
    cfg = runner.load_config(path)
    assert cfg["model_name"] == "test-model"
    source = Path(cfg["input_file"])
    source.parent.mkdir(parents=True)
    question = {"field": "marker", "question": "Synthetic?", "choices": {"A": "Yes", "B": "No"}, "correct_answer": "A"}
    source.write_text(json.dumps({"data": [{"img_path": "fixture", "questions": [question]}]}))
    for script, settings in [("benchmark_vqa.py", cfg), ("benchmark_vqa_blind.py", blind_config(path))]:
        subprocess.run([sys.executable, "-B", str(ROOT / "benchmark" / script),
                        str(path), "--prepare-only", "--limit-cases", "2"], cwd=tmp_path, check=True)
        assert "Synthetic?" in Path(settings["output_file"]).read_text()


def test_image_and_endpoint_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("VQA_IMAGE_ROOT", str(tmp_path))
    monkeypatch.setenv("VQA_OLD_IMAGE_ROOT", str(tmp_path / "old"))
    assert runner.normalize_path(str(tmp_path / "old" / "one")) == tmp_path / "one"
    assert runner.normalize_path("one") == tmp_path / "one"
    client = Mock()
    monkeypatch.setattr(runner, "AzureOpenAI", client)
    monkeypatch.setenv("AZURE_API_KEY", "test")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "synthetic")
    runner.get_client({"backend": "openai", "model_name": "test"})
    assert client.call_args.kwargs["azure_endpoint"] == "synthetic"


def test_yaml_sampling_seed():
    from benchmark import DEFAULT_SEED

    for path in (ROOT / "benchmark/config").glob("*/*.yaml"):
        assert runner.load_config(path)["seed"] == DEFAULT_SEED == 42
