# Vision model API interfaces

`model_api.py` uses the study's classification prompt, chronological image selection
and image preprocessing. Supply local image files
matching `data/streetview/model_input_images.csv` and your own API credentials.

| Provider argument | Model ID used in this study | Environment variable |
|---|---|---|
| `claude` | `claude-opus-4-7` | `ANTHROPIC_API_KEY` |
| `gpt` | `gpt-5` | `OPENAI_API_KEY` |
| `gemini` | `gemini-3.1-pro-preview` | `GEMINI_API_KEY` |
| `glm` | `glm-4.5v` | `ZAI_API_KEY` |
| `qwen` | Qwen3.6 served locally; use the server's model ID | `QWEN_API_KEY` if required |

Install the request dependencies:

```bash
python -m pip install -r requirements-upstream.txt
```

Run one building, for example with Claude:

```bash
python code/model_api.py --provider claude --model claude-opus-4-7 --building 243771 --image-root local_data/images
```

Use the same command with `--provider gpt --model gpt-5`,
`--provider gemini --model gemini-3.1-pro-preview`, or
`--provider glm --model glm-4.5v` to select another provider.
For a locally hosted Qwen endpoint:

```bash
python code/model_api.py --provider qwen --model YOUR_LOCAL_MODEL_ID --base-url http://127.0.0.1:8088/v1 --building 243771 --image-root local_data/images
```

The JSON prediction and response are saved under
`local_data/model_runs/`. `--max-output-tokens`
overrides the request budget. `--verify-image-hashes` checks local files against
the recorded image hashes. Each command requests inference for one building;
the numerical `run.py` commands use the supplied analysis data without API calls.

API references: [Claude](https://platform.claude.com/docs/en/build-with-claude/vision),
[OpenAI](https://developers.openai.com/api/docs/guides/images-vision),
[Gemini](https://ai.google.dev/gemini-api/docs/image-understanding),
[GLM](https://docs.z.ai/guides/vlm/glm-4.5v).
