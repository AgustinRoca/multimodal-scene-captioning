# Multimodal Scene Captioning

An agentic pipeline that writes semantic captions for nuScenes driving scenes from camera, LiDAR and annotation inputs, and evaluates them on nuScenes-MQA question answering. The design is inspired by AgentInstruct (Mitra et al., 2024).

**Demo:** [agustinroca.github.io/multimodal-scene-captioning](https://agustinroca.github.io/multimodal-scene-captioning/) (source in `docs/`) walks through three scenes layer by layer. It shows the sensor inputs, every agent's output and the final caption.

**Status:** finished project (December 2025).

## Architecture

The pipeline has four layers:

1. **Content transformation:** parallel agents turn each modality into text.
   - `CameraAgent`: a vision-language model on the six camera images
   - `LiDARAgent`: processes the 3D point cloud into bird's-eye-view summaries
   - `SceneGraphAgent`: converts annotations into a structured scene graph
   - `CrossModalAgent`: exchanges information between modalities
2. **Seed feature generation:** several LLM agents extract features, each focused on one aspect: objects, spatial relations, dynamics, safety or scene structure.
3. **Feature refinement:** a suggester agent and an editor agent iterate on the features.
4. **Caption generation:** produces a structured JSON caption and answers nuScenes-MQA questions from it.

## Setup

### 1. Python environment

Use Python 3.10.

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Data

- **nuScenes:** download from [nuscenes.org](https://www.nuscenes.org/download). A free account is needed. `v1.0-mini` (10 scenes, about 3.5 GB) is enough to try the pipeline. Extract it to `data/nuscenes/`.
- **nuScenes-MQA:** download the annotations linked from [turingmotors/NuScenes-MQA](https://gh.ali360.cloudns.ch/turingmotors/NuScenes-MQA) and put `df_train_mqa.csv` in `data/nuscenes-mqa/`.

```
data/
├── nuscenes/v1.0-mini/      # samples/, sweeps/, maps/, v1.0-mini/
└── nuscenes-mqa/df_train_mqa.csv
```

### 3. Azure OpenAI

The agents call Azure OpenAI. Deploy `gpt-4o-mini`, and optionally `gpt-4o`, then:

```bash
cp .env.example .env   # fill in your endpoint and key
```

## Usage

All scripts are run from the repo root.

| Command | What it does |
| --- | --- |
| `USE_MOCK=1 python src/mock_test.py` | Runs the pipeline once on built-in mock data. Needs Azure OpenAI, but not nuScenes. |
| `python src/mock_test.py` | The same, on the first nuScenes sample |
| `python src/evaluation_framework.py` | Ablation over modality combinations on nuScenes-MQA. Writes CSVs to `evaluation_results/`. |
| `python src/baseline_gpt4o.py` | Plain GPT-4o baseline: caption first, then answer from the caption only |
| `python src/graphs.py` | Plots and tables from the evaluation CSVs. Set the paths in `main()`. |
| `python src/generate_detailed_logs.py` | Logs every agent's output for three scenes. Used for the demo in `docs/`. |
| `python src/export_sample_data.py <sample_token> [out_dir]` | Exports one sample's images, LiDAR BEV renders and annotations |

## Cost

At gpt-4o-mini prices ($0.15 per 1M input tokens, $0.60 per 1M output tokens), one scene through all four layers costs about $0.0065:

| Layer | Input tokens | Output tokens | Cost |
| --- | --- | --- | --- |
| 1. Content transformation (5 agents) | ~15K | ~2K | ~$0.0034 |
| 2. Seed features (5 agents) | ~5K | ~1K | ~$0.0014 |
| 3. Refinement (2 agents) | ~3K | ~1K | ~$0.0011 |
| 4. Caption (1 agent) | ~2K | ~0.5K | ~$0.0006 |

## Project layout

| Path | Contents |
| --- | --- |
| `src/agents/` | One module per agent, grouped by layer |
| `src/pipeline.py` | Wires the layers together (`SemanticCaptioningPipeline`) |
| `src/nuscenes_loader.py` | nuScenes and mock-data loading |
| `docs/` | Static demo page and its assets |
| `data/`, `evaluation_results/`, `exported_data/` | Local inputs and outputs, ignored by git |

## References

- Mitra et al., 2024. *AgentInstruct: Toward Generative Teaching with Agentic Flows.*
- Inoue et al., 2023. [*NuScenes-MQA: Integrated Evaluation of Captions and QA for Autonomous Driving Datasets using Markup Annotations.*](https://arxiv.org/abs/2312.06352)
- [nuScenes dataset](https://www.nuscenes.org/)

## License

[MIT](LICENSE)
