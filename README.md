# Brain-LLMs

**Can a language model's hidden layers predict what a brain does while it listens to a story?**

I took embeddings from eight language models (BERT, GPT-2, three OPT models, two Mamba models and XLM-RoBERTa), layer by layer, and used them to predict one person's fMRI activity during 43 minutes of spoken stories. None of the models was trained on brain data. Their strongest predictions still land on superior temporal cortex, the region that processes speech and language.

<p align="center">
  <a href="https://nandish02.github.io/Brain-LLMs/"><img src="assets/brain_spin.gif" alt="Rotating 3D brain. Superior temporal cortex is brightest on both sides." width="720"></a>
</p>
<p align="center"><em>BERT layer 8. Red: predicted and measured activity rise and fall together. Grey: no relationship.</em><br>
<strong><a href="https://nandish02.github.io/Brain-LLMs/">Open the interactive 3D brain</a></strong> to switch models and layers and read the score of any region.</p>

## Results

| | |
|---|---|
| Highest score in any region | **r = 0.25** (Mamba-130M, layer 12) |
| Left superior temporal gyrus | above zero in **30 of 30** saved maps, mean r = 0.13 |
| Language regions vs. the rest of the brain | mean r = **0.048** vs. 0.009 |
| Fluid-filled ventricles, where nothing should be predictable | mean r = −0.002 |

Scores are Pearson correlations between predicted and measured activity on scans the regression had not seen. Whole-brain averages are close to zero because most of the brain is not following the story. The signal is in where the scores are high.

### Six models, the same region

![Left hemisphere for six models. Superior temporal cortex is the brightest area in each.](assets/model_grid.png)

These are transformers that read left to right, transformers that read both ways, and a state-space model with no attention at all. All six highlight the same strip of cortex.

### The best layer is usually in the middle

![Mean score by layer for eight models.](assets/layer_profiles.png)

For BERT, GPT-2 and OPT-125M, which were tested from bottom to top, the score rises to a middle layer and falls again by the last one. XLM-RoBERTa is the exception: it is weak throughout and best at layer 2. The OPT-350M, OPT-1.3B and Mamba models have 24 to 48 layers, so layers 2 to 12 show only their early part.

A [2025 study of 14 LLMs](https://arxiv.org/abs/2505.22563) also found that intermediate layers match the brain best.

### Which regions respond

![Scores for the ten best-predicted regions.](assets/top_regions.png)

Superior temporal regions take three of the top four places. The other is the left superior longitudinal fasciculus, a white-matter tract that runs beside this cortex. At this resolution its score probably includes signal from the neighbouring grey matter.

### Left and right

![Left and right hemisphere scores for seven language regions.](assets/hemispheres.png)

The superior temporal gyrus responds equally on both sides. The left side leads in the posterior temporal and angular regions, and the right leads slightly in inferior frontal cortex.

<details>
<summary><strong>Mean score for every model and layer</strong></summary>

| Model | L2 | L4 | L6 | L8 | L10 | L12 |
|---|---|---|---|---|---|---|
| BERT-base | 0.015 | 0.015 | 0.019 | **0.023** | 0.022 | 0.015 |
| GPT-2 | 0.013 | **0.019** | 0.018 | 0.017 | 0.013 | 0.011 |
| GPT-2 (2-back) | 0.015 | **0.024** | 0.021 | 0.017 | 0.015 | 0.013 |
| GPT-2 (3-back) | 0.010 | **0.017** | 0.016 | 0.012 | 0.010 | 0.007 |
| GPT-2 (4-back) | 0.007 | **0.014** | 0.014 | 0.010 | 0.009 | 0.006 |
| OPT-125M | 0.014 | 0.019 | **0.020** | 0.020 | 0.013 | 0.011 |
| OPT-350M | **0.013** | 0.012 | 0.009 | 0.003 | 0.004 | 0.005 |
| OPT-1.3B | 0.010 | 0.010 | 0.013 | **0.018** | 0.018 | 0.015 |
| Mamba-130M | 0.011 | 0.015 | **0.019** | 0.018 | 0.018 | 0.017 |
| Mamba-370M | 0.006 | 0.007 | 0.010 | 0.011 | **0.013** | 0.011 |
| XLM-RoBERTa | **0.008** | 0.005 | 0.006 | 0.004 | 0.000 | 0.004 |

The 2-, 3- and 4-back rows are GPT-2 variants that use several previous words. The 2-back variant at layer 4 has the highest whole-brain mean of any run. Full tables: [`layer_summary.csv`](results_summary/layer_summary.csv), [`parcel_scores.csv`](results_summary/parcel_scores.csv).
</details>

## How it works

```mermaid
flowchart LR
    A[Four spoken stories] --> B[Word-timed transcript]
    B --> C[Language model<br>hidden layer 2 to 12]
    C --> D[Average embeddings<br>per 1.5 s scan]
    D --> E[Add 3 to 7.5 s<br>blood-flow delay]
    E --> F[Ridge regression]
    A --> G[fMRI, 189 regions<br>1,709 scans]
    G --> F
    F --> H[Correlate prediction<br>with held-out scans]
```

- **Data:** subject 127 from the [Narratives](https://doi.org/10.1038/s41597-021-01033-3) fMRI dataset, listening to four stories.
- **Regions:** the 189-region JHU atlas, covering cortex, deep structures and white matter.
- **Model:** kernel ridge regression with two outer folds for testing and five inner folds to choose the penalty. The outer split falls partway through the second story, so the test scans are new but one story appears on both sides.

## Where this fits: predicting the brain and reading it

This project is an **encoding** model: it goes from the stimulus to brain activity. Recent work that reconstructs what someone was watching runs the same mapping backwards, which is called **decoding**. Both depend on the same idea: features learned by an AI model line up with activity in the brain.

| Direction | Work | What it shows |
|---|---|---|
| Stimulus → brain | **This project** | Text-model layers predict activity in speech and language cortex |
| Stimulus → brain | [TRIBE](https://arxiv.org/abs/2507.22229) (2025) | Text, audio and video features combined to predict responses to films; first place in the Algonauts 2025 challenge |
| Stimulus → brain | [TRIBE v2](https://arxiv.org/abs/2605.04326) (2026) | The same approach scaled to 720 people and over 1,000 hours of fMRI |
| Brain → video | [Mind-Video](https://arxiv.org/abs/2305.11675) (2023), [NeuroClips](https://arxiv.org/abs/2410.19452) (2024) | fMRI signals guide a diffusion model that rebuilds the clip a person watched |
| Brain → video | [SemVideo](https://arxiv.org/abs/2602.21819) (2026) | Adds layered text descriptions to keep objects and motion consistent |
| Brain → text | [Mind captioning](https://doi.org/10.1126/sciadv.adw1464) (2025) | Linear models map brain activity to language-model features, then search for a sentence that matches |

Mind captioning is the closest relative. It fits a linear map between fMRI and language-model features, as this project does, in the opposite direction.

## Limits

- **One participant.** The maps show what happens in this person's brain, not in people generally.
- **No significance test.** The scores have not been compared with a shuffled baseline.
- **Speech itself is a confound.** Scans without words get an all-zero embedding, so part of the superior temporal score may come from telling speech from silence.
- **Wide models may be cut short.** The saved notebook keeps 768 features per scan, but OPT-350M, OPT-1.3B and Mamba-370M are wider than that. Compare model sizes with care.

Next steps are more participants, a shuffled baseline, a speech-rate control, and all layers of the larger models.

## Explore or rebuild

The figures and the 3D viewer are built from the saved maps. This needs no GPU and runs no language model. The repository is about 750 MB because it includes the embeddings.

```bash
pip install -r requirements.txt
python scripts/extract_parcel_scores.py   # saved maps -> CSV tables
python scripts/build_viewer_data.py       # CSV + atlas -> docs/brain.json
python scripts/make_figures.py            # charts in assets/
pytest                                    # tables, maps and viewer agree
python -m http.server -d docs             # 3D viewer at localhost:8000
```

| Path | Contents |
|---|---|
| `notebooks/Brain_LLMs_V2.ipynb` | The full experiment: embeddings, regression, brain maps |
| `notebooks/nastase_embedding_gpt2.ipynb` | The encoding tutorial this work builds on, adapted to this data |
| `Results/` | Saved embeddings (`.pkl`) and score maps (`.nii.gz`) |
| `results_summary/` | Score tables |
| `data/` | Transcript, atlas and original results sheet |
| `docs/` | Interactive 3D viewer |

**Data notes.** The results sheet repeats OPT-125M's layer 10 row at layer 8; the tables here use the value from the saved layer 8 map. `JHU_MAMBA790_B4_L2.pkl` is a copy of the Mamba-130M layer 4 file, so it is not used.

## Credits

fMRI data: Nastase et al., [*The "Narratives" fMRI dataset*](https://doi.org/10.1038/s41597-021-01033-3), Scientific Data, 2021. The regression follows the encoding tutorial in `notebooks/` and the [Gallant Lab voxelwise tutorials](https://gallantlab.org/voxelwise_tutorials/). The 3D viewer uses [three.js](https://threejs.org) and the fsaverage5 surface from [nilearn](https://nilearn.github.io).
