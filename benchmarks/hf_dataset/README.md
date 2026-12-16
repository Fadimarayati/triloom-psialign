---
license: mit
task_categories:
- text-generation
tags:
- biology
- mrna
- rna
- rlvr
- dpo
- grpo
- triloom-bio
pretty_name: Triloom PsiAlign m1Psi RLVR Dataset
---

# Triloom PsiAlign m1Psi RLVR Dataset

Curated protein-to-mRNA co-design prompts and physics-verified preference pairs for
**Triloom PsiAlign** post-training under $N^1$-methylpseudouridine ($\text{m}^1\Psi$) thermodynamics.

## Splits

| Split | Rows | Parquet File | SHA-256 (prefix) |
| :--- | :---: | :--- | :--- |
| `train` | 6 | `data/train-00000-of-00001.parquet` | `61d4c05c892c` |
| `validation` | 2 | `data/validation-00000-of-00001.parquet` | `fe3045f872f1` |
| `test` | 4 | `data/test-00000-of-00001.parquet` | `1e562126b97c` |
| `dpo_preferences` | 94 | `data/dpo_preferences-00000-of-00001.parquet` | `5c2732647bd1` |

## Loading With HuggingFace `datasets`

```python
from datasets import load_dataset

ds = load_dataset("parquet", data_files={
    "train": "data/train-00000-of-00001.parquet",
    "validation": "data/validation-00000-of-00001.parquet",
    "test": "data/test-00000-of-00001.parquet",
})
```
