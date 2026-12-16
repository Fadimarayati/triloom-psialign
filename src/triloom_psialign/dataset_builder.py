"""Curated therapeutic & reporter mRNA prompts + HuggingFace Datasets Parquet builder."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

from datasets import Dataset, DatasetDict

# Canonical human alpha-globin (HBA1) 5' UTR & beta-globin (HBB) 3' UTR flanks
HBA1_UTR5 = "AGGACUCUUCUGGUCCCCACAGACUCAGAGAGAACCCACC"
HBB_UTR3 = "GCUCGCUUUCUUGCUGUCCAAUUUCUAUUAAAGGUUCC"

# Alternative compact Kozak-rich 5' UTR for cross-UTR generalization tests
TEV_LIKE_UTR5 = "AGGAAAUUAACUCUACUUUUAACAAUUUCCAAAACCCACC"


@dataclass(frozen=True)
class TranscriptPrompt:
    """Single protein-to-mRNA co-design prompt with flanking UTR context."""

    prompt_id: str
    split: str
    target_name: str
    uniprot_ref: str
    utr5: str
    utr3: str
    protein: str


# Curated benign human therapeutic leaders & canonical reporter N-terminal domains
# (30-42 aa windows spanning the critical 5' UTR-Kozak-CDS translation-initiation zone)
CURATED_PROMPTS: tuple[TranscriptPrompt, ...] = (
    # --- Train split (6 targets) ---
    TranscriptPrompt(
        prompt_id="train_epo_hba1",
        split="train",
        target_name="Human Erythropoietin (EPO) N-terminal leader",
        uniprot_ref="P01588",
        utr5=HBA1_UTR5,
        utr3=HBB_UTR3,
        protein="MGVHECPAWLWLLLSLLSLPLGLPVLGAPPRLICDSR",
    ),
    TranscriptPrompt(
        prompt_id="train_gfp_hba1",
        split="train",
        target_name="Aequorea victoria GFP N-terminal domain",
        uniprot_ref="P42212",
        utr5=HBA1_UTR5,
        utr3=HBB_UTR3,
        protein="MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDA",
    ),
    TranscriptPrompt(
        prompt_id="train_fluc_hba1",
        split="train",
        target_name="Photinus pyralis Firefly Luciferase N-terminal domain",
        uniprot_ref="P08659",
        utr5=HBA1_UTR5,
        utr3=HBB_UTR3,
        protein="MEDAKNIKKGPAPFYPLEDGTAGEQLHKAMKRYALVP",
    ),
    TranscriptPrompt(
        prompt_id="train_ins_hba1",
        split="train",
        target_name="Human Preproinsulin signal & B-chain leader",
        uniprot_ref="P01308",
        utr5=HBA1_UTR5,
        utr3=HBB_UTR3,
        protein="MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVE",
    ),
    TranscriptPrompt(
        prompt_id="train_vegfa_hba1",
        split="train",
        target_name="Human VEGF-A signal peptide & N-terminus",
        uniprot_ref="P15692",
        utr5=HBA1_UTR5,
        utr3=HBB_UTR3,
        protein="MNFLLSWVHWSLALLLYLHHAKWSQAAPMAEGGGQNH",
    ),
    TranscriptPrompt(
        prompt_id="train_alb_hba1",
        split="train",
        target_name="Human Serum Albumin prepropeptide leader",
        uniprot_ref="P02768",
        utr5=HBA1_UTR5,
        utr3=HBB_UTR3,
        protein="MKWVTFISLLFLFSSAYSRGVFRRDAHKSEVAHRFKD",
    ),
    # --- Validation split (2 targets) ---
    TranscriptPrompt(
        prompt_id="val_ifna2_hba1",
        split="validation",
        target_name="Human Interferon alpha-2 signal & N-terminus",
        uniprot_ref="P01563",
        utr5=HBA1_UTR5,
        utr3=HBB_UTR3,
        protein="MALTFALLVALLVLSCKSSCSVGCDLPQTHSLGSRRT",
    ),
    TranscriptPrompt(
        prompt_id="val_nluc_hba1",
        split="validation",
        target_name="NanoLuc Reporter N-terminal domain",
        uniprot_ref="NanoLuc",
        utr5=HBA1_UTR5,
        utr3=HBB_UTR3,
        protein="MVFTLEDFVGDWRQTAGYNLDQVLEQGGVSSLFQNLG",
    ),
    # --- Held-out Test split (4 targets, including cross-UTR generalization) ---
    TranscriptPrompt(
        prompt_id="test_epo_extended",
        split="test",
        target_name="Human EPO extended N-terminal coding domain",
        uniprot_ref="P01588",
        utr5=HBA1_UTR5,
        utr3=HBB_UTR3,
        protein="MGVHECPAWLWLLLSLLSLPLGLPVLGAPPRLICDSRVLERYL",
    ),
    TranscriptPrompt(
        prompt_id="test_tf_hba1",
        split="test",
        target_name="Human Serotransferrin signal & N-lobe start",
        uniprot_ref="P02787",
        utr5=HBA1_UTR5,
        utr3=HBB_UTR3,
        protein="MRLAVGALLVCAVLGLCLAVPDKTVRWCAVSEHEATK",
    ),
    TranscriptPrompt(
        prompt_id="test_fgf21_hba1",
        split="test",
        target_name="Human FGF21 therapeutic leader",
        uniprot_ref="Q9NSA1",
        utr5=HBA1_UTR5,
        utr3=HBB_UTR3,
        protein="MDSDETGFEHSGLWVSVLAGLLLGACQAHPIPDSSPL",
    ),
    TranscriptPrompt(
        prompt_id="test_gfp_alt_utr",
        split="test",
        target_name="GFP N-terminus under alternative 5' UTR",
        uniprot_ref="P42212",
        utr5=TEV_LIKE_UTR5,
        utr3=HBB_UTR3,
        protein="MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDA",
    ),
)


def get_prompts(split: str | None = None) -> List[TranscriptPrompt]:
    if split is None:
        return list(CURATED_PROMPTS)
    return [p for p in CURATED_PROMPTS if p.split == split]


def build_prompt_dataset_dict() -> DatasetDict:
    """Create a HuggingFace ``datasets.DatasetDict`` with train/validation/test splits."""
    splits: Dict[str, Dataset] = {}
    for split_name in ("train", "validation", "test"):
        rows = [asdict(p) for p in get_prompts(split_name)]
        splits[split_name] = Dataset.from_list(rows)
    return DatasetDict(splits)


def save_parquet_dataset(
    dataset_dict: DatasetDict,
    out_dir: str | Path,
    dataset_name: str = "Triloom PsiAlign m1Psi RLVR Dataset",
) -> Dict[str, str]:
    """Export each split as Parquet with SHA-256 checksums and a HuggingFace Dataset Card."""
    out = Path(out_dir)
    data_dir = out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    checksums: Dict[str, str] = {}
    split_rows: Dict[str, int] = {}
    for split_name, ds in dataset_dict.items():
        pq_path = data_dir / f"{split_name}-00000-of-00001.parquet"
        ds.to_parquet(str(pq_path))
        digest = hashlib.sha256(pq_path.read_bytes()).hexdigest()
        checksums[pq_path.name] = digest
        split_rows[split_name] = len(ds)

    manifest = {
        "dataset_name": dataset_name,
        "format": "parquet",
        "splits": split_rows,
        "sha256": checksums,
    }
    (out / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # HuggingFace Hub-compatible Dataset Card with YAML metadata
    card = f"""---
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
pretty_name: {dataset_name}
---

# {dataset_name}

Curated protein-to-mRNA co-design prompts and physics-verified preference pairs for
**Triloom PsiAlign** post-training under $N^1$-methylpseudouridine ($\\text{{m}}^1\\Psi$) thermodynamics.

## Splits

| Split | Rows | Parquet File | SHA-256 (prefix) |
| :--- | :---: | :--- | :--- |
"""
    for split_name, count in split_rows.items():
        fname = f"{split_name}-00000-of-00001.parquet"
        card += f"| `{split_name}` | {count} | `data/{fname}` | `{checksums[fname][:12]}` |\n"

    card += """
## Loading With HuggingFace `datasets`

```python
from datasets import load_dataset

ds = load_dataset("parquet", data_files={
    "train": "data/train-00000-of-00001.parquet",
    "validation": "data/validation-00000-of-00001.parquet",
    "test": "data/test-00000-of-00001.parquet",
})
```
"""
    (out / "README.md").write_text(card, encoding="utf-8")
    return checksums
