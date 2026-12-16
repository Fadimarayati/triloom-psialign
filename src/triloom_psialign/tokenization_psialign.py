"""Codon-conditioned RNA vocabulary, genetic-code tables, and synonymous logit masking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence

import torch

BASES = ("A", "C", "G", "U")
ALL_CODONS: tuple[str, ...] = tuple(a + b + c for a in BASES for b in BASES for c in BASES)

CODON_TO_AA: Dict[str, str] = {
    "UUU": "F", "UUC": "F", "UUA": "L", "UUG": "L",
    "UCU": "S", "UCC": "S", "UCA": "S", "UCG": "S",
    "UAU": "Y", "UAC": "Y", "UAA": "*", "UAG": "*",
    "UGU": "C", "UGC": "C", "UGA": "*", "UGG": "W",
    "CUU": "L", "CUC": "L", "CUA": "L", "CUG": "L",
    "CCU": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "CAU": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "CGU": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AUU": "I", "AUC": "I", "AUA": "I", "AUG": "M",
    "ACU": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "AAU": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "AGU": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GUU": "V", "GUC": "V", "GUA": "V", "GUG": "V",
    "GCU": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "GAU": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "GGU": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

AMINO_ACIDS: tuple[str, ...] = tuple(sorted(set(CODON_TO_AA.values()) - {"*"}))

AA_TO_CODONS: Dict[str, tuple[str, ...]] = {
    aa: tuple(c for c in ALL_CODONS if CODON_TO_AA[c] == aa)
    for aa in (*AMINO_ACIDS, "*")
}

# Human (Homo sapiens, Kazusa taxon 9606) relative codon frequencies per 1,000 codons
HUMAN_CODON_FREQ: Dict[str, float] = {
    "UUU": 17.6, "UUC": 20.3, "UUA": 7.7, "UUG": 12.9,
    "UCU": 15.2, "UCC": 17.7, "UCA": 12.2, "UCG": 4.4,
    "UAU": 12.2, "UAC": 15.3, "UAA": 1.0, "UAG": 0.8,
    "UGU": 10.6, "UGC": 12.6, "UGA": 1.6, "UGG": 13.2,
    "CUU": 13.2, "CUC": 19.6, "CUA": 7.2, "CUG": 39.6,
    "CCU": 17.5, "CCC": 19.8, "CCA": 16.9, "CCG": 6.9,
    "CAU": 10.9, "CAC": 15.1, "CAA": 12.3, "CAG": 34.2,
    "CGU": 4.5, "CGC": 10.4, "CGA": 6.2, "CGG": 11.4,
    "AUU": 16.0, "AUC": 20.8, "AUA": 7.5, "AUG": 22.0,
    "ACU": 13.1, "ACC": 18.9, "ACA": 15.1, "ACG": 6.1,
    "AAU": 17.0, "AAC": 19.1, "AAA": 24.4, "AAG": 31.9,
    "AGU": 12.1, "AGC": 19.5, "AGA": 12.2, "AGG": 12.0,
    "GUU": 11.0, "GUC": 14.5, "GUA": 7.1, "GUG": 28.1,
    "GCU": 18.4, "GCC": 27.7, "GCA": 15.8, "GCG": 7.4,
    "GAU": 21.8, "GAC": 25.1, "GAA": 29.0, "GAG": 39.6,
    "GGU": 10.8, "GGC": 22.2, "GGA": 16.5, "GGG": 16.5,
}

# Relative adaptiveness w_c = f(c) / max_{c' in syn(aa)} f(c')
HUMAN_CAI_WEIGHTS: Dict[str, float] = {}
for _aa, _codons in AA_TO_CODONS.items():
    _max_f = max(HUMAN_CODON_FREQ[c] for c in _codons)
    for _c in _codons:
        HUMAN_CAI_WEIGHTS[_c] = HUMAN_CODON_FREQ[_c] / _max_f


def translate_rna(rna_cds: str) -> str:
    """Translate an RNA coding sequence (A/C/G/U) using the standard genetic code."""
    seq = rna_cds.upper().replace("T", "U")
    if len(seq) % 3 != 0:
        raise ValueError(f"CDS length {len(seq)} is not a multiple of 3")
    return "".join(CODON_TO_AA[seq[i : i + 3]] for i in range(0, len(seq), 3))


class PsiAlignTokenizer:
    """Deterministic codon-conditioned vocabulary for protein-to-mRNA generation.

    Sequence format for a protein of length ``L``:
        ``[<bos>, <aa:p_0>, <aa:p_1>, ..., <aa:p_{L-1}>, <sep>, <c_0>, <c_1>, ..., <c_{L-1}>, <eos>]``

    This prefix-LM / causal-LM layout lets every codon token ``c_t`` attend
    bidirectionally across the full amino-acid prompt (via causal attention over
    the prompt prefix) and autoregressively over all previously chosen codons
    ``c_0..c_{t-1}``, while a deterministic synonymous mask enforces
    ``translate(c_t) == p_t`` at every step.
    """

    SPECIAL_TOKENS: tuple[str, ...] = ("<pad>", "<bos>", "<eos>", "<sep>", "<unk>", "<mask>")

    def __init__(self) -> None:
        aa_tokens = tuple(f"<aa:{aa}>" for aa in (*AMINO_ACIDS, "*"))
        codon_tokens = tuple(f"<c:{c}>" for c in ALL_CODONS)
        self.tokens: tuple[str, ...] = self.SPECIAL_TOKENS + aa_tokens + codon_tokens
        self.token_to_id: Dict[str, int] = {tok: idx for idx, tok in enumerate(self.tokens)}
        self.id_to_token: Dict[int, str] = {idx: tok for idx, tok in enumerate(self.tokens)}

        self.pad_token_id = self.token_to_id["<pad>"]
        self.bos_token_id = self.token_to_id["<bos>"]
        self.eos_token_id = self.token_to_id["<eos>"]
        self.sep_token_id = self.token_to_id["<sep>"]
        self.unk_token_id = self.token_to_id["<unk>"]
        self.mask_token_id = self.token_to_id["<mask>"]

        self.aa_to_codon_ids: Dict[str, List[int]] = {
            aa: [self.token_to_id[f"<c:{c}>"] for c in codons]
            for aa, codons in AA_TO_CODONS.items()
        }
        self.codon_id_to_str: Dict[int, str] = {
            self.token_to_id[f"<c:{c}>"]: c for c in ALL_CODONS
        }

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    def encode_prompt(self, protein: str) -> List[int]:
        prot = protein.strip().upper()
        ids = [self.bos_token_id]
        for aa in prot:
            tok = f"<aa:{aa}>"
            if tok not in self.token_to_id:
                raise ValueError(f"Unsupported amino acid '{aa}' in protein sequence")
            ids.append(self.token_to_id[tok])
        ids.append(self.sep_token_id)
        return ids

    def encode_pair(self, protein: str, rna_cds: str) -> List[int]:
        prot = protein.strip().upper()
        cds = rna_cds.strip().upper().replace("T", "U")
        if len(cds) != 3 * len(prot):
            raise ValueError(f"CDS length {len(cds)} does not match 3 * len(protein)={3 * len(prot)}")
        ids = self.encode_prompt(prot)
        for i in range(len(prot)):
            codon = cds[3 * i : 3 * i + 3]
            if CODON_TO_AA[codon] != prot[i]:
                raise ValueError(f"Codon {codon} at position {i} does not encode {prot[i]}")
            ids.append(self.token_to_id[f"<c:{codon}>"])
        ids.append(self.eos_token_id)
        return ids

    def decode_cds(self, codon_token_ids: Sequence[int]) -> str:
        codons: List[str] = []
        for tid in codon_token_ids:
            tid_int = int(tid)
            if tid_int == self.eos_token_id:
                break
            if tid_int in self.codon_id_to_str:
                codons.append(self.codon_id_to_str[tid_int])
        return "".join(codons)

    def build_synonymous_mask(
        self,
        protein: str,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        """Return boolean mask of shape ``(len(protein), vocab_size)`` where True = valid codon."""
        prot = protein.strip().upper()
        mask = torch.zeros((len(prot), self.vocab_size), dtype=torch.bool, device=device)
        for idx, aa in enumerate(prot):
            mask[idx, self.aa_to_codon_ids[aa]] = True
        return mask

    def save_pretrained(self, save_directory: str | Path) -> Path:
        out = Path(save_directory)
        out.mkdir(parents=True, exist_ok=True)
        payload = {
            "tokenizer_class": "PsiAlignTokenizer",
            "vocab_size": self.vocab_size,
            "tokens": list(self.tokens),
        }
        (out / "psialign_tokenizer.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out / "psialign_tokenizer.json"

    @classmethod
    def from_pretrained(cls, save_directory: str | Path) -> "PsiAlignTokenizer":
        path = Path(save_directory) / "psialign_tokenizer.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            tok = cls()
            if list(tok.tokens) != data.get("tokens"):
                raise ValueError("Tokenizer vocabulary mismatch")
            return tok
        return cls()
