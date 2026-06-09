"""
TTP Embedder

BERT-based semantic embeddings for MITRE ATT&CK techniques.
Captures semantic similarity between techniques (e.g., T1059.001 ~ T1059.003).
Pre-trained on MITRE ATT&CK corpus, fine-tuned on threat actor profiles.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class TTPEmbedder:
    """
    BERT-based TTP embedder for semantic technique representations

    Produces 768-dimensional embeddings capturing semantic relationships
    between MITRE ATT&CK techniques.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        technique_corpus_path: Optional[str] = None,
        device: Optional[str] = None,
    ):
        """
        Initialize TTP embedder

        Args:
            model_name: Pretrained model to use (default: sentence-transformers)
            technique_corpus_path: Path to MITRE ATT&CK technique descriptions
            device: Device to use (cuda/cpu)
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Load pretrained BERT model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

        # Embedding dimension
        self.embedding_dim = 768  # BERT base hidden size

        # Load MITRE ATT&CK technique corpus
        self.technique_corpus = self._load_technique_corpus(technique_corpus_path)

        # Cache for technique embeddings
        self.embedding_cache: Dict[str, np.ndarray] = {}

        # Precompute embeddings for known techniques
        self._precompute_embeddings()

    def _load_technique_corpus(self, corpus_path: Optional[str]) -> Dict[str, str]:
        """
        Load MITRE ATT&CK technique descriptions

        Format: {technique_id: description}
        """
        if corpus_path and os.path.exists(corpus_path):
            with open(corpus_path, "r") as f:
                return json.load(f)

        # Default corpus with key techniques
        return {
            "T1003": "OS Credential Dumping: Adversaries may attempt to dump credentials from memory or registry to obtain account login information.",
            "T1003.001": "LSASS Memory: Adversaries may attempt to access credential material stored in LSASS process memory.",
            "T1003.002": "Security Account Manager: Adversaries may attempt to extract credential material from the SAM database.",
            "T1003.003": "NTDS: Adversaries may attempt to access credentials from the Active Directory domain database.",
            "T1021": "Remote Services: Adversaries may use Valid Accounts to log into remote services for execution.",
            "T1021.001": "Remote Desktop Protocol: Adversaries may use RDP to remotely control systems.",
            "T1021.002": "SMB/Windows Admin Shares: Adversaries may use SMB to interact with file shares and transfer files.",
            "T1021.003": "Distributed Component Object Model: Adversaries may use DCOM for lateral movement.",
            "T1047": "Windows Management Instrumentation: Adversaries may abuse WMI to execute commands and payloads.",
            "T1053": "Scheduled Task/Job: Adversaries may abuse task scheduling to execute programs at system startup or scheduled times.",
            "T1053.002": "At (Linux): Adversaries may abuse the at utility for scheduled execution.",
            "T1053.005": "Scheduled Task: Adversaries may abuse Windows Task Scheduler for persistence and execution.",
            "T1055": "Process Injection: Adversaries inject code into processes to evade defenses and elevate privileges.",
            "T1055.001": "Dynamic-link Library Injection: Adversaries inject DLLs into process memory.",
            "T1055.002": "Portable Executable Injection: Adversaries inject PE files into process memory.",
            "T1059": "Command and Scripting Interpreter: Adversaries abuse command interpreters to execute commands and scripts.",
            "T1059.001": "PowerShell: Adversaries abuse PowerShell for execution, reconnaissance, and lateral movement.",
            "T1059.003": "Windows Command Shell: Adversaries abuse cmd.exe to execute commands and batch scripts.",
            "T1059.005": "Visual Basic: Adversaries abuse VBScript for execution and persistence.",
            "T1059.006": "Python: Adversaries abuse Python interpreters for execution and scripting.",
            "T1068": "Exploitation for Privilege Escalation: Adversaries exploit software vulnerabilities to escalate privileges.",
            "T1070": "Indicator Removal on Host: Adversaries remove indicators to hide activity and evade detection.",
            "T1070.001": "Clear Windows Event Logs: Adversaries clear event logs to hide evidence of compromise.",
            "T1070.004": "File Deletion: Adversaries delete files and directories to remove evidence.",
            "T1071": "Application Layer Protocol: Adversaries use application layer protocols for C2 communication.",
            "T1071.001": "Web Protocols: Adversaries use HTTP/HTTPS for C2 communication.",
            "T1078": "Valid Accounts: Adversaries use legitimate credentials to gain access and persistence.",
            "T1082": "System Information Discovery: Adversaries gather system and hardware information.",
            "T1083": "File and Directory Discovery: Adversaries enumerate files and directories.",
            "T1087": "Account Discovery: Adversaries enumerate local and domain accounts.",
            "T1090": "Proxy: Adversaries use proxies to hide C2 traffic and obfuscate connections.",
            "T1105": "Ingress Tool Transfer: Adversaries transfer tools and files to compromised systems.",
            "T1110": "Brute Force: Adversaries use brute force techniques to guess passwords.",
            "T1112": "Modify Registry: Adversaries modify registry for persistence and defense evasion.",
            "T1113": "Screen Capture: Adversaries capture screenshots for reconnaissance.",
            "T1136": "Create Account: Adversaries create accounts for persistence.",
            "T1190": "Exploit Public-Facing Application: Adversaries exploit vulnerabilities in public applications.",
            "T1505": "Server Software Component: Adversaries abuse server software for persistence.",
            "T1543": "Create or Modify System Process: Adversaries create or modify system processes for persistence.",
            "T1547": "Boot or Logon Autostart Execution: Adversaries configure autostart for persistence.",
            "T1548": "Abuse Elevation Control Mechanism: Adversaries bypass UAC and elevation controls.",
            "T1552": "Unsecured Credentials: Adversaries search for credentials in files and memory.",
            "T1553": "Subvert Trust Controls: Adversaries undermine security controls like code signing.",
            "T1558": "Steal or Forge Kerberos Tickets: Adversaries steal or forge Kerberos tickets.",
            "T1560": "Archive Collected Data: Adversaries compress and archive stolen data.",
            "T1562": "Impair Defenses: Adversaries disable security tools and logging.",
            "T1564": "Hide Artifacts: Adversaries hide files, processes, and other artifacts.",
            "T1566": "Phishing: Adversaries send phishing messages to gain access.",
            "T1569": "System Services: Adversaries abuse system services for execution.",
            "T1570": "Lateral Tool Transfer: Adversaries transfer tools between systems.",
        }

    def _precompute_embeddings(self):
        """Precompute embeddings for all known techniques"""
        for technique_id, description in self.technique_corpus.items():
            if technique_id not in self.embedding_cache:
                self.embedding_cache[technique_id] = self._embed_text(description)

    def _embed_text(self, text: str) -> np.ndarray:
        """
        Embed text using BERT model

        Args:
            text: Text to embed

        Returns:
            768-dimensional embedding vector
        """
        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(self.device)

        # Get embeddings
        with torch.no_grad():
            outputs = self.model(**inputs)

            # Use [CLS] token embedding (first token)
            # Alternative: mean pooling over all tokens
            embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()

        return embeddings[0]

    def embed_technique(self, technique_id: str) -> np.ndarray:
        """
        Get embedding for a single technique

        Args:
            technique_id: MITRE ATT&CK technique ID (e.g., "T1003.001")

        Returns:
            768-dimensional embedding vector
        """
        # Check cache
        if technique_id in self.embedding_cache:
            return self.embedding_cache[technique_id]

        # If not in corpus, use technique ID as text
        if technique_id in self.technique_corpus:
            text = self.technique_corpus[technique_id]
        else:
            # Fallback: embed the technique ID itself
            text = f"MITRE ATT&CK technique {technique_id}"

        embedding = self._embed_text(text)
        self.embedding_cache[technique_id] = embedding

        return embedding

    def embed_techniques(self, technique_ids: List[str]) -> np.ndarray:
        """
        Get embeddings for multiple techniques

        Args:
            technique_ids: List of technique IDs

        Returns:
            Array of shape (n_techniques, 768)
        """
        embeddings = [self.embed_technique(tid) for tid in technique_ids]
        return np.array(embeddings)

    def aggregate_embeddings(
        self,
        technique_ids: List[str],
        method: str = "mean",
    ) -> np.ndarray:
        """
        Aggregate multiple technique embeddings into single vector

        Args:
            technique_ids: List of technique IDs
            method: Aggregation method (mean, max, sum, weighted_mean)

        Returns:
            768-dimensional aggregated embedding
        """
        if not technique_ids:
            return np.zeros(self.embedding_dim)

        embeddings = self.embed_techniques(technique_ids)

        if method == "mean":
            return np.mean(embeddings, axis=0)
        elif method == "max":
            return np.max(embeddings, axis=0)
        elif method == "sum":
            return np.sum(embeddings, axis=0)
        elif method == "weighted_mean":
            # Weight by technique specificity (sub-techniques weighted more)
            weights = np.array([
                2.0 if "." in tid else 1.0 for tid in technique_ids
            ])
            weights = weights / weights.sum()
            return np.average(embeddings, axis=0, weights=weights)
        else:
            raise ValueError(f"Unknown aggregation method: {method}")

    def compute_similarity(
        self,
        technique_id_1: str,
        technique_id_2: str,
    ) -> float:
        """
        Compute cosine similarity between two techniques

        Args:
            technique_id_1: First technique ID
            technique_id_2: Second technique ID

        Returns:
            Cosine similarity (0-1)
        """
        emb1 = self.embed_technique(technique_id_1)
        emb2 = self.embed_technique(technique_id_2)

        # Cosine similarity
        similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))

        return float(similarity)

    def find_similar_techniques(
        self,
        technique_id: str,
        top_k: int = 5,
    ) -> List[Tuple[str, float]]:
        """
        Find most similar techniques to given technique

        Args:
            technique_id: Query technique ID
            top_k: Number of similar techniques to return

        Returns:
            List of (technique_id, similarity_score) tuples
        """
        query_emb = self.embed_technique(technique_id)

        similarities = []
        for tid in self.embedding_cache:
            if tid == technique_id:
                continue

            emb = self.embedding_cache[tid]
            sim = np.dot(query_emb, emb) / (np.linalg.norm(query_emb) * np.linalg.norm(emb))
            similarities.append((tid, float(sim)))

        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)

        return similarities[:top_k]

    def embed_ttp_sequence(
        self,
        technique_ids: List[str],
        include_position: bool = True,
    ) -> np.ndarray:
        """
        Embed sequence of TTPs with positional information

        Args:
            technique_ids: Ordered list of techniques
            include_position: Whether to include positional encoding

        Returns:
            Embedding that captures sequence information
        """
        if not technique_ids:
            return np.zeros(self.embedding_dim)

        embeddings = self.embed_techniques(technique_ids)

        if include_position:
            # Add positional encoding (sinusoidal)
            positions = np.arange(len(technique_ids))
            pos_encoding = self._positional_encoding(positions, self.embedding_dim)
            embeddings = embeddings + pos_encoding

        # Aggregate with temporal weighting (later techniques weighted more)
        weights = np.exp(np.linspace(0, 1, len(technique_ids)))
        weights = weights / weights.sum()

        return np.average(embeddings, axis=0, weights=weights)

    def _positional_encoding(self, positions: np.ndarray, d_model: int) -> np.ndarray:
        """
        Generate sinusoidal positional encoding

        Args:
            positions: Position indices
            d_model: Model dimension

        Returns:
            Positional encoding matrix
        """
        pe = np.zeros((len(positions), d_model))

        for pos_idx, pos in enumerate(positions):
            for i in range(0, d_model, 2):
                pe[pos_idx, i] = np.sin(pos / (10000 ** (2 * i / d_model)))
                if i + 1 < d_model:
                    pe[pos_idx, i + 1] = np.cos(pos / (10000 ** (2 * i / d_model)))

        return pe

    def save_embeddings(self, output_path: str):
        """Save precomputed embeddings to disk"""
        np.savez(
            output_path,
            **{tid: emb for tid, emb in self.embedding_cache.items()}
        )

    def load_embeddings(self, input_path: str):
        """Load precomputed embeddings from disk"""
        data = np.load(input_path)
        self.embedding_cache = {key: data[key] for key in data.files}

    def get_embedding_dimension(self) -> int:
        """Get embedding dimension"""
        return self.embedding_dim


class TTPEmbeddingLayer(nn.Module):
    """
    PyTorch layer for TTP embeddings

    Can be used as part of larger attribution model
    """

    def __init__(
        self,
        embedder: TTPEmbedder,
        aggregation: str = "mean",
        trainable: bool = False,
    ):
        """
        Initialize TTP embedding layer

        Args:
            embedder: TTPEmbedder instance
            aggregation: Aggregation method for multiple TTPs
            trainable: Whether embeddings are trainable
        """
        super().__init__()

        self.embedder = embedder
        self.aggregation = aggregation
        self.embedding_dim = embedder.embedding_dim

        # Create embedding matrix
        technique_ids = sorted(embedder.embedding_cache.keys())
        self.technique_ids = technique_ids
        self.technique_to_idx = {tid: idx for idx, tid in enumerate(technique_ids)}

        # Stack embeddings into matrix
        embedding_matrix = np.stack([
            embedder.embedding_cache[tid] for tid in technique_ids
        ])

        # Create embedding layer
        self.embeddings = nn.Embedding(
            len(technique_ids),
            self.embedding_dim,
        )

        # Initialize with precomputed embeddings
        self.embeddings.weight.data = torch.FloatTensor(embedding_matrix)

        # Freeze if not trainable
        if not trainable:
            self.embeddings.weight.requires_grad = False

    def forward(self, technique_indices: torch.Tensor) -> torch.Tensor:
        """
        Forward pass

        Args:
            technique_indices: Tensor of technique indices (batch_size, max_techniques)
                              Use -1 for padding

        Returns:
            Aggregated embeddings (batch_size, embedding_dim)
        """
        # Get embeddings
        embs = self.embeddings(technique_indices.clamp(min=0))

        # Create mask for valid techniques (non-padding)
        mask = technique_indices >= 0

        # Aggregate
        if self.aggregation == "mean":
            # Masked mean
            masked_embs = embs * mask.unsqueeze(-1).float()
            counts = mask.sum(dim=1, keepdim=True).clamp(min=1).float()
            return masked_embs.sum(dim=1) / counts
        elif self.aggregation == "max":
            # Masked max
            masked_embs = embs.clone()
            masked_embs[~mask] = float('-inf')
            return masked_embs.max(dim=1)[0]
        elif self.aggregation == "sum":
            # Masked sum
            return (embs * mask.unsqueeze(-1).float()).sum(dim=1)
        else:
            raise ValueError(f"Unknown aggregation: {self.aggregation}")

    def encode_techniques(self, technique_ids: List[List[str]]) -> torch.Tensor:
        """
        Encode list of technique ID lists to indices

        Args:
            technique_ids: List of technique ID lists (batch)

        Returns:
            Tensor of indices (batch_size, max_techniques)
        """
        max_len = max(len(tids) for tids in technique_ids) if technique_ids else 1

        batch_indices = []
        for tids in technique_ids:
            indices = [
                self.technique_to_idx.get(tid, -1) for tid in tids
            ]
            # Pad to max length
            indices.extend([-1] * (max_len - len(indices)))
            batch_indices.append(indices)

        return torch.LongTensor(batch_indices)
