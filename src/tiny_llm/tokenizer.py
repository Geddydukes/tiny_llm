"""SentencePiece wrapper for TinyLLM."""
from __future__ import annotations

import sentencepiece as sp


class TinyTokenizer:
    """Thin wrapper that enforces TinyLLM special tokens."""

    def __init__(self, model_path: str) -> None:
        self.sp = sp.SentencePieceProcessor()
        if not self.sp.load(model_path):
            raise ValueError(f"Failed to load SentencePiece model from {model_path}")

        self.pad_token_id = self.sp.PieceToId("<pad>")
        self.bos_token_id = self.sp.PieceToId("<bos>")
        self.eos_token_id = self.sp.PieceToId("<eos>")
        self.unk_token_id = self.sp.unk_id()
        
        # Add token strings for convenience
        self.pad_token = "<pad>"
        self.bos_token = "<bos>"
        self.eos_token = "<eos>"
        self.unk_token = "<unk>"

    @property
    def vocab_size(self) -> int:
        return self.sp.get_piece_size()

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        """
        Encode text to token IDs.
        
        Args:
            text: Text to encode
            add_special_tokens: Whether to add BOS and EOS tokens
            
        Returns:
            List of token IDs
        """
        ids = self.sp.encode(text, out_type=int)
        if add_special_tokens:
            return [self.bos_token_id] + ids + [self.eos_token_id]
        return ids
    
    def encode_batch(self, texts: list[str], add_special_tokens: bool = True) -> list[list[int]]:
        """
        Encode multiple texts to token IDs.
        
        Args:
            texts: List of texts to encode
            add_special_tokens: Whether to add BOS and EOS tokens
            
        Returns:
            List of token ID lists
        """
        return [self.encode(text, add_special_tokens) for text in texts]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        """
        Decode token IDs to text.
        
        Args:
            ids: List of token IDs
            skip_special_tokens: Whether to remove special tokens from output
            
        Returns:
            Decoded text
        """
        if skip_special_tokens:
            # Filter out special tokens
            ids = [
                id for id in ids
                if id not in (self.pad_token_id, self.bos_token_id, self.eos_token_id)
            ]
        return self.sp.decode(ids)
    
    def decode_batch(self, id_lists: list[list[int]], skip_special_tokens: bool = True) -> list[str]:
        """
        Decode multiple token ID sequences to text.
        
        Args:
            id_lists: List of token ID lists
            skip_special_tokens: Whether to remove special tokens from output
            
        Returns:
            List of decoded texts
        """
        return [self.decode(ids, skip_special_tokens) for ids in id_lists]
    
    def __call__(self, text: str | list[str], add_special_tokens: bool = True) -> list[int] | list[list[int]]:
        """
        Encode text(s) to token IDs (HuggingFace-style API).
        
        Args:
            text: Single text or list of texts
            add_special_tokens: Whether to add BOS and EOS tokens
            
        Returns:
            Token IDs or list of token IDs
        """
        if isinstance(text, str):
            return self.encode(text, add_special_tokens)
        return self.encode_batch(text, add_special_tokens)
    
    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        """Convert tokens to IDs."""
        return [self.sp.PieceToId(token) for token in tokens]
    
    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        """Convert IDs to tokens."""
        return [self.sp.IdToPiece(id) for id in ids]
