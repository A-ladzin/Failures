import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoTokenizer, AutoModel
from huggingface_hub import hf_hub_download



class BGEM3Fusion(nn.Module):
    """
    BGE-M3 + sparse branch + fusion.

    Input:
        list[str]

    Output:
        fused embedding: [B, hidden_size]

    Architecture:

        BGE-M3
           |
           +------------------> dense [B, 1024]
           |
           +--> sparse_linear --> token weights [B, L]
                                  |
                                  v
                           weighted hidden pooling
                                  |
                                  v
                            sparse_repr [B, 1024]
                                  |
                                  v
                           sparse_projection
                                  |
                                  v
                             [B, proj_dim]
                                  |
                    concat <------+------> dense
                                  |
                                  v
                            fusion MLP
                                  |
                                  v
                           fused [B, 1024]
    """

    def __init__(
        self,
        model,
        tokenizer,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
        sparse_proj_dim: int = 512,
        fusion_hidden_dim: int = 1024,
        output_dim = 1024,
        normalize_output: bool = True,
        sparse_path = 'sparse_linear.pt',
        dropout = 0.2,
        token_dropout = 0.25
    ):
        super().__init__()

        self.device = torch.device(device)
        self.normalize_output = normalize_output

        # ---------------------------------------------------------
        # Tokenizer
        # ---------------------------------------------------------

        self.tokenizer = tokenizer

        # ---------------------------------------------------------
        # BGE-M3 encoder
        # ---------------------------------------------------------

        self.encoder = model

        self.encoder.to(self.device)
        self.encoder.eval()

        self.hidden_size = self.encoder.config.hidden_size
        self.output_dim = output_dim
        self.vocab_size = self.encoder.config.vocab_size

        # ---------------------------------------------------------
        # Sparse linear head
        #
        # [hidden_size] -> [1]
        # ---------------------------------------------------------

        sparse_state = torch.load(
            sparse_path,
            map_location="cpu",
            weights_only=True,
        )

        self.sparse_linear = nn.Linear(
            self.hidden_size,
            1,
            bias=True,
        )

        self.sparse_linear.load_state_dict(
            sparse_state
        )

        self.sparse_linear.to(
            device=self.device,
            dtype=dtype,
        )

        self.sparse_linear.eval()

        # ---------------------------------------------------------
        # Sparse -> compact representation
        #
        # sparse_repr is still hidden_size dimensional first,
        # then projected to sparse_proj_dim.
        # ---------------------------------------------------------

        self.sparse_projection = nn.Sequential(
            nn.Linear(
                self.hidden_size,
                sparse_proj_dim,
            ),
            nn.GELU(),
            nn.LayerNorm(sparse_proj_dim),
        ).to(self.device)



        # ---------------------------------------------------------
        # Dense + sparse -> final dense embedding
        #
        # Input:
        #   dense          = [B, 1024]
        #   sparse_proj    = [B, sparse_proj_dim]
        #
        # Output:
        #   [B, 1024]
        # ---------------------------------------------------------

        fusion_input_dim = self.hidden_size + sparse_proj_dim
        self.dropout = nn.Dropout(dropout)
        self.token_dropout = token_dropout

        self.fusion = nn.Sequential(
            nn.Linear(
                self.hidden_size + sparse_proj_dim,
                fusion_hidden_dim,
            ),
            nn.GELU(),
            nn.LayerNorm(fusion_hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(
                fusion_hidden_dim,
                self.output_dim,
            ),
        ).to(self.device)


        self.shortcut = nn.Linear(self.hidden_size,self.output_dim)




        # ---------------------------------------------------------
        # Special tokens
        # ---------------------------------------------------------

        special_ids = set()

        for name in (
            "cls_token",
            "eos_token",
            "pad_token",
            "unk_token",
        ):
            token = getattr(
                self.tokenizer,
                name,
                None,
            )

            if token is not None:
                token_id = self.tokenizer.convert_tokens_to_ids(
                    token
                )

                if token_id is not None:
                    special_ids.add(int(token_id))

        self.register_buffer(
            "_special_token_ids",
            torch.tensor(
                sorted(special_ids),
                dtype=torch.long,
            ),
            persistent=False,
        )

    def _get_special_mask(
        self,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        Returns:
            [B, L] bool

        True = special token
        """

        if self._special_token_ids.numel() == 0:
            return torch.zeros_like(
                input_ids,
                dtype=torch.bool,
            )

        ids = input_ids.unsqueeze(-1)

        special = (
            ids == self._special_token_ids.view(
                1, 1, -1
            )
        )

        return special.any(dim=-1)

    def _build_sparse_representation(
        self,
        hidden: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:

            sparse_repr:
                [B, hidden_size]

            token_weights:
                [B, L]
        """

        # ---------------------------------------------------------
        # BGE-M3 sparse weights
        # ---------------------------------------------------------

        token_weights = self.sparse_linear(
            hidden.half()
        ).squeeze(-1)

        token_weights = F.relu(
            token_weights
        )

        # Padding
        token_weights = token_weights * attention_mask

        # Remove CLS/EOS/etc. from lexical representation
        special_mask = self._get_special_mask(
            input_ids
        )

        token_weights = token_weights.masked_fill(
            special_mask,
            0.0,
        )

        
        if self.training:
            drop = torch.rand_like(token_weights) > self.token_dropout
            token_weights = token_weights*drop.to(token_weights.dtype)


        # ---------------------------------------------------------
        # Weighted pooling of contextual token representations
        #
        # sparse weights tell us which tokens are important.
        #
        # This avoids constructing a [B, vocab_size] tensor.
        # ---------------------------------------------------------

        weighted_hidden = (
            hidden
            * token_weights.unsqueeze(-1)
        )

        denominator = token_weights.sum(
            dim=1,
            keepdim=True,
        )

        sparse_repr = (
            weighted_hidden.sum(dim=1)
            / denominator.clamp_min(1e-6)
        )

        # ---------------------------------------------------------
        # Fallback if all sparse weights are zero
        # ---------------------------------------------------------

        zero_mask = (
            denominator.squeeze(-1) <= 1e-6
        )




        if zero_mask.any():
            normal_mask = (
                attention_mask.bool()
                & ~special_mask
            )

            normal_hidden = (
                hidden
                * normal_mask.unsqueeze(-1)
            )

            normal_denominator = (
                normal_mask.sum(
                    dim=1,
                    keepdim=True,
                )
                .clamp_min(1)
            )

            normal_repr = (
                normal_hidden.sum(dim=1)
                / normal_denominator
            )

            sparse_repr = torch.where(
                zero_mask.unsqueeze(-1),
                normal_repr,
                sparse_repr,
            )

        return sparse_repr, token_weights

    def forward(
        self,
        input_ids,
        max_length: int = 8192,
        return_components: bool = False,
        preloaded = None
    ):
        """
        Parameters
        ----------
        texts:
            str or list[str]

        max_length:
            BGE-M3 supports up to 8192 tokens.

        return_components:
            If True, additionally return dense/sparse branches.

        Returns
        -------
        fused:
            [B, 1024]

        or, when return_components=True:

        {
            "fused": [B, 1024],
            "dense": [B, 1024],
            "sparse_repr": [B, 1024],
            "sparse_projected": [B, sparse_proj_dim],
            "token_weights": [B, L],
        }
        """
        # ---------------------------------------------------------
        # Encoder
        # ---------------------------------------------------------
        attention_mask = input_ids != self.tokenizer.pad_token_id

        if preloaded is not None:
            dense = preloaded["dense"].float()
            sparse_repr = preloaded["sparse"].float()
        else:
            with torch.no_grad():
                outputs = self.encoder(
                    input_ids,
                    return_dict=True,
                )

                hidden = outputs.last_hidden_state

                # -----------------------------------------------------
                # Dense BGE-M3 embedding
                #
                # Official default pooling = CLS
                # -----------------------------------------------------

                dense = hidden[:, 0]

                # Normalize before fusion
                dense = F.normalize(
                    dense.float(),
                    p=2,
                    dim=-1,
                )

            # ---------------------------------------------------------
            # Sparse branch
        # ---------------------------------------------------------
        
            sparse_repr,_ = (
                self._build_sparse_representation(
                    hidden,
                    input_ids,
                    attention_mask,
                )
            )

        # ---------------------------------------------------------
        # Sparse projection
        # ---------------------------------------------------------

        sparse_projected = self.sparse_projection(
            sparse_repr
        )

        # ---------------------------------------------------------
        # Fusion
        # ---------------------------------------------------------

        fusion_input = torch.cat(
            [
                dense.to(sparse_projected.dtype),
                sparse_projected,
            ],
            dim=-1,
        )

        fused = self.fusion(
            fusion_input
        )

        # ---------------------------------------------------------
        # Residual connection from dense embedding
        # ---------------------------------------------------------
        
        # fused = fused + self.shortcut(dense).to(
        #     fused.dtype
        # )
        fused = dense+fused

        # ---------------------------------------------------------
        # Final normalization
        # ---------------------------------------------------------

        if self.normalize_output:
            fused = F.normalize(
                fused.float(),
                p=2,
                dim=-1,
            )

        return fused

    def extract(
        self,
        input_ids,
    ):
        # ---------------------------------------------------------
        # Encoder
        # ---------------------------------------------------------
        attention_mask = input_ids != self.tokenizer.pad_token_id

        with torch.no_grad():
            outputs = self.encoder(
                input_ids,
                return_dict=True,
            )

            hidden = outputs.last_hidden_state

            # -----------------------------------------------------
            # Dense BGE-M3 embedding
            #
            # Official default pooling = CLS
            # -----------------------------------------------------

            dense = hidden[:, 0]

            # Normalize before fusion
            dense = F.normalize(
                dense.float(),
                p=2,
                dim=-1,
            )

            # ---------------------------------------------------------
            # Sparse branch
        # ---------------------------------------------------------
    
        sparse_repr,_ = (
            self._build_sparse_representation(
                hidden,
                input_ids,
                attention_mask,
            )
        )

        return dense,sparse_repr