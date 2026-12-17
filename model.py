"""Dual-Domain Prototype Multiple Instance Learning (DDP-MIL).

Implements dual-representation (feature and frequency) gated-attention and
prototype-based MIL with unified four-pathway validation-calibrated linear
decision fusion.
"""

from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


PATHWAY_NAMES: Tuple[str, ...] = (
    "feature_bag",
    "feature_proto",
    "frequency_bag",
    "frequency_proto",
)


def segment_softmax(scores: Tensor, batch: Tensor) -> Tensor:
    weights = torch.empty_like(scores)
    for bag_id in torch.unique(batch, sorted=True):
        mask = batch == bag_id
        weights[mask] = torch.softmax(scores[mask], dim=0)
    return weights


def segment_sum(values: Tensor, batch: Tensor) -> Tensor:
    return torch.stack(
        [values[batch == bag_id].sum(0) for bag_id in torch.unique(batch, sorted=True)]
    )


class GatedAttention(nn.Module):
    def __init__(
        self, dim: int, attention_dim: int, single_bag: bool = True
    ) -> None:
        super().__init__()
        self.single_bag = single_bag
        self.v = nn.Sequential(nn.Linear(dim, attention_dim), nn.Tanh())
        self.u = nn.Sequential(nn.Linear(dim, attention_dim), nn.Sigmoid())
        self.w = nn.Linear(attention_dim, 1)

    def forward(self, x: Tensor, batch: Tensor):
        scores = self.w(self.v(x) * self.u(x))
        if self.single_bag:
            weights = torch.softmax(scores, dim=0)
            return (weights * x).sum(dim=0, keepdim=True), scores, weights
        weights = segment_softmax(scores, batch)
        return segment_sum(weights * x, batch), scores, weights


class PrototypeBranch(nn.Module):
    """Representation-specific MIL learner with bag-attention and prototype pathways."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        embed_dim: int = 512,
        attention_dim: int = 128,
        num_prototypes: int = 8,
        prototype_temperature: float = 0.2,
        prototype_topk_ratio: float = 0.75,
        use_bag_attention: bool = True,
        use_bag_branch: bool = True,
        use_prototype_branch: bool = True,
        single_bag: bool = True,
    ) -> None:
        super().__init__()
        if not use_bag_branch and not use_prototype_branch:
            raise ValueError(
                "At least one of use_bag_branch or use_prototype_branch must be True"
            )
        self.num_classes = num_classes
        self.num_prototypes = num_prototypes
        self.embed_dim = embed_dim
        self.temperature = prototype_temperature
        self.topk_ratio = prototype_topk_ratio
        self.use_bag_attention = use_bag_attention
        self.use_bag_branch = use_bag_branch
        self.use_prototype_branch = use_prototype_branch
        self.single_bag = single_bag
        self.projector = nn.Sequential(
            nn.Linear(input_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
        )
        self.bag_attention = (
            GatedAttention(embed_dim, attention_dim, single_bag=single_bag)
            if use_bag_branch
            else None
        )
        self.bag_classifier = (
            nn.Linear(embed_dim, num_classes) if use_bag_branch else None
        )
        if use_prototype_branch:
            self.prototypes = nn.Parameter(
                torch.randn(num_classes, num_prototypes, embed_dim) * 0.02
            )
            self.token_norm = nn.LayerNorm(embed_dim)
            self.evidence_scale = nn.Parameter(torch.tensor(8.0))
        else:
            self.register_parameter("prototypes", None)
            self.token_norm = None
            self.register_parameter("evidence_scale", None)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _prototype_attention(self, similarity: Tensor) -> Tensor:
        if self.topk_ratio <= 0 or self.topk_ratio >= 1:
            return torch.softmax(similarity / self.temperature, dim=0)
        k = max(1, round(similarity.shape[0] * self.topk_ratio))
        values, indices = torch.topk(similarity, k=k, dim=0)
        masked = torch.full_like(similarity, -1e4)
        masked.scatter_(0, indices, values)
        return torch.softmax(masked / self.temperature, dim=0)

    def _prototype_forward(self, h: Tensor):
        prototypes = F.normalize(self.prototypes, dim=-1)
        similarity = F.normalize(h, dim=-1) @ prototypes.flatten(0, 1).t()
        attention = self._prototype_attention(similarity)
        tokens = (attention.t() @ h).reshape(
            self.num_classes, self.num_prototypes, self.embed_dim
        )
        tokens = self.token_norm(tokens)
        evidence = (F.normalize(tokens, dim=-1) * prototypes).sum(-1)
        logits = evidence.amax(1) * self.evidence_scale.clamp(1.0, 20.0)
        return tokens, logits, attention

    def _bag_forward(self, h: Tensor, batch: Tensor):
        if self.use_bag_attention:
            bag_features, bag_scores, bag_weights = self.bag_attention(h, batch)
        elif self.single_bag:
            bag_features = h.mean(dim=0, keepdim=True)
            bag_scores = h.new_zeros(h.size(0), 1)
            bag_weights = h.new_full((h.size(0), 1), 1.0 / h.size(0))
        else:
            bag_features = torch.stack(
                [h[batch == bag_id].mean(dim=0) for bag_id in torch.unique(batch)]
            )
            bag_scores = h.new_zeros(h.size(0), 1)
            bag_weights = segment_softmax(bag_scores, batch)
        bag_logits = self.bag_classifier(bag_features)
        return bag_features, bag_scores, bag_weights, bag_logits

    def forward(self, x: Tensor, batch: Tensor) -> Dict[str, object]:
        h = self.projector(x)
        bag_features = bag_scores = bag_weights = bag_logits = None
        prototype_tokens = prototype_logits = None
        proto_attentions = []

        if self.use_bag_branch:
            bag_features, bag_scores, bag_weights, bag_logits = self._bag_forward(
                h, batch
            )
        if self.use_prototype_branch:
            if self.single_bag:
                token, logits, attention = self._prototype_forward(h)
                prototype_tokens = token.unsqueeze(0)
                prototype_logits = logits.unsqueeze(0)
                proto_attentions = [attention]
            else:
                tokens: List[Tensor] = []
                proto_logits: List[Tensor] = []
                proto_attentions = []
                for bag_id in torch.unique(batch, sorted=True):
                    token, logits, attention = self._prototype_forward(
                        h[batch == bag_id]
                    )
                    tokens.append(token)
                    proto_logits.append(logits)
                    proto_attentions.append(attention)
                prototype_tokens = torch.stack(tokens)
                prototype_logits = torch.stack(proto_logits)

        bag_probs = (
            torch.softmax(bag_logits, dim=-1) if bag_logits is not None else None
        )
        proto_probs = (
            torch.softmax(prototype_logits, dim=-1)
            if prototype_logits is not None
            else None
        )

        if bag_probs is not None and proto_probs is not None:
            branch_probs = 0.5 * (bag_probs + proto_probs)
        elif bag_probs is not None:
            branch_probs = bag_probs
        else:
            assert proto_probs is not None
            branch_probs = proto_probs

        return {
            "logits": torch.log(branch_probs.clamp_min(1e-8)),
            "bag_logits": bag_logits,
            "proto_logits": prototype_logits,
            "bag_probs": bag_probs,
            "proto_probs": proto_probs,
            "instance_features": h,
            "bag_features": bag_features,
            "bag_scores": bag_scores,
            "bag_weights": bag_weights,
            "prototype_tokens": prototype_tokens,
            "prototype_attentions": proto_attentions,
        }

    def prototype_diversity_loss(self) -> Tensor:
        if not self.use_prototype_branch:
            raise RuntimeError("prototype path is disabled")
        prototypes = F.normalize(self.prototypes, dim=-1).flatten(0, 1)
        similarity = prototypes @ prototypes.t()
        class_ids = torch.arange(
            self.num_classes, device=prototypes.device
        ).repeat_interleave(self.num_prototypes)
        eye = torch.eye(
            prototypes.shape[0], dtype=torch.bool, device=prototypes.device
        )
        same = class_ids[:, None] == class_ids[None, :]
        inter = similarity[(~same) & (~eye)]
        intra = similarity[same & (~eye)]
        zero = similarity.new_zeros(())
        push = F.relu(inter - 0.1).mean() if inter.numel() else zero
        push = push + 0.2 * (
            F.relu(intra - 0.7).mean() if intra.numel() else zero
        )
        return push


class FrequencyTransform(nn.Module):
    """Instance-wise orthonormal rFFT spectral descriptor.

    Computes a one-sided log-power spectrum along each patch embedding's
    feature dimension (preserving MIL bag permutation invariance), pools it
    into F adaptive frequency bands with instance-wise normalization, and
    appends total log mean-square feature energy.
    """

    def __init__(
        self,
        input_dim: int,
        representation: str = "band_magnitude",
        num_bands: int = 256,
        cache_features: bool = True,
    ) -> None:
        super().__init__()
        if representation not in ("real_imag", "magnitude", "band_magnitude"):
            raise ValueError(
                "frequency representation must be real_imag, magnitude, "
                "or band_magnitude"
            )
        self.representation = representation
        self.num_bands = min(num_bands, input_dim // 2 + 1)
        self.cache_features = cache_features
        self._feature_cache = {}
        bins = input_dim // 2 + 1
        if representation == "real_imag":
            self.output_dim = bins * 2
        elif representation == "band_magnitude":
            self.output_dim = self.num_bands + 1
        else:
            self.output_dim = bins

    def clear_cache(self) -> None:
        self._feature_cache.clear()

    def _transform(self, x: Tensor) -> Tensor:
        spectrum = torch.fft.rfft(x.float(), dim=-1, norm="ortho")
        if self.representation == "band_magnitude":
            log_power = torch.log1p(spectrum.abs().square())
            bands = F.adaptive_avg_pool1d(
                log_power.unsqueeze(1), self.num_bands
            ).squeeze(1)
            bands = (bands - bands.mean(dim=-1, keepdim=True)) / (
                bands.std(dim=-1, keepdim=True, unbiased=False) + 1e-6
            )
            total_energy = torch.log1p(x.float().square().mean(dim=-1, keepdim=True))
            return torch.cat((bands, total_energy), dim=-1)
        if self.representation == "magnitude":
            return torch.log1p(spectrum.abs().square())
        return torch.cat((spectrum.real, spectrum.imag), dim=-1)

    def forward(self, x: Tensor) -> Tensor:
        if not self.cache_features or x.requires_grad:
            return self._transform(x)
        key = (x.data_ptr(), tuple(x.shape), x.device.index)
        cached = self._feature_cache.get(key)
        if cached is None:
            cached = self._transform(x).detach()
            self._feature_cache[key] = cached
        return cached


class DualBranchPrototypeMIL(nn.Module):
    """DDP-MIL with unified four-pathway validation-calibrated linear fusion."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        embed_dim: int = 512,
        attention_dim: int = 128,
        num_prototypes: int = 8,
        prototype_temperature: float = 0.2,
        prototype_topk_ratio: float = 0.75,
        use_bag_attention: bool = True,
        use_feature_bag: bool = True,
        use_feature_proto: bool = True,
        use_frequency_bag: bool = True,
        use_frequency_proto: bool = True,
        frequency_representation: str = "band_magnitude",
        num_frequency_bands: int = 256,
        fusion_temperature: float = 0.01,
        fusion_min_weight: float = 0.01,
        single_bag: bool = True,
    ) -> None:
        super().__init__()
        use_feature_branch = use_feature_bag or use_feature_proto
        use_frequency_branch = use_frequency_bag or use_frequency_proto
        if not use_feature_branch and not use_frequency_branch:
            raise ValueError(
                "Enable at least one of: use_feature_bag, use_feature_proto, "
                "use_frequency_bag, use_frequency_proto"
            )
        self.num_classes = num_classes
        self.use_feature_bag = use_feature_bag
        self.use_feature_proto = use_feature_proto
        self.use_frequency_bag = use_frequency_bag
        self.use_frequency_proto = use_frequency_proto
        self.use_feature_branch = use_feature_branch
        self.use_frequency_branch = use_frequency_branch
        self.fusion_temperature = fusion_temperature
        self.fusion_min_weight = fusion_min_weight
        common = dict(
            num_classes=num_classes,
            embed_dim=embed_dim,
            attention_dim=attention_dim,
            num_prototypes=num_prototypes,
            prototype_temperature=prototype_temperature,
            prototype_topk_ratio=prototype_topk_ratio,
            use_bag_attention=use_bag_attention,
            single_bag=single_bag,
        )
        self.feature_branch = (
            PrototypeBranch(
                input_dim=input_dim,
                use_bag_branch=use_feature_bag,
                use_prototype_branch=use_feature_proto,
                **common,
            )
            if use_feature_branch
            else None
        )
        self.frequency_transform = (
            FrequencyTransform(
                input_dim, frequency_representation, num_frequency_bands
            )
            if use_frequency_branch
            else None
        )
        self.frequency_branch = (
            PrototypeBranch(
                input_dim=self.frequency_transform.output_dim,
                use_bag_branch=use_frequency_bag,
                use_prototype_branch=use_frequency_proto,
                **common,
            )
            if use_frequency_branch
            else None
        )
        mask = torch.tensor(
            [
                float(use_feature_bag),
                float(use_feature_proto),
                float(use_frequency_bag),
                float(use_frequency_proto),
            ],
            dtype=torch.float32,
        )
        init_pathway_weights = mask / mask.sum()
        self.register_buffer("pathway_fusion_weights", init_pathway_weights)
        self.register_buffer(
            "branch_fusion_weights",
            torch.tensor(
                [
                    float(init_pathway_weights[0] + init_pathway_weights[1]),
                    float(init_pathway_weights[2] + init_pathway_weights[3]),
                ],
                dtype=torch.float32,
            ),
        )

    def enabled_branch_names(self) -> List[str]:
        names = []
        if self.use_feature_branch:
            names.append("feature")
        if self.use_frequency_branch:
            names.append("frequency")
        return names

    def enabled_pathway_names(self) -> List[str]:
        flags = (
            self.use_feature_bag,
            self.use_feature_proto,
            self.use_frequency_bag,
            self.use_frequency_proto,
        )
        return [name for name, enabled in zip(PATHWAY_NAMES, flags) if enabled]

    def _sync_branch_weights(self) -> None:
        w = self.pathway_fusion_weights
        self.branch_fusion_weights.copy_(
            torch.stack((w[0] + w[1], w[2] + w[3]))
        )

    @torch.no_grad()
    def calibrate_fusion_weights(
        self,
        pathway_scores: Optional[Dict[str, float]] = None,
        *,
        temperature: Optional[float] = None,
        min_weight: Optional[float] = None,
    ) -> Tensor:
        """Calibrate four-pathway linear fusion weights from validation AUCs.

        Computes:
            w_tilde = softmax(A_val / T_w)
            w_k = w_min + (1 - M * w_min) * w_tilde_k
        over the M enabled pathways, guaranteeing w_k >= w_min and sum_k w_k = 1.
        """
        temp = self.fusion_temperature if temperature is None else float(temperature)
        w_min = self.fusion_min_weight if min_weight is None else float(min_weight)
        enabled = self.enabled_pathway_names()
        num_enabled = len(enabled)
        calibrated = torch.zeros_like(self.pathway_fusion_weights)

        if num_enabled == 1:
            idx = PATHWAY_NAMES.index(enabled[0])
            calibrated[idx] = 1.0
        else:
            if pathway_scores is None:
                raw_scores = [float("nan")] * num_enabled
            else:
                raw_scores = [float(pathway_scores.get(name, float("nan"))) for name in enabled]
            scores = calibrated.new_tensor(raw_scores)
            if not torch.isfinite(scores).all():
                active_weights = torch.full_like(scores, 1.0 / num_enabled)
            else:
                effective_min = min(w_min, 1.0 / num_enabled - 1e-6)
                soft = torch.softmax(scores / temp, dim=0)
                active_weights = effective_min + (1.0 - num_enabled * effective_min) * soft
            for name, weight_val in zip(enabled, active_weights):
                calibrated[PATHWAY_NAMES.index(name)] = weight_val

        self.pathway_fusion_weights.copy_(calibrated)
        self._sync_branch_weights()
        return self.pathway_fusion_weights

    def forward(
        self,
        x: Tensor,
        batch: Tensor,
        frequency_x: Optional[Tensor] = None,
    ) -> Dict[str, object]:
        feature = (
            self.feature_branch(x, batch) if self.use_feature_branch else None
        )
        frequency = None
        if self.use_frequency_branch:
            if frequency_x is None:
                frequency_x = self.frequency_transform(x)
            frequency = self.frequency_branch(frequency_x, batch)

        pathway_probs = (
            feature["bag_probs"] if (feature is not None and self.use_feature_bag) else None,
            feature["proto_probs"] if (feature is not None and self.use_feature_proto) else None,
            frequency["bag_probs"] if (frequency is not None and self.use_frequency_bag) else None,
            frequency["proto_probs"] if (frequency is not None and self.use_frequency_proto) else None,
        )

        final_probs: Optional[Tensor] = None
        w = self.pathway_fusion_weights
        for idx, probs in enumerate(pathway_probs):
            if probs is None:
                continue
            assert isinstance(probs, Tensor)
            term = w[idx] * probs
            final_probs = term if final_probs is None else (final_probs + term)

        assert final_probs is not None
        logits = torch.log(final_probs.clamp_min(1e-8))
        batch_size = logits.size(0)
        branch_weights = self.branch_fusion_weights.view(1, 2, 1).expand(
            batch_size, 2, self.num_classes
        )
        pathway_weights = self.pathway_fusion_weights.view(1, 4).expand(batch_size, 4)
        return {
            "logits": logits,
            "probs": final_probs,
            "fusion_weights": branch_weights,
            "pathway_fusion_weights": pathway_weights,
            "feature": feature,
            "frequency": frequency,
        }

    def prototype_diversity_loss(self) -> Tensor:
        terms = []
        if self.use_feature_proto:
            terms.append(self.feature_branch.prototype_diversity_loss())
        if self.use_frequency_proto:
            terms.append(self.frequency_branch.prototype_diversity_loss())
        if not terms:
            device = next(self.parameters()).device
            return torch.zeros((), device=device)
        return sum(terms) / len(terms)

    def clear_frequency_cache(self) -> None:
        if self.frequency_transform is not None:
            self.frequency_transform.clear_cache()
