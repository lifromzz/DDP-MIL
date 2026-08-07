"""Dual-branch feature/frequency prototype-token MIL."""

from typing import Dict, List

import torch
from torch import Tensor, nn
import torch.nn.functional as F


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
    """A complete prototype-token branch with independent parameters."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        embed_dim: int = 512,
        attention_dim: int = 128,
        num_prototypes: int = 16,
        prototype_temperature: float = 0.2,
        prototype_topk_ratio: float = 0.15,
        use_bag_attention: bool = False,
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

        if self.use_bag_branch and self.use_prototype_branch:
            branch_probs = (
                torch.softmax(bag_logits, dim=-1)
                + torch.softmax(prototype_logits, dim=-1)
            ) / 2
        elif self.use_bag_branch:
            branch_probs = torch.softmax(bag_logits, dim=-1)
        else:
            branch_probs = torch.softmax(prototype_logits, dim=-1)

        return {
            "logits": torch.log(branch_probs.clamp_min(1e-8)),
            "bag_logits": bag_logits,
            "proto_logits": prototype_logits,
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
    """Non-invertible spectral view of each instance embedding.

    Feature files do not contain patch coordinates, so applying an FFT over the
    unordered instance axis would be invalid. This transform instead computes a
    power spectrum along each embedding vector, discards phase, and optionally
    pools it into coarse frequency bands. The result is deliberately lossy and
    therefore less likely to duplicate the feature branch.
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
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        embed_dim: int = 512,
        attention_dim: int = 128,
        num_prototypes: int = 16,
        prototype_temperature: float = 0.2,
        prototype_topk_ratio: float = 0.15,
        use_bag_attention: bool = False,
        use_feature_bag: bool = True,
        use_feature_proto: bool = True,
        use_frequency_bag: bool = True,
        use_frequency_proto: bool = True,
        frequency_representation: str = "band_magnitude",
        num_frequency_bands: int = 256,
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
        if use_feature_branch and use_frequency_branch:
            init_weights = torch.tensor([0.5, 0.5])
        elif use_feature_branch:
            init_weights = torch.tensor([1.0, 0.0])
        else:
            init_weights = torch.tensor([0.0, 1.0])
        self.register_buffer("branch_fusion_weights", init_weights)

    def enabled_branch_names(self):
        names = []
        if self.use_feature_branch:
            names.append("feature")
        if self.use_frequency_branch:
            names.append("frequency")
        return names

    @torch.no_grad()
    def calibrate_fusion_weights(
        self,
        feature_score: float = float("nan"),
        frequency_score: float = float("nan"),
        temperature: float = 0.02,
        min_weight: float = 0.2,
    ) -> Tensor:
        if self.use_feature_branch and not self.use_frequency_branch:
            calibrated = self.branch_fusion_weights.new_tensor([1.0, 0.0])
        elif self.use_frequency_branch and not self.use_feature_branch:
            calibrated = self.branch_fusion_weights.new_tensor([0.0, 1.0])
        else:
            scores = self.branch_fusion_weights.new_tensor(
                [feature_score, frequency_score]
            )
            if not torch.isfinite(scores).all():
                calibrated = torch.full_like(scores, 0.5)
            else:
                calibrated = torch.softmax(scores / temperature, dim=0)
                calibrated = calibrated * (1.0 - 2.0 * min_weight) + min_weight
        self.branch_fusion_weights.copy_(calibrated)
        return self.branch_fusion_weights

    def forward(
        self,
        x: Tensor,
        batch: Tensor,
        frequency_x: Tensor = None,
    ) -> Dict[str, object]:
        feature = (
            self.feature_branch(x, batch) if self.use_feature_branch else None
        )
        frequency = None
        if self.use_frequency_branch:
            if frequency_x is None:
                frequency_x = self.frequency_transform(x)
            frequency = self.frequency_branch(frequency_x, batch)

        feature_weight, frequency_weight = self.branch_fusion_weights
        if self.use_feature_branch and self.use_frequency_branch:
            feature_logits = feature["logits"]
            frequency_logits = frequency["logits"]
            assert isinstance(feature_logits, Tensor)
            assert isinstance(frequency_logits, Tensor)
            final_probs = (
                feature_weight * torch.softmax(feature_logits, dim=-1)
                + frequency_weight * torch.softmax(frequency_logits, dim=-1)
            )
        elif self.use_feature_branch:
            feature_logits = feature["logits"]
            assert isinstance(feature_logits, Tensor)
            final_probs = torch.softmax(feature_logits, dim=-1)
        else:
            frequency_logits = frequency["logits"]
            assert isinstance(frequency_logits, Tensor)
            final_probs = torch.softmax(frequency_logits, dim=-1)

        logits = torch.log(final_probs.clamp_min(1e-8))
        weights = self.branch_fusion_weights.view(1, 2, 1).expand(
            logits.size(0), 2, self.num_classes
        )
        return {
            "logits": logits,
            "fusion_weights": weights,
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
