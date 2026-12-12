import math

import torch
import torch.nn.functional as F


# Input images are assumed to be unnormalized tensors in [0, 1].
ADV_ATTACK_CONFIG = {
    "fgsm": {
        "eps": 8 / 255,
    },
    "pgd": {
        "eps": 4 / 255,
        "alpha": 0.5 / 255,
        "steps": 3,
        "random_start": True,
        # Keep the original experiment behavior by default.
        # Reviewer-4 convergence experiments override this value.
        "restarts": 1,
    },
    "fda": {
        # FDA-style untargeted feature disruption on model.vectors.
        # model.vectors is the final embedding immediately before classification.
        "eps": 4 / 255,
        "alpha": 0.5 / 255,
        "steps": 3,
        "random_start": True,
        "cosine_weight": 1.0,
    },
    "uap": {
        # One image-agnostic L-infinity perturbation learned over the train set.
        "eps": 8 / 255,
        "alpha": 1 / 255,
        "epochs": 5,
        "random_start": False,
    },
    "deepfool": {
        # Search enough candidate boundaries, but directly cap the applied noise.
        "max_iter": 5,
        "overshoot": 0.001,
        "top_k": 5,
        "max_rms": 1 / 255,
    },
}


def _prepare_batch(images, labels):
    """Convert a single image/label or a batch into batched tensors."""
    single_image = images.dim() == 3

    if single_image:
        images = images.unsqueeze(0)

    if not torch.is_tensor(labels):
        labels = torch.tensor(labels, device=images.device, dtype=torch.long)
    else:
        labels = labels.to(images.device, dtype=torch.long)

    if labels.dim() == 0:
        labels = labels.unsqueeze(0)

    if images.size(0) != labels.size(0):
        raise ValueError(
            f"Batch size mismatch: images={images.size(0)}, labels={labels.size(0)}"
        )

    return images, labels, single_image


def _restore_shape(images, single_image):
    return images.squeeze(0) if single_image else images


def _forward_logits(model, images, normalize_fn):
    outputs = model(normalize_fn(images))

    if not torch.is_tensor(outputs):
        raise TypeError(
            "The model forward output must be a logits tensor. "
            f"Received: {type(outputs).__name__}"
        )

    return outputs


def _select_real_class_logits(logits, num_real_classes):
    """Protocol B: keep only the K real-class logits and exclude eXtra-node."""
    if num_real_classes < 2:
        raise ValueError("num_real_classes must be >= 2")
    if logits.dim() not in (1, 2):
        raise ValueError(
            f"Expected 1D/2D logits, received shape={tuple(logits.shape)}"
        )
    if logits.size(-1) < num_real_classes:
        raise ValueError(
            "Model output has fewer logits than num_real_classes: "
            f"logits={logits.size(-1)}, num_real_classes={num_real_classes}"
        )
    return logits[..., :num_real_classes]


def _get_model_vectors(model, batch_size):
    """Return the classifier-input embedding saved by the project models."""
    vectors = getattr(model, "vectors", None)

    if not torch.is_tensor(vectors):
        raise RuntimeError(
            "FDA requires model.vectors to be a tensor after model forward()."
        )

    if vectors.dim() == 1:
        vectors = vectors.unsqueeze(0)

    if vectors.size(0) != batch_size:
        raise RuntimeError(
            "model.vectors batch size does not match the input batch: "
            f"vectors={vectors.size(0)}, images={batch_size}"
        )

    return vectors.flatten(start_dim=1)


def _project_linf(adv, original, eps):
    delta = torch.clamp(adv - original, min=-eps, max=eps)
    return torch.clamp(original + delta, min=0.0, max=1.0)


def fgsm_attack(model, images, labels, normalize_fn, num_real_classes, eps):
    """Untargeted Fast Gradient Sign Method (L-infinity)."""
    images, labels, single_image = _prepare_batch(images, labels)
    original = images.detach().clone()
    adv = original.clone().requires_grad_(True)

    logits = _forward_logits(model, adv, normalize_fn)
    attack_logits = _select_real_class_logits(logits, num_real_classes)
    loss = F.cross_entropy(attack_logits, labels)
    grad = torch.autograd.grad(loss, adv, only_inputs=True)[0]

    adv = original + eps * grad.sign()
    adv = adv.clamp(0.0, 1.0).detach()

    return _restore_shape(adv, single_image)


def pgd_attack(
    model,
    images,
    labels,
    normalize_fn,
    num_real_classes,
    eps,
    alpha,
    steps,
    random_start=True,
    restarts=1,
):
    """
    Untargeted multi-restart PGD attack under an L-infinity constraint.

    Each restart begins from an independent random point inside the
    L-infinity perturbation ball (when ``random_start=True``). After all
    restarts, the adversarial example with the largest per-sample
    cross-entropy loss is retained. Setting ``restarts=1`` exactly recovers
    the original single-random-start evaluation protocol.
    """
    images, labels, single_image = _prepare_batch(images, labels)
    original = images.detach().clone()

    if steps < 1:
        raise ValueError("steps must be >= 1")
    if restarts < 1:
        raise ValueError("restarts must be >= 1")

    best_adv = None
    best_loss = torch.full(
        (original.size(0),),
        -float("inf"),
        device=original.device,
        dtype=original.dtype,
    )

    for _ in range(restarts):
        if random_start:
            delta = torch.empty_like(original).uniform_(-eps, eps)
            adv = torch.clamp(original + delta, min=0.0, max=1.0)
        else:
            adv = original.clone()

        for _ in range(steps):
            adv = adv.detach().requires_grad_(True)

            logits = _forward_logits(model, adv, normalize_fn)
            attack_logits = _select_real_class_logits(logits, num_real_classes)
            loss = F.cross_entropy(attack_logits, labels)
            grad = torch.autograd.grad(loss, adv, only_inputs=True)[0]

            adv = adv.detach() + alpha * grad.sign()
            adv = _project_linf(adv, original, eps)

        # Select the strongest restart separately for every sample.
        with torch.no_grad():
            logits = _forward_logits(model, adv, normalize_fn)
            attack_logits = _select_real_class_logits(logits, num_real_classes)
            per_sample_loss = F.cross_entropy(
                attack_logits,
                labels,
                reduction="none",
            )

        if best_adv is None:
            best_adv = adv.detach().clone()
            best_loss = per_sample_loss.detach().clone()
        else:
            better = per_sample_loss > best_loss
            best_loss = torch.where(better, per_sample_loss, best_loss)
            best_adv[better] = adv.detach()[better]

    return _restore_shape(best_adv.detach(), single_image)

def fda_attack(
    model,
    images,
    labels,
    normalize_fn,
    eps,
    alpha,
    steps,
    random_start=True,
    cosine_weight=1.0,
):

    images, labels, single_image = _prepare_batch(images, labels)
    del labels  # The feature-disruption objective is label-free.

    original = images.detach().clone()

    if steps < 1:
        raise ValueError("steps must be >= 1")
    if cosine_weight < 0.0:
        raise ValueError("cosine_weight must be >= 0")

    with torch.no_grad():
        _forward_logits(model, original, normalize_fn)
        clean_features = _get_model_vectors(model, original.size(0)).detach().clone()

    clean_norm = clean_features.norm(p=2, dim=1).clamp_min(1e-12)

    if random_start:
        delta = torch.empty_like(original).uniform_(-eps, eps)
        adv = torch.clamp(original + delta, min=0.0, max=1.0)
    else:
        adv = original.clone()

    for _ in range(steps):
        adv = adv.detach().requires_grad_(True)

        _forward_logits(model, adv, normalize_fn)
        adv_features = _get_model_vectors(model, adv.size(0))

        relative_l2 = (
            (adv_features - clean_features).norm(p=2, dim=1) / clean_norm
        )
        cosine_distance = 1.0 - F.cosine_similarity(
            adv_features,
            clean_features,
            dim=1,
            eps=1e-12,
        )

        feature_disruption = (
            relative_l2 + cosine_weight * cosine_distance
        ).mean()

        grad = torch.autograd.grad(
            feature_disruption,
            adv,
            only_inputs=True,
        )[0]

        adv = adv.detach() + alpha * grad.sign()
        adv = _project_linf(adv, original, eps)

    return _restore_shape(adv.detach(), single_image)


def train_universal_perturbation(
    model,
    loader,
    normalize_fn,
    num_real_classes,
    device,
    eps,
    alpha,
    epochs,
    random_start=False,
    progress_every=10,
):
    """
    Learn one untargeted mini-batch UAP shared by every image.

    A single tensor ``delta`` is updated from every train batch and projected
    onto an L-infinity ball. For EX models, only the K real-class logits participate
    in the optimization objective.
    """
    if eps <= 0.0:
        raise ValueError("eps must be > 0")
    if alpha <= 0.0:
        raise ValueError("alpha must be > 0")
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    if progress_every < 0:
        raise ValueError("progress_every must be >= 0")

    model.eval()
    delta = None
    num_batches = len(loader)
    dataset_size = len(loader.dataset) if hasattr(loader, "dataset") else None

    for epoch_index in range(1, epochs + 1):
        seen = 0

        for batch_index, batch in enumerate(loader, start=1):
            if not isinstance(batch, (tuple, list)) or len(batch) < 2:
                raise TypeError("UAP loader must yield at least (images, labels).")

            images = batch[0].to(device, non_blocking=True)
            labels = batch[1].to(device, dtype=torch.long, non_blocking=True)

            if images.dim() != 4:
                raise ValueError(
                    f"Expected image batch [B,C,H,W], received {tuple(images.shape)}"
                )

            if delta is None:
                delta = torch.zeros(
                    (1, images.size(1), images.size(2), images.size(3)),
                    device=device,
                    dtype=images.dtype,
                )
                if random_start:
                    delta.uniform_(-eps, eps)
            elif tuple(delta.shape[1:]) != tuple(images.shape[1:]):
                raise ValueError(
                    "All UAP training images must have the same shape: "
                    f"delta={tuple(delta.shape)}, images={tuple(images.shape)}"
                )

            delta = delta.detach().requires_grad_(True)
            adversarial = torch.clamp(images + delta, min=0.0, max=1.0)

            logits = _forward_logits(model, adversarial, normalize_fn)
            attack_logits = _select_real_class_logits(logits, num_real_classes)
            loss = F.cross_entropy(attack_logits, labels)

            grad = torch.autograd.grad(loss, delta, only_inputs=True)[0]
            delta = torch.clamp(
                delta.detach() + alpha * grad.sign(),
                min=-eps,
                max=eps,
            )

            seen += images.size(0)
            should_report = (
                progress_every > 0
                and (
                    batch_index == 1
                    or batch_index % progress_every == 0
                    or batch_index == num_batches
                )
            )
            if should_report:
                sample_text = (
                    f"samples {seen}/{dataset_size}"
                    if dataset_size is not None
                    else f"samples {seen}"
                )
                print(
                    f"  [uap-train] epoch {epoch_index}/{epochs} | "
                    f"batch {batch_index}/{num_batches} | {sample_text}"
                )

    if delta is None:
        raise RuntimeError("The UAP training loader contains no samples.")

    return delta.detach()


def uap_attack(images, universal_delta):
    """Apply one already learned universal perturbation to an image or batch."""
    if universal_delta is None:
        raise ValueError(
            "UAP requires universal_delta. Train it once with "
            "train_universal_perturbation() and reuse it for all splits."
        )

    single_image = images.dim() == 3
    if single_image:
        images = images.unsqueeze(0)

    if images.dim() != 4:
        raise ValueError(
            f"Expected image tensor [B,C,H,W], received {tuple(images.shape)}"
        )

    delta = universal_delta.to(device=images.device, dtype=images.dtype)
    if delta.dim() == 3:
        delta = delta.unsqueeze(0)

    if delta.dim() != 4 or delta.size(0) != 1:
        raise ValueError(
            "universal_delta must have shape [1,C,H,W] or [C,H,W], "
            f"received {tuple(delta.shape)}"
        )
    if tuple(delta.shape[1:]) != tuple(images.shape[1:]):
        raise ValueError(
            "UAP/image shape mismatch: "
            f"delta={tuple(delta.shape)}, images={tuple(images.shape)}"
        )

    adversarial = torch.clamp(images + delta, min=0.0, max=1.0).detach()
    return _restore_shape(adversarial, single_image)


def _project_rms(perturbation, max_rms):
    """Project each sample onto an L2 ball defined by per-value RMS."""
    if max_rms <= 0.0:
        raise ValueError("max_rms must be > 0")

    flat = perturbation.flatten(start_dim=1)
    max_l2 = max_rms * math.sqrt(flat.size(1))
    l2 = flat.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
    scale = torch.clamp(max_l2 / l2, max=1.0)
    return (flat * scale).view_as(perturbation)


def _deepfool_single(
    model,
    image,
    label,
    normalize_fn,
    num_real_classes,
    max_iter,
    overshoot,
    top_k,
    max_rms,
):
    """
    Untargeted L2 DeepFool for one image with an explicit RMS noise cap.

    Samples already misclassified before the attack are kept unchanged. The
    search still estimates nearby class boundaries, but the actually applied
    perturbation cannot exceed ``max_rms``.
    """
    original = image.detach().clone()

    if max_iter < 1:
        raise ValueError("max_iter must be >= 1")
    if top_k < 2:
        raise ValueError("top_k must be >= 2")
    if overshoot < 0.0:
        raise ValueError("overshoot must be >= 0")

    with torch.no_grad():
        clean_logits = _forward_logits(model, original, normalize_fn)[0]
        clean_logits = _select_real_class_logits(clean_logits, num_real_classes)
        clean_pred = int(clean_logits.argmax().item())

    true_label = int(label.item())
    if clean_pred != true_label:
        return original

    num_classes = clean_logits.numel()
    top_k = min(int(top_k), num_classes)
    candidate_classes = torch.argsort(
        clean_logits,
        descending=True,
    )[:top_k].tolist()

    if clean_pred not in candidate_classes:
        candidate_classes.insert(0, clean_pred)

    total_perturbation = torch.zeros_like(original)
    adv = original.clone()

    for _ in range(max_iter):
        adv = adv.detach().requires_grad_(True)
        logits = _forward_logits(model, adv, normalize_fn)[0]
        logits = _select_real_class_logits(logits, num_real_classes)
        current_pred = int(logits.argmax().item())

        if current_pred != clean_pred:
            break

        grad_original = torch.autograd.grad(
            logits[clean_pred],
            adv,
            retain_graph=True,
            only_inputs=True,
        )[0]

        best_distance = None
        best_direction = None

        for class_idx in candidate_classes:
            if class_idx == clean_pred:
                continue

            grad_class = torch.autograd.grad(
                logits[class_idx],
                adv,
                retain_graph=True,
                only_inputs=True,
            )[0]

            direction = grad_class - grad_original
            direction_norm = torch.norm(
                direction.flatten(),
                p=2,
            )

            if direction_norm.item() <= 1e-12:
                continue

            logit_gap = logits[class_idx] - logits[clean_pred]
            distance = torch.abs(logit_gap) / direction_norm

            if best_distance is None or distance.item() < best_distance.item():
                best_distance = distance.detach()
                best_direction = direction.detach()

        if best_direction is None:
            break

        direction_norm = torch.norm(
            best_direction.flatten(),
            p=2,
        ).clamp_min(1e-12)

        step = (
            (best_distance + 1e-6)
            * best_direction
            / direction_norm
        )
        total_perturbation = total_perturbation + step

        applied_perturbation = _project_rms(
            (1.0 + overshoot) * total_perturbation,
            max_rms=max_rms,
        )
        adv = torch.clamp(
            original + applied_perturbation,
            min=0.0,
            max=1.0,
        ).detach()

        # Keep subsequent re-linearization consistent with the capped image.
        total_perturbation = (
            (adv - original) / max(1.0 + overshoot, 1e-12)
        ).detach()

    return adv.detach()


def deepfool_attack(
    model,
    images,
    labels,
    normalize_fn,
    num_real_classes,
    max_iter,
    overshoot,
    top_k,
    max_rms,
):
    """Apply capped DeepFool image by image and restore the original shape."""
    images, labels, single_image = _prepare_batch(images, labels)

    adversarial_images = []
    for image, label in zip(images, labels):
        adversarial_images.append(
            _deepfool_single(
                model=model,
                image=image.unsqueeze(0),
                label=label,
                normalize_fn=normalize_fn,
                num_real_classes=num_real_classes,
                max_iter=max_iter,
                overshoot=overshoot,
                top_k=top_k,
                max_rms=max_rms,
            )
        )

    adv = torch.cat(adversarial_images, dim=0)
    return _restore_shape(adv, single_image)


def apply_adversarial_attack(
    images,
    attack_name,
    model,
    labels,
    normalize_fn,
    num_real_classes,
    **overrides,
):
    """
    Unified interface for FGSM, PGD, FDA, UAP application, and DeepFool.

    Values supplied through ``overrides`` replace the corresponding entries in
    ``ADV_ATTACK_CONFIG`` only for the current call.
    """
    if attack_name not in ADV_ATTACK_CONFIG:
        supported = ", ".join(ADV_ATTACK_CONFIG)
        raise ValueError(
            f"Unknown adversarial attack: {attack_name}. Supported: {supported}"
        )

    model.eval()
    config = {**ADV_ATTACK_CONFIG[attack_name], **overrides}

    if attack_name == "fgsm":
        return fgsm_attack(
            model=model,
            images=images,
            labels=labels,
            normalize_fn=normalize_fn,
            num_real_classes=num_real_classes,
            **config,
        )

    if attack_name == "pgd":
        return pgd_attack(
            model=model,
            images=images,
            labels=labels,
            normalize_fn=normalize_fn,
            num_real_classes=num_real_classes,
            **config,
        )

    if attack_name == "fda":
        return fda_attack(
            model=model,
            images=images,
            labels=labels,
            normalize_fn=normalize_fn,
            **config,
        )


    if attack_name == "uap":
        return uap_attack(
            images=images,
            universal_delta=overrides.get("universal_delta"),
        )

    if attack_name == "deepfool":
        return deepfool_attack(
            model=model,
            images=images,
            labels=labels,
            normalize_fn=normalize_fn,
            num_real_classes=num_real_classes,
            **config,
        )

    raise RuntimeError(f"Unhandled attack: {attack_name}")